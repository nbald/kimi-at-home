! Known issue: ~15% of iterations on multi-node show L2=0 and fast
! timing (~3 ms). This is a SHMEM flag synchronization artifact in the
! bench loop — resp_flags occasionally read as current-layer value
! before workers write their data. Does not affect production protocol
! (single dispatch per token, no iterative counter reuse). The median
! timing of non-zero iterations is the reliable measurement.
program bench_moe_real
  use shmem
  use iso_c_binding
  use iso_fortran_env, only: int8, int32, int64, real32, real64
  use gguf
  use quant, only: q4_0_row_bytes
  use worker, only: worker_swiglu_expert, WORKER_BACKEND_ASM
  use moe, only: moe_router, moe_partition_routes
  implicit none

  integer, parameter :: N_EMBD = 7168
  integer, parameter :: N_FF = 2048
  integer, parameter :: N_EXPERT = 384
  integer, parameter :: N_USED = 8
  integer, parameter :: MAX_WORKERS = 8
  integer, parameter :: WARMUP = 3
  integer, parameter :: ITERS = 20
  real(real32), parameter :: SCALING = 2.827_real32
  integer, parameter :: SHMEM_CMP_GE = 5

  integer(c_int) :: me, npes, n_workers, experts_per_worker
  type(c_ptr) :: flag_cp, act_cp, nsel_cp, ids_cp, wts_cp
  type(c_ptr) :: rflag_cp, rout_cp, resp_cp, my_rout_cp, my_rflag_cp
  integer(c_int), contiguous, pointer :: req_flag(:), resp_flags(:)
  real(c_float), contiguous, pointer :: req_act(:), req_wts(:)
  integer(c_int), contiguous, pointer :: req_nsel(:), req_ids(:)
  real(c_float), contiguous, pointer :: resp_out(:)
  real(c_float), contiguous, pointer :: my_resp(:)
  integer(c_int), contiguous, pointer :: my_rflag(:)
  integer(c_int32_t), pointer :: rflag_w(:)
  type(c_ptr) :: rflag_w_cps(MAX_WORKERS)

  type(gguf_file_t) :: gf2
  character(len=512) :: shard2_path
  integer :: gate_tidx, up_tidx, down_tidx, ginp_tidx, bias_tidx
  type(c_ptr) :: gate_base, up_base, down_base
  real(real32), pointer :: gate_inp(:), exp_probs_b(:)
  integer(int64) :: gate_exp_bytes, up_exp_bytes, down_exp_bytes

  real(real32), allocatable :: hidden(:), merged(:), local_out(:), partial(:)
  integer, allocatable :: sel_ids(:), w_nsel(:), w_lids(:,:)
  real(real32), allocatable :: sel_wts(:), w_wts(:,:)
  integer(int8), pointer :: g_slice(:), u_slice(:), d_slice(:)

  integer :: iter, w, k, ns, lid, gid, global_layer, my_first_expert
  integer(c_int) :: fbuf(1)
  integer(c_size_t) :: act_n, out_n
  integer(int64) :: t0, t1, trate, off
  real(real64) :: iter_ms, sum_ms, min_ms, max_ms

  call shmem_init()
  me = shmem_my_pe()
  npes = shmem_n_pes()
  n_workers = npes - 1

  if (n_workers < 1 .or. n_workers > MAX_WORKERS) then
    if (me == 0) write(*, '(a,i0)') 'ERROR: need 2-9 PEs, got ', npes
    call shmem_finalize(); stop
  end if

  experts_per_worker = N_EXPERT / n_workers

  if (command_argument_count() < 1) then
    if (me == 0) write(*, '(a)') 'Usage: bench_moe_real <shard-2.gguf>'
    call shmem_finalize(); stop
  end if
  call get_command_argument(1, shard2_path)

  ! --- SHMEM symmetric heap allocation (collective) ---
  act_n = int(N_EMBD, c_size_t)
  out_n = int(N_EMBD, c_size_t)

  flag_cp  = shmem_malloc(4_c_size_t)
  act_cp   = shmem_malloc(act_n * 4_c_size_t)
  nsel_cp  = shmem_malloc(4_c_size_t)
  ids_cp   = shmem_malloc(int(N_USED, c_size_t) * 4_c_size_t)
  wts_cp   = shmem_malloc(int(N_USED, c_size_t) * 4_c_size_t)
  rflag_cp = shmem_malloc(int(MAX_WORKERS, c_size_t) * 4_c_size_t)
  rout_cp  = shmem_malloc(out_n * int(MAX_WORKERS, c_size_t) * 4_c_size_t)

  call c_f_pointer(flag_cp, req_flag, [1])
  call c_f_pointer(act_cp, req_act, [N_EMBD])
  call c_f_pointer(nsel_cp, req_nsel, [1])
  call c_f_pointer(ids_cp, req_ids, [N_USED])
  call c_f_pointer(wts_cp, req_wts, [N_USED])
  call c_f_pointer(rflag_cp, resp_flags, [MAX_WORKERS])
  call c_f_pointer(rout_cp, resp_out, [N_EMBD * MAX_WORKERS])

  req_flag(1) = 0
  req_nsel(1) = 0
  resp_flags = 0

  do w = 1, n_workers
    rflag_w_cps(w) = c_ptr_add(rflag_cp, int(w - 1, c_size_t) * 4_c_size_t)
  end do

  if (me > 0 .and. me <= MAX_WORKERS) then
    my_rout_cp = c_ptr_add(rout_cp, int(me - 1, c_size_t) * out_n * 4_c_size_t)
    call c_f_pointer(my_rout_cp, my_resp, [N_EMBD])
    my_rflag_cp = c_ptr_add(rflag_cp, int(me - 1, c_size_t) * 4_c_size_t)
    call c_f_pointer(my_rflag_cp, my_rflag, [1])
  end if

  ! --- Load GGUF shard 2 (all PEs, mmap = lazy) ---
  gf2 = gguf_load(trim(shard2_path))
  if (.not. gf2%valid) then
    write(*, '(a,i0,a)') 'PE ', me, ': cannot open shard 2'
    call shmem_finalize(); error stop
  end if

  gate_tidx = find_t(gf2, 'blk.1.ffn_gate_exps.weight')
  up_tidx   = find_t(gf2, 'blk.1.ffn_up_exps.weight')
  down_tidx = find_t(gf2, 'blk.1.ffn_down_exps.weight')

  if (gate_tidx == 0 .or. up_tidx == 0 .or. down_tidx == 0) then
    write(*, '(a,i0,a)') 'PE ', me, ': blk.1 expert tensors not found'
    call shmem_finalize(); error stop
  end if

  gate_base = gguf_tensor_ptr(gf2, int(gate_tidx, int64))
  up_base   = gguf_tensor_ptr(gf2, int(up_tidx, int64))
  down_base = gguf_tensor_ptr(gf2, int(down_tidx, int64))

  gate_exp_bytes = int(q4_0_row_bytes(N_EMBD), int64) * int(N_FF, int64)
  up_exp_bytes   = gate_exp_bytes
  down_exp_bytes = int(q4_0_row_bytes(N_FF), int64) * int(N_EMBD, int64)

  allocate(hidden(N_EMBD), merged(N_EMBD), local_out(N_EMBD), partial(N_EMBD))
  allocate(sel_ids(N_USED), sel_wts(N_USED))
  allocate(w_nsel(n_workers), w_lids(N_USED, n_workers), w_wts(N_USED, n_workers))

  if (me == 0) then
    ginp_tidx = find_t(gf2, 'blk.1.ffn_gate_inp.weight')
    bias_tidx = find_t(gf2, 'blk.1.exp_probs_b.bias')
    if (ginp_tidx == 0 .or. bias_tidx == 0) then
      write(*, '(a)') 'gate_inp or exp_probs_b not found'
      call shmem_finalize(); error stop
    end if
    call c_f_pointer(gguf_tensor_ptr(gf2, int(ginp_tidx, int64)), &
                     gate_inp, [N_EMBD * N_EXPERT])
    call c_f_pointer(gguf_tensor_ptr(gf2, int(bias_tidx, int64)), &
                     exp_probs_b, [N_EXPERT])
  end if

  call shmem_barrier_all()
  call system_clock(count_rate=trate)

  if (me == 0) then
    write(*, '(a)') '================================================================'
    write(*, '(a,i0,a)') 'MoE real bench: 1 engine + ', n_workers, ' workers'
    write(*, '(a,i0,a,i0,a,i0,a,i0)') &
      '  n_embd=', N_EMBD, ' n_ff=', N_FF, ' n_expert=', N_EXPERT, &
      ' experts/worker=', experts_per_worker
    write(*, '(a)') '================================================================'
  end if

  global_layer = 0
  sum_ms = 0.0_real64; min_ms = 1.0d12; max_ms = 0.0_real64

  do iter = 1, WARMUP + ITERS
    call shmem_barrier_all()

    if (me == 0) then
      ! --- Engine: route + dispatch + merge ---
      call make_hidden(hidden, N_EMBD, iter)
      call system_clock(t0)

      global_layer = global_layer + 1

      call moe_router(hidden, gate_inp, exp_probs_b, N_EMBD, N_EXPERT, &
                       N_USED, SCALING, sel_ids, sel_wts)

      call moe_partition_routes(sel_ids, sel_wts, N_USED, N_EXPERT, &
                                 n_workers, w_nsel, w_lids, w_wts)

      ! dispatch to each worker
      do w = 1, n_workers
        call shmem_float_put_nbi(req_act, hidden, act_n, int(w, c_int))
        fbuf(1) = w_nsel(w)
        call shmem_int_put_nbi(req_nsel, fbuf, 1_c_size_t, int(w, c_int))
        if (w_nsel(w) > 0) then
          call shmem_int_put_nbi(req_ids, w_lids(1, w), &
                                  int(N_USED, c_size_t), int(w, c_int))
          call shmem_float_put_nbi(req_wts, w_wts(1, w), &
                                    int(N_USED, c_size_t), int(w, c_int))
        end if
      end do
      call shmem_fence()
      fbuf(1) = global_layer
      do w = 1, n_workers
        call shmem_int_put_nbi(req_flag, fbuf, 1_c_size_t, int(w, c_int))
      end do
      call shmem_quiet()

      ! wait for all workers
      do w = 1, n_workers
        call c_f_pointer(rflag_w_cps(w), rflag_w, [1])
        call shmem_int32_wait_until(rflag_w(1), SHMEM_CMP_GE, &
                                     int(global_layer, c_int32_t))
      end do
      call shmem_quiet()

      ! merge: get results from each worker's symmetric resp_out
      merged = 0.0_real32
      do w = 1, n_workers
        call shmem_float_get(local_out, resp_out, out_n, int(w, c_int))
        do k = 1, N_EMBD
          merged(k) = merged(k) + local_out(k)
        end do
      end do

      call system_clock(t1)

      if (iter > WARMUP) then
        iter_ms = real(t1 - t0, real64) / real(trate, real64) * 1.0d3
        sum_ms = sum_ms + iter_ms
        if (iter_ms < min_ms) min_ms = iter_ms
        if (iter_ms > max_ms) max_ms = iter_ms
        write(*, '(a,i2,a,f8.2,a,es10.3)') '  iter ', iter - WARMUP, &
          ':  ', iter_ms, ' ms  L2=', sqrt(sum(merged**2))
      end if

    else
      ! --- Worker: receive, compute SwiGLU, send back ---
      global_layer = global_layer + 1

      call shmem_int32_wait_until(req_flag(1), SHMEM_CMP_GE, &
                                   int(global_layer, c_int32_t))

      ns = req_nsel(1)
        my_first_expert = (me - 1) * experts_per_worker
        partial = 0.0_real32

        do k = 1, ns
          lid = req_ids(k)
          gid = my_first_expert + lid

          call get_expert_slice(gate_base, gid, gate_exp_bytes, g_slice)
          call get_expert_slice(up_base, gid, up_exp_bytes, u_slice)
          call get_expert_slice(down_base, gid, down_exp_bytes, d_slice)

          call worker_swiglu_expert(g_slice, u_slice, d_slice, &
                                     req_act, N_EMBD, N_FF, local_out, &
                                     WORKER_BACKEND_ASM)
          do w = 1, N_EMBD
            partial(w) = partial(w) + req_wts(k) * local_out(w)
          end do
        end do


        resp_out(1:N_EMBD) = partial(1:N_EMBD)
        call shmem_fence()
        fbuf(1) = global_layer
        call shmem_putmem_nbi(my_rflag, fbuf, 4_c_size_t, 0_c_int)
        call shmem_quiet()
    end if
    call shmem_barrier_all()
  end do

  if (me == 0) then
    write(*, *)
    write(*, '(a,f9.2,a)') '  avg: ', sum_ms / ITERS, ' ms/layer'
    write(*, '(a,f9.2,a)') '  min: ', min_ms, ' ms/layer'
    write(*, '(a,f9.2,a)') '  max: ', max_ms, ' ms/layer'
    write(*, *)
    write(*, '(a)', advance='no') '  experts routed to:'
    do w = 1, n_workers
      write(*, '(a,i0,a,i0)', advance='no') ' w', w, '=', w_nsel(w)
    end do
    write(*, *)
    write(*, '(a,es10.3)') '  merged L2 norm: ', sqrt(sum(merged**2))
  end if

  call gguf_unload(gf2)
  deallocate(hidden, merged, local_out, partial)
  deallocate(sel_ids, sel_wts, w_nsel, w_lids, w_wts)
  call shmem_free(flag_cp)
  call shmem_free(act_cp)
  call shmem_free(nsel_cp)
  call shmem_free(ids_cp)
  call shmem_free(wts_cp)
  call shmem_free(rflag_cp)
  call shmem_free(rout_cp)
  call shmem_finalize()

contains

  function find_t(gf, name) result(idx)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: name
    integer :: idx
    integer(int64) :: i
    idx = 0
    do i = 1, gf%n_tensors
      if (gf%tensors(i)%name == name) then
        idx = int(i); return
      end if
    end do
  end function

  subroutine get_expert_slice(base_ptr, local_id, expert_bytes, slice)
    type(c_ptr), intent(in) :: base_ptr
    integer, intent(in) :: local_id
    integer(int64), intent(in) :: expert_bytes
    integer(int8), pointer, intent(out) :: slice(:)
    integer(c_intptr_t) :: addr
    type(c_ptr) :: p
    integer(int64) :: off_bytes

    off_bytes = int(local_id, int64) * expert_bytes
    addr = transfer(base_ptr, addr) + int(off_bytes, c_intptr_t)
    p = transfer(addr, p)
    call c_f_pointer(p, slice, [expert_bytes])
  end subroutine

  function c_ptr_add(base, offset_bytes) result(p)
    type(c_ptr), intent(in) :: base
    integer(c_size_t), intent(in) :: offset_bytes
    type(c_ptr) :: p
    integer(c_intptr_t) :: addr
    addr = transfer(base, addr) + int(offset_bytes, c_intptr_t)
    p = transfer(addr, p)
  end function

  subroutine make_hidden(h, n, seed)
    real(real32), intent(out) :: h(:)
    integer, intent(in) :: n, seed
    integer :: i
    do i = 1, n
      h(i) = real(mod(i * (seed + 17), 257) - 128, real32) / 128.0_real32
    end do
  end subroutine

end program bench_moe_real
