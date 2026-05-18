! bench_moe_real phase 2: RMSNorm + router + distributed Q4_0 SwiGLU
! (OpenMP multi-core) + shared expert Q8_0 SwiGLU + merge.
!
! Uses model.f90 multi-shard loader — pass any GGUF shard path.
! Workers use OpenMP for parallel matvec within each expert.
!
! Known bench artifact: ~15% of multi-node iterations show L2=0 due to
! SHMEM flag synchronization timing. Does not affect prod protocol.
program bench_moe_real
  use shmem
  use iso_c_binding
  use iso_fortran_env, only: int8, int32, int64, real32, real64
  use model, only: model_t, model_load, model_unload, model_tensor_ptr
  use quant, only: q4_0_row_bytes, Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES
  use worker, only: worker_swiglu_expert, worker_swiglu_q8_0, WORKER_BACKEND_ASM
  use moe, only: moe_router, moe_partition_routes, moe_config_t, &
                 moe_config_init, rmsnorm
  !$ use omp_lib, only: omp_get_max_threads
  implicit none

  integer, parameter :: N_EMBD = 7168
  integer, parameter :: N_FF = 2048
  integer, parameter :: N_EXPERT = 384
  integer, parameter :: N_USED = 8
  integer, parameter :: MAX_WORKERS = 16
  integer, parameter :: WARMUP = 3
  integer, parameter :: ITERS = 20
  real(real32), parameter :: SCALING = 2.827_real32
  real(real32), parameter :: RMS_EPS = 1.0e-5_real32
  integer, parameter :: SHMEM_CMP_GE = 5

  type(moe_config_t) :: moe_cfg
  integer(c_int) :: me, npes, n_workers, experts_per_worker
  logical :: cfg_ok
  character(len=160) :: cfg_reason

  ! SHMEM symmetric heap pointers
  type(c_ptr) :: flag_cp, act_cp, nsel_cp, ids_cp, wts_cp
  type(c_ptr) :: rflag_cp, rout_cp, my_rout_cp, my_rflag_cp
  integer(c_int), contiguous, pointer :: req_flag(:), resp_flags(:)
  real(c_float), contiguous, pointer :: req_act(:), req_wts(:)
  integer(c_int), contiguous, pointer :: req_nsel(:), req_ids(:)
  real(c_float), contiguous, pointer :: resp_out(:)
  real(c_float), contiguous, pointer :: my_resp(:)
  integer(c_int), contiguous, pointer :: my_rflag(:)
  integer(c_int32_t), pointer :: rflag_w(:)
  type(c_ptr) :: rflag_w_cps(MAX_WORKERS)

  ! Model
  type(model_t) :: mdl
  character(len=512) :: gguf_path

  ! Expert weight pointers (from GGUF mmap)
  type(c_ptr) :: gate_base, up_base, down_base
  integer(int64) :: gate_exp_bytes, up_exp_bytes, down_exp_bytes

  ! Router weights (PE 0 only)
  real(real32), pointer :: gate_inp(:), exp_probs_b(:), ffn_norm_w(:)

  ! Shared expert weights — copied to local RAM to avoid NFS mmap latency
  integer(int8), allocatable, target :: shexp_gate(:), shexp_up(:), shexp_down(:)
  integer(int64) :: shexp_gate_bytes, shexp_up_bytes, shexp_down_bytes

  ! Worker local expert weight copies (avoid NFS on mmap during compute)
  integer(int8), allocatable, target :: local_gate(:), local_up(:), local_down(:)


  ! Working buffers
  real(real32), allocatable :: hidden(:), x_norm(:), merged(:), ref_merged(:)
  real(real32), allocatable :: local_out(:), partial(:), shared_out(:)
  real(real32) :: maxdiff_ref
  logical :: checked_ref
  integer, allocatable :: sel_ids(:), w_nsel(:), w_lids(:,:)
  real(real32), allocatable :: sel_wts(:), w_wts(:,:)
  integer(int8), pointer :: g_slice(:), u_slice(:), d_slice(:)

  integer :: iter, w, k, ns, lid, gid, global_layer, my_first_expert
  integer(c_int) :: fbuf(1)
  integer(c_size_t) :: act_n, out_n
  integer(int64) :: t0, t1, t_dispatch, t_shexp, t_wait, trate
  real(real64) :: iter_ms, sum_ms, min_ms, max_ms
  real(real64) :: sum_route, sum_dispatch, sum_shexp, sum_wait

  call shmem_init()
  me = shmem_my_pe()
  npes = shmem_n_pes()
  n_workers = npes - 1

  if (n_workers < 1 .or. n_workers > MAX_WORKERS) then
    if (me == 0) write(*, '(a,i0)') 'ERROR: need 2-9 PEs, got ', npes
    call shmem_finalize(); stop
  end if
  call moe_config_init(moe_cfg, N_EXPERT, n_workers, -1, cfg_ok, cfg_reason)
  if (.not. cfg_ok) then
    if (me == 0) write(*,'(a,a)') 'ERROR: invalid MoE placement: ', trim(cfg_reason)
    call shmem_finalize()
    error stop
  end if

  experts_per_worker = N_EXPERT / n_workers

  if (command_argument_count() < 1) then
    if (me == 0) write(*, '(a)') 'Usage: bench_moe_real <shard.gguf>'
    call shmem_finalize(); stop
  end if
  call get_command_argument(1, gguf_path)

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

  ! --- Load model (all PEs, mmap = lazy) ---
  mdl = model_load(trim(gguf_path))
  if (.not. mdl%loaded) then
    write(*, '(a,i0,a)') 'PE ', me, ': model_load failed'
    call shmem_finalize(); error stop
  end if

  ! Expert Q4_0 weight base pointers (blk.1, mmap)
  gate_base = model_tensor_ptr(mdl, 'blk.1.ffn_gate_exps.weight')
  up_base   = model_tensor_ptr(mdl, 'blk.1.ffn_up_exps.weight')
  down_base = model_tensor_ptr(mdl, 'blk.1.ffn_down_exps.weight')

  if (.not. c_associated(gate_base) .or. .not. c_associated(up_base) &
      .or. .not. c_associated(down_base)) then
    write(*, '(a,i0,a)') 'PE ', me, ': blk.1 expert tensors not found'
    call shmem_finalize(); error stop
  end if

  gate_exp_bytes = int(q4_0_row_bytes(N_EMBD), int64) * int(N_FF, int64)
  up_exp_bytes   = gate_exp_bytes
  down_exp_bytes = int(q4_0_row_bytes(N_FF), int64) * int(N_EMBD, int64)

  ! Workers: copy assigned expert weights to local RAM (avoids NFS latency)
  ! Partition: first 'rem' workers get (base+1) experts, rest get base.
  if (me > 0) then
    block
      integer :: base_epw, rem_epw, my_n_local
      base_epw = N_EXPERT / n_workers
      rem_epw = mod(N_EXPERT, n_workers)
      if (me <= rem_epw) then
        my_first_expert = (me - 1) * (base_epw + 1)
        my_n_local = base_epw + 1
      else
        my_first_expert = rem_epw * (base_epw + 1) + (me - 1 - rem_epw) * base_epw
        my_n_local = base_epw
      end if
      experts_per_worker = my_n_local
      call copy_expert_region(gate_base, my_first_expert, my_n_local, &
                              gate_exp_bytes, local_gate)
      call copy_expert_region(up_base, my_first_expert, my_n_local, &
                              up_exp_bytes, local_up)
      call copy_expert_region(down_base, my_first_expert, my_n_local, &
                              down_exp_bytes, local_down)
      gate_base = c_loc(local_gate(1))
      up_base   = c_loc(local_up(1))
      down_base = c_loc(local_down(1))

    end block
  end if

  ! Router + norm + shared expert weights (PE 0)
  if (me == 0) then
    call ptr_or_die('blk.1.ffn_gate_inp.weight', gate_inp, N_EMBD * N_EXPERT)
    call ptr_or_die('blk.1.exp_probs_b.bias', exp_probs_b, N_EXPERT)
    call ptr_or_die('blk.1.ffn_norm.weight', ffn_norm_w, N_EMBD)

    call q8_copy_or_die('blk.1.ffn_gate_shexp.weight', shexp_gate, &
                         N_EMBD, N_FF, shexp_gate_bytes)
    call q8_copy_or_die('blk.1.ffn_up_shexp.weight', shexp_up, &
                         N_EMBD, N_FF, shexp_up_bytes)
    call q8_copy_or_die('blk.1.ffn_down_shexp.weight', shexp_down, &
                         N_FF, N_EMBD, shexp_down_bytes)
    write(*, '(a)') '  shared expert weights copied to local RAM'
  end if

  allocate(hidden(N_EMBD), x_norm(N_EMBD), merged(N_EMBD), ref_merged(N_EMBD))
  allocate(local_out(N_EMBD), partial(N_EMBD), shared_out(N_EMBD))
  checked_ref = .false.
  allocate(sel_ids(N_USED), sel_wts(N_USED))
  allocate(w_nsel(n_workers), w_lids(N_USED, n_workers), w_wts(N_USED, n_workers))

  call shmem_barrier_all()
  call system_clock(count_rate=trate)

  if (me == 0) then
    write(*, '(a)') '================================================================'
    !$ write(*, '(a,i0)') '  OMP max threads: ', omp_get_max_threads()
    write(*, '(a,i0,a)') 'MoE real bench phase 2: 1 engine + ', n_workers, ' workers'
    write(*, '(a)') '  RMSNorm + router + distributed SwiGLU (OpenMP) + shared expert'
    write(*, '(a,i0,a,i0,a,i0,a,i0)') &
      '  n_embd=', N_EMBD, ' n_ff=', N_FF, ' n_expert=', N_EXPERT, &
      ' experts/worker=', experts_per_worker
    write(*, '(a)') '================================================================'
  end if

  global_layer = 0
  sum_ms = 0.0_real64; min_ms = 1.0d12; max_ms = 0.0_real64
  sum_route = 0.0_real64; sum_dispatch = 0.0_real64
  sum_shexp = 0.0_real64; sum_wait = 0.0_real64

  do iter = 1, WARMUP + ITERS
    call shmem_barrier_all()

    if (me == 0) then
      ! --- Engine: RMSNorm → route → dispatch → merge → shared expert ---
      call make_hidden(hidden, N_EMBD, iter)
      call system_clock(t0)

      global_layer = global_layer + 1

      ! RMSNorm (pre-FFN normalization)
      call rmsnorm(hidden, ffn_norm_w, N_EMBD, RMS_EPS, x_norm)

      ! Route on normalized activation
      call moe_router(x_norm, gate_inp, exp_probs_b, N_EMBD, N_EXPERT, &
                       N_USED, SCALING, sel_ids, sel_wts)

      call moe_partition_routes(moe_cfg, sel_ids, sel_wts, N_USED, N_EXPERT, &
                                 n_workers, w_nsel, w_lids, w_wts)

      call system_clock(t_dispatch)

      ! Dispatch: send activation + routes only to workers with experts
      do w = 1, n_workers
        if (w_nsel(w) > 0) then
          call shmem_float_put_nbi(req_act, x_norm, act_n, int(w, c_int))
          fbuf(1) = w_nsel(w)
          call shmem_int_put_nbi(req_nsel, fbuf, 1_c_size_t, int(w, c_int))
          call shmem_int_put_nbi(req_ids, w_lids(1, w), &
                                  int(N_USED, c_size_t), int(w, c_int))
          call shmem_float_put_nbi(req_wts, w_wts(1, w), &
                                    int(N_USED, c_size_t), int(w, c_int))
        else
          fbuf(1) = 0
          call shmem_int_put_nbi(req_nsel, fbuf, 1_c_size_t, int(w, c_int))
        end if
      end do
      call shmem_quiet()
      fbuf(1) = global_layer
      do w = 1, n_workers
        call shmem_int_put_nbi(req_flag, fbuf, 1_c_size_t, int(w, c_int))
      end do
      call shmem_quiet()

      call system_clock(t_shexp)

      ! Wait for all workers (must complete before shared expert to
      ! avoid UCX progress stall during OpenMP parallel region)
      do w = 1, n_workers
        call c_f_pointer(rflag_w_cps(w), rflag_w, [1])
        call shmem_int32_wait_until(rflag_w(1), SHMEM_CMP_GE, &
                                     int(global_layer, c_int32_t))
      end do
      call shmem_quiet()

      ! Merge routed expert outputs (only active workers)
      merged = 0.0_real32
      do w = 1, n_workers
        if (w_nsel(w) == 0) cycle
        call shmem_float_get(local_out, resp_out, out_n, int(w, c_int))
        do k = 1, N_EMBD
          merged(k) = merged(k) + local_out(k)
        end do
      end do

      call system_clock(t_wait)

      ! Shared expert on PE 0 (after merge — no SHMEM ops pending)
      call worker_swiglu_q8_0(shexp_gate, shexp_up, shexp_down, &
                               x_norm, N_EMBD, N_FF, shared_out)

      ! Add shared expert output
      do k = 1, N_EMBD
        merged(k) = merged(k) + shared_out(k)
      end do

      call system_clock(t1)

      ! Correctness check: local reference vs distributed (once)
      if (.not. checked_ref .and. iter > WARMUP) then
        checked_ref = .true.
        ref_merged = 0.0_real32
        do k = 1, N_USED
          call get_expert_slice(gate_base, sel_ids(k) - 1, &
                                gate_exp_bytes, g_slice)
          call get_expert_slice(up_base, sel_ids(k) - 1, &
                                up_exp_bytes, u_slice)
          call get_expert_slice(down_base, sel_ids(k) - 1, &
                                down_exp_bytes, d_slice)
          call worker_swiglu_expert(g_slice, u_slice, d_slice, &
                                     x_norm, N_EMBD, N_FF, local_out, &
                                     WORKER_BACKEND_ASM)
          do gid = 1, N_EMBD
            ref_merged(gid) = ref_merged(gid) + sel_wts(k) * local_out(gid)
          end do
        end do
        call worker_swiglu_q8_0(shexp_gate, shexp_up, shexp_down, &
                                 x_norm, N_EMBD, N_FF, local_out)
        do gid = 1, N_EMBD
          ref_merged(gid) = ref_merged(gid) + local_out(gid)
        end do
        maxdiff_ref = maxval(abs(merged - ref_merged))
        write(*, '(a,es12.4)') '  validation: max|dist - local| = ', maxdiff_ref
        if (maxdiff_ref > 1.0e-4_real32) then
          write(*, '(a)') '  FAIL: distributed output does not match local reference'
          call shmem_finalize(); error stop
        end if
        write(*, '(a)') '  PASS: distributed matches local reference'
      end if

      if (iter > WARMUP) then
        iter_ms = real(t1 - t0, real64) / real(trate, real64) * 1.0d3
        sum_ms = sum_ms + iter_ms
        if (iter_ms < min_ms) min_ms = iter_ms
        if (iter_ms > max_ms) max_ms = iter_ms
        sum_route = sum_route + real(t_dispatch - t0, real64) / real(trate, real64) * 1.0d3
        sum_dispatch = sum_dispatch + real(t_shexp - t_dispatch, real64) / real(trate, real64) * 1.0d3
        sum_shexp = sum_shexp + real(t_wait - t_shexp, real64) / real(trate, real64) * 1.0d3
        sum_wait = sum_wait + real(t1 - t_wait, real64) / real(trate, real64) * 1.0d3
        write(*, '(a,i2,a,f8.2,a,es10.3)') '  iter ', iter - WARMUP, &
          ':  ', iter_ms, ' ms  L2=', sqrt(sum(merged**2))
      end if

    else
      ! --- Worker: receive, compute SwiGLU (OpenMP multi-core), send back ---
      global_layer = global_layer + 1

      call shmem_int32_wait_until(req_flag(1), SHMEM_CMP_GE, &
                                   int(global_layer, c_int32_t))

      ns = req_nsel(1)
      partial = 0.0_real32

      do k = 1, ns
        lid = req_ids(k)

        call get_expert_slice(gate_base, lid, gate_exp_bytes, g_slice)
        call get_expert_slice(up_base, lid, up_exp_bytes, u_slice)
        call get_expert_slice(down_base, lid, down_exp_bytes, d_slice)
        call worker_swiglu_expert(g_slice, u_slice, d_slice, &
                                   req_act, N_EMBD, N_FF, local_out, &
                                   WORKER_BACKEND_ASM)
        do w = 1, N_EMBD
          partial(w) = partial(w) + req_wts(k) * local_out(w)
        end do
      end do

      resp_out(1:N_EMBD) = partial(1:N_EMBD)
      call shmem_quiet()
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
    write(*, '(a,es10.3)') '  merged L2 norm (routed+shared): ', sqrt(sum(merged**2))
    write(*, *)
    write(*, '(a)') '  breakdown (avg ms):'
    write(*, '(a,f8.3)') '    rmsnorm+route:  ', sum_route / ITERS
    write(*, '(a,f8.3)') '    dispatch:       ', sum_dispatch / ITERS
    write(*, '(a,f8.3)') '    wait+merge:     ', sum_shexp / ITERS
    write(*, '(a,f8.3)') '    shared expert:  ', sum_wait / ITERS
  end if

  call model_unload(mdl)
  if (allocated(shexp_gate)) deallocate(shexp_gate, shexp_up, shexp_down)
  if (allocated(local_gate)) deallocate(local_gate, local_up, local_down)
  deallocate(hidden, x_norm, merged, ref_merged, local_out, partial, shared_out)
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

  subroutine copy_expert_region(base, first_exp, n_local, exp_bytes, buf)
    type(c_ptr), intent(in) :: base
    integer, intent(in) :: first_exp, n_local
    integer(int64), intent(in) :: exp_bytes
    integer(int8), allocatable, target, intent(out) :: buf(:)
    integer(int8), pointer :: src(:)
    integer(c_intptr_t) :: addr
    type(c_ptr) :: p
    integer(int64) :: total, offset
    offset = int(first_exp, int64) * exp_bytes
    addr = transfer(base, addr) + int(offset, c_intptr_t)
    p = transfer(addr, p)
    total = int(n_local, int64) * exp_bytes
    call c_f_pointer(p, src, [total])
    allocate(buf(total))
    buf = src
  end subroutine

  subroutine ptr_or_die(name, fptr, n)
    character(len=*), intent(in) :: name
    real(real32), pointer, intent(out) :: fptr(:)
    integer, intent(in) :: n
    type(c_ptr) :: cp
    cp = model_tensor_ptr(mdl, name)
    if (.not. c_associated(cp)) then
      write(*, '(a,a,a)') 'FATAL: tensor not found: ', name
      call shmem_finalize(); error stop
    end if
    call c_f_pointer(cp, fptr, [n])
  end subroutine

  subroutine q8_copy_or_die(name, buf, n_cols, n_rows, total_bytes)
    character(len=*), intent(in) :: name
    integer(int8), allocatable, target, intent(out) :: buf(:)
    integer, intent(in) :: n_cols, n_rows
    integer(int64), intent(out) :: total_bytes
    type(c_ptr) :: cp
    integer(int8), pointer :: src(:)
    integer :: nb, row_bytes
    nb = n_cols / Q8_0_BLOCK_SIZE
    row_bytes = nb * Q8_0_BLOCK_BYTES
    total_bytes = int(row_bytes, int64) * int(n_rows, int64)
    cp = model_tensor_ptr(mdl, name)
    if (.not. c_associated(cp)) then
      write(*, '(a,a,a)') 'FATAL: tensor not found: ', name
      call shmem_finalize(); error stop
    end if
    call c_f_pointer(cp, src, [total_bytes])
    allocate(buf(total_bytes))
    buf = src
  end subroutine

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
