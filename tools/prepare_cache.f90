! prepare_cache.f90 — Pre-populate /dev/shm expert weight cache for workers.
! Run once per node (not under oshrun). Reads GGUF from NFS, writes to
! /dev/shm/numa{0,1}/kimi-w{N}-experts.bin with header + hash validation.
!
! Layout per worker: 80 experts/layer × 60 layers × 3 projections (gate/up/down)
!   Positions 0..47 = primary experts (round-robin: worker w owns experts w*48..(w+1)*48-1)
!   Positions 48..79 = replicas from foreign workers (interleaved round-robin)
!
! Usage: prepare_cache <shard-1.gguf> [--n-total 80] [--node-id N] [--n-workers 8]
program prepare_cache
  use iso_c_binding
  use iso_fortran_env, only: int8, int32, int64, real32
  use fmmap, only: mmap_t, mmap_open_rw, mmap_open_populate, mmap_close
  use model, only: model_t, model_load, model_unload, model_tensor_ptr
  use moe, only: moe_config_t, moe_config_hash, moe_expert_owner, moe_replica_local_id
  use quant, only: q4_0_row_bytes
  implicit none

  integer, parameter :: N_EMBD = 7168, N_FF = 2048
  integer, parameter :: N_EXPERT = 384, N_LAYERS = 61, N_MOE_LAYERS = 60
  integer, parameter :: CACHE_HEADER_SIZE = 64
  integer, parameter :: CACHE_MAGIC = int(Z'454D494B')

  character(len=512) :: gguf_path, shm_path, tname, arg
  type(model_t) :: mdl
  type(moe_config_t) :: moe_cfg
  integer :: node_id = -1, n_workers = 8
  integer :: socket, w_id, il, i
  integer(int64) :: gate_exp_bytes, up_exp_bytes, down_exp_bytes
  integer(int64) :: layer_bytes, total_payload, total_bytes
  integer(int64) :: t0, t1, trate, my_hash, file_hash
  type(c_ptr) :: mmap_ptr
  type(mmap_t) :: shm
  integer(int8), pointer :: shm_ptr(:)
  integer(int32), pointer :: hdr_i32(:)
  integer(int64), pointer :: hdr_i64(:)
  integer(c_intptr_t) :: base_addr
  type(c_ptr) :: pp
  real(real32) :: copy_gb
  character(len=64) :: hostname

  ! Parse args
  if (command_argument_count() < 1) then
    write(*,'(a)') 'Usage: prepare_cache <shard-1.gguf> [--n-total N] ' // &
         '[--node-id N] [--n-workers N]'
    stop
  end if
  call get_command_argument(1, gguf_path)
  i = 2
  do while (i <= command_argument_count())
    call get_command_argument(i, arg)
    if (arg == '--n-total') then
      call get_command_argument(i+1, arg); read(arg,*) moe_cfg%n_total; i = i + 2
    else if (arg == '--node-id') then
      call get_command_argument(i+1, arg); read(arg,*) node_id; i = i + 2
    else if (arg == '--n-workers') then
      call get_command_argument(i+1, arg); read(arg,*) n_workers; i = i + 2
    else
      i = i + 1
    end if
  end do

  moe_cfg%n_primary = N_EXPERT / n_workers
  moe_cfg%n_replicas = moe_cfg%n_total - moe_cfg%n_primary

  ! Auto-detect node-id from hostname if not specified
  if (node_id < 0) then
    block
      interface
        integer(c_int) function gethostname_c(buf, buflen) bind(C, name='gethostname')
          import :: c_int, c_size_t
          character, intent(out) :: buf(*)
          integer(c_size_t), value :: buflen
        end function
      end interface
      integer(c_size_t) :: hlen
      integer(c_int) :: rc
      hostname = ' '
      hlen = 512_c_size_t
      rc = gethostname_c(hostname, hlen)
    end block
    if (index(hostname, 'h262-1') > 0) then; node_id = 0
    else if (index(hostname, 'h262-2') > 0) then; node_id = 1
    else if (index(hostname, 'h262-3') > 0) then; node_id = 2
    else if (index(hostname, 'h262-4') > 0) then; node_id = 3
    else
      write(*,'(a,a)') 'Cannot detect node-id from hostname: ', trim(hostname)
      write(*,'(a)') 'Use --node-id N'
      stop
    end if
  end if

  write(*,'(a,i0,a,i0,a,i0,a,i0)') 'prepare_cache: node=', node_id, &
       ' n_primary=', moe_cfg%n_primary, ' n_replicas=', moe_cfg%n_replicas, &
       ' n_total=', moe_cfg%n_total

  ! Load model (mmap, lazy)
  mdl = model_load(trim(gguf_path))
  if (.not. mdl%loaded) then
    write(*,'(a)') 'FATAL: model_load failed'; stop
  end if

  ! Expert sizes (per expert per layer)
  gate_exp_bytes = int(q4_0_row_bytes(N_EMBD), int64) * int(N_FF, int64)
  up_exp_bytes = gate_exp_bytes
  down_exp_bytes = int(q4_0_row_bytes(N_FF), int64) * int(N_EMBD, int64)

  ! Cache layout: [gate n_total×60L] [up n_total×60L] [down n_total×60L]
  layer_bytes = int(moe_cfg%n_total, int64) * gate_exp_bytes  ! same for gate/up
  total_payload = layer_bytes * N_MOE_LAYERS * 2 + &  ! gate + up
       int(moe_cfg%n_total, int64) * down_exp_bytes * N_MOE_LAYERS
  total_bytes = int(CACHE_HEADER_SIZE, int64) + total_payload
  copy_gb = real(total_payload) / 1.0e9

  ! Process both sockets on this node
  do socket = 0, 1
    w_id = node_id * 2 + socket + 1  ! 1-based
    my_hash = moe_config_hash(moe_cfg, n_workers, w_id)

    write(shm_path, '(a,i0,a,i0,a)') '/dev/shm/numa', socket, &
         '/kimi-w', w_id - 1, '-experts.bin'

    ! Check if cache already valid (magic + config hash)
    shm = mmap_open_populate(trim(shm_path))
    if (int(shm%len, int64) == total_bytes) then
      call c_f_pointer(shm%ptr, hdr_i32, [16])
      call c_f_pointer(shm%ptr, hdr_i64, [8])
      file_hash = hdr_i64(2)
      if (hdr_i32(1) == CACHE_MAGIC .and. file_hash == my_hash) then
        write(*,'(a,a)') '  SKIP (valid): ', trim(shm_path)
        call mmap_close(shm)
        cycle
      end if
    end if
    if (shm%len > 0) call mmap_close(shm)

    ! Create and fill
    write(*,'(a,a,a,f5.1,a)') '  WRITE: ', trim(shm_path), ' (', copy_gb, ' GB)'
    shm = mmap_open_rw(trim(shm_path), int(total_bytes, c_size_t))
    if (shm%len == 0) then
      write(*,'(a)') '  FATAL: cannot create shm file'; stop
    end if

    ! Write header (magic + version + config hash)
    call c_f_pointer(shm%ptr, hdr_i32, [16])
    call c_f_pointer(shm%ptr, hdr_i64, [8])
    hdr_i32(1) = CACHE_MAGIC
    hdr_i32(2) = 2  ! version 2 (worker-centric layout)
    hdr_i64(2) = my_hash

    ! Payload pointer
    base_addr = transfer(shm%ptr, base_addr) + CACHE_HEADER_SIZE
    pp = transfer(base_addr, pp)
    call c_f_pointer(pp, shm_ptr, [total_payload])

    ! Copy experts layer by layer
    call system_clock(count_rate=trate)
    call system_clock(t0)

    do il = 1, N_MOE_LAYERS
      call copy_layer_experts(il, 'gate', gate_exp_bytes, 0_int64)
      call copy_layer_experts(il, 'up', up_exp_bytes, layer_bytes * N_MOE_LAYERS)
      call copy_layer_experts(il, 'down', down_exp_bytes, &
           layer_bytes * N_MOE_LAYERS * 2)

      if (mod(il, 10) == 0) write(*,'(a,i0,a,i0)') '    layer ', il, '/', N_MOE_LAYERS
    end do
    call system_clock(t1)
    write(*,'(a,f6.1,a,f5.2,a)') '    done in ', &
         real(t1-t0)/real(trate), 's (', &
         copy_gb / max(real(t1-t0)/real(trate), 0.001), ' GB/s)'

    call mmap_close(shm)
  end do

  call model_unload(mdl)
  write(*,'(a)') 'prepare_cache: done'

contains

  subroutine copy_layer_experts(layer, proj_name, exp_bytes, section_offset)
    integer, intent(in) :: layer
    character(*), intent(in) :: proj_name
    integer(int64), intent(in) :: exp_bytes, section_offset
    integer :: local_id, global_eid, foreign_w, r, delta, idx
    integer(int64) :: dst_offset
    type(c_ptr) :: tensor_ptr
    integer(int8), pointer :: src(:), dst(:)
    integer(c_intptr_t) :: sa, da
    type(c_ptr) :: sp, dp
    character(len=80) :: tensor_name

    write(tensor_name, '(a,i0,a,a,a)') 'blk.', layer, '.ffn_', trim(proj_name), '_exps.weight'
    tensor_ptr = model_tensor_ptr(mdl, trim(tensor_name))
    if (.not. c_associated(tensor_ptr)) then
      write(*,'(a,a)') '  FATAL: tensor not found: ', trim(tensor_name)
      stop
    end if

    ! Copy each expert to its position in the cache
    do local_id = 0, moe_cfg%n_total - 1
      if (local_id < moe_cfg%n_primary) then
        ! Primary: global expert = (w_id-1)*n_primary + local_id
        global_eid = (w_id - 1) * moe_cfg%n_primary + local_id
      else
        ! Replica: decode which global expert this slot holds
        r = local_id - moe_cfg%n_primary
        delta = mod(r, 7)
        idx = r / 7
        foreign_w = mod((w_id - 1) + 1 + delta, n_workers)  ! 0-based foreign worker
        global_eid = foreign_w * moe_cfg%n_primary + idx
      end if

      ! Source: tensor_ptr + global_eid * exp_bytes
      sa = transfer(tensor_ptr, sa) + int(global_eid, c_intptr_t) * int(exp_bytes, c_intptr_t)
      sp = transfer(sa, sp)
      call c_f_pointer(sp, src, [exp_bytes])

      ! Destination: shm_ptr at section_offset + (layer-1)*n_total*exp_bytes + local_id*exp_bytes
      dst_offset = section_offset + &
           int(layer - 1, int64) * int(moe_cfg%n_total, int64) * exp_bytes + &
           int(local_id, int64) * exp_bytes
      da = transfer(c_loc(shm_ptr(1)), da) + int(dst_offset, c_intptr_t)
      dp = transfer(da, dp)
      call c_f_pointer(dp, dst, [exp_bytes])

      dst(1:exp_bytes) = src(1:exp_bytes)
    end do
  end subroutine

end program prepare_cache
