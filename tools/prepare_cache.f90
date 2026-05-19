! prepare_cache.f90 — Pre-populate /dev/shm expert weight cache for workers.
! Run once per node (not under oshrun). Reads GGUF via pread (no mmap page
! cache buildup) + posix_fadvise(FADV_DONTNEED) to evict NFS pages.
!
! Layout per worker: n_total experts/layer × n_moe_layers × 3 projections
!   Positions 0..n_primary-1 = primary experts
!   Positions n_primary..n_total-1 = replicas from foreign workers
!
! Usage: prepare_cache <shard-1.gguf> [--n-total N] [--node-id N] --n-workers N
program prepare_cache
  use iso_c_binding
  use iso_fortran_env, only: error_unit, int8, int32, int64, real32
  use fmmap, only: mmap_t, mmap_open_rw, mmap_open_populate, mmap_close
  use model, only: model_t, model_load, model_unload, model_tensor_location
  use moe, only: moe_config_t, moe_config_hash, moe_config_init, &
                 moe_local_global_expert_id
  use quant, only: q4_0_row_bytes
  implicit none

  integer, parameter :: CACHE_HEADER_SIZE = 64
  integer, parameter :: CACHE_MAGIC = int(Z'454D494B')
  integer, parameter :: FADV_DONTNEED = 4

  interface
    integer(c_long) function c_pread(fd, buf, count, offset) bind(C, name='pread')
      import :: c_int, c_long, c_size_t, c_ptr
      integer(c_int), value :: fd
      type(c_ptr), value :: buf
      integer(c_size_t), value :: count
      integer(c_long), value :: offset
    end function
    integer(c_int) function c_fadvise(fd, offset, len, advice) &
         bind(C, name='posix_fadvise')
      import :: c_int, c_long
      integer(c_int), value :: fd
      integer(c_long), value :: offset, len
      integer(c_int), value :: advice
    end function
  end interface

  character(len=512) :: gguf_path, shm_path, arg
  type(model_t) :: mdl
  type(moe_config_t) :: moe_cfg
  integer :: node_id = -1, n_workers = -1
  integer :: socket, w_id, moe_il, tensor_layer, i
  integer :: n_embd, n_ff, n_expert, n_moe_layers, n_dense_lead
  integer :: cfg_n_total = -1
  integer(int64) :: gate_exp_bytes, up_exp_bytes, down_exp_bytes
  integer(int64) :: layer_bytes, total_payload, total_bytes
  integer(int64) :: t0, t1, trate, my_hash, file_hash
  type(mmap_t) :: shm
  integer(int8), pointer :: shm_ptr(:)
  integer(int32), pointer :: hdr_i32(:)
  integer(int64), pointer :: hdr_i64(:)
  integer(c_intptr_t) :: base_addr
  type(c_ptr) :: pp
  real(real32) :: copy_gb
  character(len=64) :: hostname
  logical :: cfg_ok
  character(len=160) :: cfg_reason
  integer :: io, env_len, env_status
  character(len=32) :: env_value

  ! Parse args
  if (command_argument_count() < 1) then
    write(*,'(a)') 'Usage: prepare_cache <shard-1.gguf> [--n-total N] ' // &
         '[--node-id N] --n-workers N'
    stop 1
  end if
  call get_command_argument(1, gguf_path)
  i = 2
  do while (i <= command_argument_count())
    call get_command_argument(i, arg)
    if (arg == '--n-total') then
      call get_command_argument(i+1, arg); read(arg,*) cfg_n_total; i = i + 2
    else if (arg == '--node-id') then
      call get_command_argument(i+1, arg); read(arg,*) node_id; i = i + 2
    else if (arg == '--n-workers') then
      call get_command_argument(i+1, arg); read(arg,*) n_workers; i = i + 2
    else
      i = i + 1
    end if
  end do

  if (n_workers <= 0) then
    call get_environment_variable('KIMI_N_WORKERS', env_value, length=env_len, &
                                  status=env_status)
    if (env_status == 0 .and. env_len > 0) then
      read(env_value(1:env_len), *, iostat=io) n_workers
      if (io /= 0) then
        write(error_unit,'(a)') 'FATAL: invalid KIMI_N_WORKERS'
        stop 1
      end if
    end if
  end if
  if (n_workers <= 0) then
    write(error_unit,'(a)') 'FATAL: set --n-workers N or KIMI_N_WORKERS=N'
    stop 1
  end if

  ! Auto-detect node-id from hostname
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

  ! Load model index (mmap headers only, lazy — no expert data touched)
  mdl = model_load(trim(gguf_path))
  if (.not. mdl%loaded) then
    write(*,'(a)') 'FATAL: model_load failed'; stop
  end if

  n_embd = mdl%params%n_embd
  n_ff = mdl%params%n_ff_exp
  n_expert = mdl%params%n_expert
  n_dense_lead = mdl%params%dense_lead
  n_moe_layers = mdl%params%n_layer - n_dense_lead
  call require_positive(n_embd, 'n_embd')
  call require_positive(n_ff, 'n_ff_exp')
  call require_positive(n_expert, 'n_expert')
  call require_positive(mdl%params%n_layer, 'n_layer')
  if (n_dense_lead < 0 .or. n_dense_lead >= mdl%params%n_layer) then
    write(error_unit,'(a,i0,a,i0)') 'FATAL: invalid dense_lead=', n_dense_lead, &
         ' for n_layer=', mdl%params%n_layer
    stop
  end if
  call require_positive(n_moe_layers, 'n_moe_layers')

  call moe_config_init(moe_cfg, n_expert, n_workers, cfg_n_total, cfg_ok, cfg_reason)
  if (.not. cfg_ok) then
    write(error_unit,'(a,a)') 'FATAL: invalid MoE cache placement: ', trim(cfg_reason)
    stop
  end if

  write(*,'(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,i0)') 'prepare_cache: node=', node_id, &
       ' n_embd=', n_embd, ' n_ff=', n_ff, ' n_expert=', n_expert, &
       ' n_moe_layers=', n_moe_layers, ' n_primary=', moe_cfg%n_primary, &
       ' n_total=', moe_cfg%n_total

  ! Expert sizes (per expert per layer)
  gate_exp_bytes = int(q4_0_row_bytes(n_embd), int64) * int(n_ff, int64)
  up_exp_bytes = gate_exp_bytes
  down_exp_bytes = int(q4_0_row_bytes(n_ff), int64) * int(n_embd, int64)

  ! Cache layout: [gate n_total×MoE layers] [up n_total×MoE layers] [down ...]
  layer_bytes = int(moe_cfg%n_total, int64) * gate_exp_bytes
  total_payload = layer_bytes * n_moe_layers * 2 + &
       int(moe_cfg%n_total, int64) * down_exp_bytes * n_moe_layers
  total_bytes = int(CACHE_HEADER_SIZE, int64) + total_payload
  copy_gb = real(total_payload) / 1.0e9

  ! Process both sockets on this node
  do socket = 0, 1
    w_id = node_id * 2 + socket + 1  ! 1-based
    my_hash = moe_config_hash(moe_cfg, n_workers, w_id)

    write(shm_path, '(a,i0,a,i0,a)') '/dev/shm/numa', socket, &
         '/kimi-w', w_id - 1, '-experts.bin'

    ! Check if cache already valid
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

    ! Create cache file
    write(*,'(a,a,a,f5.1,a)') '  WRITE: ', trim(shm_path), ' (', copy_gb, ' GB)'
    shm = mmap_open_rw(trim(shm_path), int(total_bytes, c_size_t))
    if (shm%len == 0) then
      write(*,'(a)') '  FATAL: cannot create shm file'; stop
    end if

    ! Write header
    call c_f_pointer(shm%ptr, hdr_i32, [16])
    call c_f_pointer(shm%ptr, hdr_i64, [8])
    ! Keep the cache invalid until every expert slice has been copied.
    hdr_i32(1) = 0
    hdr_i32(2) = 3  ! version 3 (pread, worker-centric)
    hdr_i64(2) = my_hash

    ! Payload pointer
    base_addr = transfer(shm%ptr, base_addr) + CACHE_HEADER_SIZE
    pp = transfer(base_addr, pp)
    call c_f_pointer(pp, shm_ptr, [total_payload])

    ! Copy via pread (no mmap page cache buildup)
    call system_clock(count_rate=trate)
    call system_clock(t0)

    do moe_il = 1, n_moe_layers
      tensor_layer = n_dense_lead + moe_il - 1
      call copy_layer_pread(moe_il, tensor_layer, 'gate', gate_exp_bytes, 0_int64)
      call copy_layer_pread(moe_il, tensor_layer, 'up', up_exp_bytes, &
           layer_bytes * n_moe_layers)
      call copy_layer_pread(moe_il, tensor_layer, 'down', down_exp_bytes, &
           layer_bytes * n_moe_layers * 2)
      if (mod(moe_il, 10) == 0) write(*,'(a,i0,a,i0)') '    layer ', moe_il, '/', &
           n_moe_layers
    end do

    call system_clock(t1)
    hdr_i32(1) = CACHE_MAGIC
    write(*,'(a,f6.1,a,f5.2,a)') '    done in ', &
         real(t1-t0)/real(trate), 's (', &
         copy_gb / max(real(t1-t0)/real(trate), 0.001), ' GB/s)'

    call mmap_close(shm)
  end do

  call model_unload(mdl)
  write(*,'(a)') 'prepare_cache: done'

contains

  subroutine copy_layer_pread(moe_layer, tensor_layer, proj_name, exp_bytes, section_offset)
    integer, intent(in) :: moe_layer, tensor_layer
    character(*), intent(in) :: proj_name
    integer(int64), intent(in) :: exp_bytes, section_offset
    integer :: local_id, global_eid
    integer(int64) :: dst_offset, file_off
    integer :: shard_fd
    character(len=80) :: tensor_name
    integer(c_intptr_t) :: da
    type(c_ptr) :: dp
    integer(c_long) :: nread
    integer(c_int) :: rc

    write(tensor_name, '(a,i0,a,a,a)') 'blk.', tensor_layer, '.ffn_', &
         trim(proj_name), '_exps.weight'
    call model_tensor_location(mdl, trim(tensor_name), shard_fd, file_off)
    if (shard_fd < 0) then
      write(*,'(a,a)') '  FATAL: tensor not found: ', trim(tensor_name)
      stop
    end if

    do local_id = 0, moe_cfg%n_total - 1
      global_eid = moe_local_global_expert_id(moe_cfg, n_workers, w_id - 1, local_id)
      if (global_eid < 0) then
        write(*,'(a,i0,a,i0,a,i0,a,i0)') '  FATAL: invalid expert placement: worker=', &
             w_id - 1, ' local_id=', local_id, ' n_workers=', n_workers, &
             ' n_total=', moe_cfg%n_total
        stop
      end if

      ! Destination in tmpfs
      dst_offset = section_offset + &
           int(moe_layer - 1, int64) * int(moe_cfg%n_total, int64) * exp_bytes + &
           int(local_id, int64) * exp_bytes
      da = transfer(c_loc(shm_ptr(1)), da) + int(dst_offset, c_intptr_t)
      dp = transfer(da, dp)

      ! pread directly into tmpfs buffer
      nread = c_pread(int(shard_fd, c_int), dp, &
           int(exp_bytes, c_size_t), &
           int(file_off + int(global_eid, int64) * exp_bytes, c_long))
      call require_full_pread(nread, exp_bytes, trim(tensor_name), tensor_layer, &
           proj_name, local_id, global_eid, &
           file_off + int(global_eid, int64) * exp_bytes)
    end do

    ! Evict NFS pages for this tensor (all routed experts)
    rc = c_fadvise(int(shard_fd, c_int), &
         int(file_off, c_long), &
         int(int(n_expert, int64) * exp_bytes, c_long), &
         int(FADV_DONTNEED, c_int))
    if (rc /= 0) write(error_unit,'(a,a,a,i0)') '  WARN: posix_fadvise failed for ', &
         trim(tensor_name), ' rc=', rc
  end subroutine

  subroutine require_positive(value, name)
    integer, intent(in) :: value
    character(*), intent(in) :: name

    if (value > 0) return
    write(error_unit,'(a,a,a,i0)') 'FATAL: invalid model parameter ', trim(name), '=', value
    stop
  end subroutine

  subroutine require_full_pread(nread, expected, tensor_name, layer, proj_name, &
       local_id, global_eid, file_offset)
    integer(c_long), intent(in) :: nread
    integer(int64), intent(in) :: expected, file_offset
    character(*), intent(in) :: tensor_name, proj_name
    integer, intent(in) :: layer, local_id, global_eid

    if (nread == int(expected, c_long)) return

    write(error_unit,'(a)') 'prepare_cache: FATAL: incomplete expert cache read'
    write(error_unit,'(a,a)') '  tensor: ', trim(tensor_name)
    write(error_unit,'(a,i0,a,a)') '  layer: ', layer, ' projection: ', trim(proj_name)
    write(error_unit,'(a,i0,a,i0)') '  local_id: ', local_id, ' global_expert: ', global_eid
    write(error_unit,'(a,i0,a,i0)') '  file_offset: ', file_offset, ' expected_bytes: ', expected
    write(error_unit,'(a,i0)') '  bytes_read: ', nread
    write(error_unit,'(a)') '  cache magic was not written; rerun prepare_cache after fixing the source read'
    error stop 'prepare_cache pread failed'
  end subroutine

end program prepare_cache
