! prepare_cache.f90 — Pre-populate /dev/shm expert weight cache for workers.
! Run once per node (not under oshrun). Reads GGUF from NFS, writes to
! /dev/shm/numa{0,1}/kimi-w{N}-experts.bin with header + hash validation.
!
! Usage: prepare_cache <shard-1.gguf> [--experts-local 63] [--ovl-start 33]
!                      [--node-id N] [--n-workers 8]
program prepare_cache
  use iso_c_binding
  use iso_fortran_env, only: int8, int32, int64, real32
  use fmmap, only: mmap_t, mmap_open_rw, mmap_open_populate, mmap_close
  use model, only: model_t, model_load, model_unload, model_tensor_ptr
  use moe, only: moe_config_t, moe_config_hash
  use quant, only: q4_0_row_bytes
  implicit none

  integer, parameter :: N_EMBD = 7168, N_FF = 2048
  integer, parameter :: N_EXPERT = 384, N_LAYERS = 61, N_MOE_LAYERS = 60
  integer, parameter :: CACHE_HEADER_SIZE = 64
  integer, parameter :: CACHE_MAGIC = int(Z'454D494B')

  character(len=512) :: gguf_path, shm_path, tname, arg
  type(model_t) :: mdl
  type(moe_config_t) :: moe_cfg
  integer :: cfg_experts_local = 63, cfg_ovl_start = 33
  integer :: cfg_cross_per_node = 6
  integer :: node_id = -1, n_workers = 8, n_nodes = 4
  integer(int64) :: my_hash, file_hash
  integer :: socket, w_id, my_first_expert, my_n_local
  integer :: il, i, k
  integer(int64) :: gate_exp_bytes, up_exp_bytes, down_exp_bytes
  integer(int64) :: layer_gate_bytes, layer_up_bytes, layer_down_bytes
  integer(int64) :: total_gate, total_up, total_down, total_bytes
  integer(int64) :: t0, t1, trate
  type(c_ptr) :: mmap_ptr
  type(mmap_t) :: shm
  integer(int8), pointer :: shm_ptr(:)
  integer(int32), pointer :: hdr_i32(:)
  integer(int64), pointer :: hdr_i64(:)
  integer(c_intptr_t) :: base_addr, payload_addr
  type(c_ptr) :: pp
  real(real32) :: copy_gb
  character(len=64) :: hostname

  ! Parse args
  if (command_argument_count() < 1) then
    write(*,'(a)') 'Usage: prepare_cache <shard-1.gguf> [--experts-local N] ' // &
         '[--ovl-start N] [--node-id N] [--n-workers N]'
    stop
  end if
  call get_command_argument(1, gguf_path)
  i = 2
  do while (i <= command_argument_count())
    call get_command_argument(i, arg)
    if (arg == '--experts-local') then
      call get_command_argument(i+1, arg); read(arg,*) cfg_experts_local; i = i + 2
    else if (arg == '--ovl-start') then
      call get_command_argument(i+1, arg); read(arg,*) cfg_ovl_start; i = i + 2
    else if (arg == '--cross-per-node') then
      call get_command_argument(i+1, arg); read(arg,*) cfg_cross_per_node; i = i + 2
    else if (arg == '--node-id') then
      call get_command_argument(i+1, arg); read(arg,*) node_id; i = i + 2
    else if (arg == '--n-workers') then
      call get_command_argument(i+1, arg); read(arg,*) n_workers; i = i + 2
    else
      i = i + 1
    end if
  end do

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
  n_nodes = n_workers / 2
  moe_cfg%experts_local = cfg_experts_local
  moe_cfg%ovl_start = cfg_ovl_start
  moe_cfg%cross_per_node = cfg_cross_per_node
  moe_cfg%experts_per_node = N_EXPERT / n_nodes
  moe_cfg%n_nodes = n_nodes

  write(*,'(a,i0,a,i0,a,i0,a,i0)') 'prepare_cache: node=', node_id, &
       ' experts_local=', cfg_experts_local, ' ovl_start=', cfg_ovl_start, &
       ' cross/node=', cfg_cross_per_node

  ! Load model (mmap, lazy)
  mdl = model_load(trim(gguf_path))
  if (.not. mdl%loaded) then
    write(*,'(a)') 'FATAL: model_load failed'; stop
  end if

  ! Expert sizes
  gate_exp_bytes = int(q4_0_row_bytes(N_EMBD), int64) * int(N_FF, int64)
  up_exp_bytes = gate_exp_bytes
  down_exp_bytes = int(q4_0_row_bytes(N_FF), int64) * int(N_EMBD, int64)

  ! Process both sockets on this node
  do socket = 0, 1
    w_id = node_id * 2 + socket + 1  ! 1-based worker id
    if (socket == 0) then
      my_first_expert = node_id * (N_EXPERT / n_nodes)
    else
      my_first_expert = node_id * (N_EXPERT / n_nodes) + cfg_ovl_start
    end if
    my_n_local = cfg_experts_local

    layer_gate_bytes = int(my_n_local, int64) * gate_exp_bytes
    layer_up_bytes = int(my_n_local, int64) * up_exp_bytes
    layer_down_bytes = int(my_n_local, int64) * down_exp_bytes
    total_gate = layer_gate_bytes * int(N_MOE_LAYERS, int64)
    total_up = layer_up_bytes * int(N_MOE_LAYERS, int64)
    total_down = layer_down_bytes * int(N_MOE_LAYERS, int64)
    total_bytes = int(CACHE_HEADER_SIZE, int64) + total_gate + total_up + total_down
    copy_gb = real(total_gate + total_up + total_down) / 1.0e9

    write(shm_path, '(a,i0,a,i0,a)') '/dev/shm/numa', socket, &
         '/kimi-w', w_id - 1, '-experts.bin'

    ! Check if cache already valid (magic + config hash)
    my_hash = moe_config_hash(moe_cfg, n_workers, w_id, my_first_expert)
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
    hdr_i32(2) = 1  ! version
    hdr_i64(2) = my_hash  ! bytes 8-15: config hash

    ! Payload pointer
    base_addr = transfer(shm%ptr, base_addr) + CACHE_HEADER_SIZE
    pp = transfer(base_addr, pp)
    call c_f_pointer(pp, shm_ptr, [total_gate + total_up + total_down])

    ! Copy experts layer by layer
    call system_clock(count_rate=trate)
    call system_clock(t0)
    do il = 1, N_MOE_LAYERS
      write(tname, '(a,i0,a)') 'blk.', il, '.ffn_gate_exps.weight'
      mmap_ptr = model_tensor_ptr(mdl, trim(tname))
      call copy_slice(mmap_ptr, my_first_expert, gate_exp_bytes, &
           shm_ptr, int(il-1, int64) * layer_gate_bytes, layer_gate_bytes)

      write(tname, '(a,i0,a)') 'blk.', il, '.ffn_up_exps.weight'
      mmap_ptr = model_tensor_ptr(mdl, trim(tname))
      call copy_slice(mmap_ptr, my_first_expert, up_exp_bytes, &
           shm_ptr, total_gate + int(il-1, int64) * layer_up_bytes, layer_up_bytes)

      write(tname, '(a,i0,a)') 'blk.', il, '.ffn_down_exps.weight'
      mmap_ptr = model_tensor_ptr(mdl, trim(tname))
      call copy_slice(mmap_ptr, my_first_expert, down_exp_bytes, &
           shm_ptr, total_gate + total_up + int(il-1, int64) * layer_down_bytes, &
           layer_down_bytes)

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

  subroutine copy_slice(base_ptr, first_exp, exp_bytes, dest, dest_offset, nbytes)
    type(c_ptr), intent(in) :: base_ptr
    integer, intent(in) :: first_exp
    integer(int64), intent(in) :: exp_bytes, dest_offset, nbytes
    integer(int8), target, intent(inout) :: dest(*)
    integer(int8), pointer :: src(:), dst(:)
    integer(c_intptr_t) :: sa, da
    type(c_ptr) :: sp, dp
    sa = transfer(base_ptr, sa) + int(first_exp, c_intptr_t) * int(exp_bytes, c_intptr_t)
    sp = transfer(sa, sp)
    call c_f_pointer(sp, src, [nbytes])
    da = transfer(c_loc(dest(1)), da) + int(dest_offset, c_intptr_t)
    dp = transfer(da, dp)
    call c_f_pointer(dp, dst, [nbytes])
    dst(1:nbytes) = src(1:nbytes)
  end subroutine

end program prepare_cache
