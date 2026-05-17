! prepare_engine.f90 — Pre-populate /dev/shm/kimi-engine.bin on gpu-5.
! Caches shared expert + dense FFN + router + FFN norm weights.
! Run once on gpu-5 (not under oshrun). Reads GGUF from NFS.
!
! Usage: prepare_engine <shard-1.gguf>
program prepare_engine
  use iso_c_binding
  use iso_fortran_env, only: int8, int32, int64, real32
  use fmmap, only: mmap_t, mmap_open_rw, mmap_open_populate, mmap_close
  use model, only: model_t, model_load, model_unload, model_tensor_ptr
  use quant, only: Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES
  implicit none

  integer, parameter :: N_EMBD = 7168, N_FF = 2048, N_FF_DENSE = 18432
  integer, parameter :: N_EXPERT = 384, N_LAYERS = 61, N_MOE_LAYERS = 60
  integer, parameter :: CACHE_MAGIC = int(Z'454D494B')
  integer, parameter :: HEADER_SIZE = 64

  character(len=512) :: gguf_path, tname
  type(model_t) :: mdl
  type(mmap_t) :: shm
  character(len=*), parameter :: SHM_PATH = '/dev/shm/kimi-engine.bin'

  integer(int64) :: shexp_gu_bytes, shexp_d_bytes
  integer(int64) :: dense_gu_bytes, dense_d_bytes
  integer(int64) :: norm_bytes, gate_bytes, probs_bytes
  integer(int64) :: total_bytes, offset
  integer :: il, nb_gu, nb_d
  integer(int64) :: t0, t1, trate
  type(c_ptr) :: tp
  integer(int8), pointer :: shm_ptr(:), src_i8(:)
  real(real32), pointer :: src_f32(:)
  integer(int32), pointer :: hdr_i32(:)
  integer(c_intptr_t) :: base_addr
  type(c_ptr) :: pp

  if (command_argument_count() < 1) then
    write(*,'(a)') 'Usage: prepare_engine <shard-1.gguf>'; stop
  end if
  call get_command_argument(1, gguf_path)

  mdl = model_load(trim(gguf_path))
  if (.not. mdl%loaded) then
    write(*,'(a)') 'FATAL: model_load failed'; stop
  end if

  ! Compute sizes
  nb_gu = N_EMBD / Q8_0_BLOCK_SIZE
  nb_d = N_FF / Q8_0_BLOCK_SIZE
  shexp_gu_bytes = int(nb_gu, int64) * int(Q8_0_BLOCK_BYTES, int64) * int(N_FF, int64)
  shexp_d_bytes = int(nb_d, int64) * int(Q8_0_BLOCK_BYTES, int64) * int(N_EMBD, int64)
  dense_gu_bytes = int(nb_gu, int64) * int(Q8_0_BLOCK_BYTES, int64) * int(N_FF_DENSE, int64)
  dense_d_bytes = int(N_FF_DENSE / Q8_0_BLOCK_SIZE, int64) * &
       int(Q8_0_BLOCK_BYTES, int64) * int(N_EMBD, int64)
  norm_bytes = int(N_EMBD, int64) * 4 * int(N_LAYERS, int64)
  gate_bytes = int(N_EMBD, int64) * int(N_EXPERT, int64) * 4 * int(N_MOE_LAYERS, int64)
  probs_bytes = int(N_EXPERT, int64) * 4 * int(N_MOE_LAYERS, int64)

  ! Layout: [header 64B] [shexp_gate 60L] [shexp_up 60L] [shexp_down 60L]
  !         [dense_g] [dense_u] [dense_d] [ffn_norm 61L] [gate_inp 60L] [exp_probs 60L]
  total_bytes = HEADER_SIZE + &
       shexp_gu_bytes * N_MOE_LAYERS + shexp_gu_bytes * N_MOE_LAYERS + &
       shexp_d_bytes * N_MOE_LAYERS + &
       dense_gu_bytes + dense_gu_bytes + dense_d_bytes + &
       norm_bytes + gate_bytes + probs_bytes

  write(*,'(a,f5.2,a)') 'prepare_engine: total ', real(total_bytes)/1e9, ' GB'

  ! Check existing cache
  shm = mmap_open_populate(SHM_PATH)
  if (int(shm%len, int64) == total_bytes) then
    call c_f_pointer(shm%ptr, hdr_i32, [4])
    if (hdr_i32(1) == CACHE_MAGIC) then
      write(*,'(a)') '  SKIP (valid cache exists)'
      call mmap_close(shm); call model_unload(mdl); stop
    end if
  end if
  if (shm%len > 0) call mmap_close(shm)

  ! Create
  shm = mmap_open_rw(SHM_PATH, int(total_bytes, c_size_t))
  if (shm%len == 0) then
    write(*,'(a)') 'FATAL: cannot create '//SHM_PATH; stop
  end if

  ! Header
  call c_f_pointer(shm%ptr, hdr_i32, [4])
  hdr_i32(1) = 0  ! mark invalid until done
  hdr_i32(2) = 1  ! version

  ! Payload base
  base_addr = transfer(shm%ptr, base_addr) + HEADER_SIZE
  pp = transfer(base_addr, pp)
  call c_f_pointer(pp, shm_ptr, [total_bytes - HEADER_SIZE])

  call system_clock(count_rate=trate)
  call system_clock(t0)
  offset = 0

  ! Shared expert (60 layers × gate + up + down)
  write(*,'(a)') '  copying shared expert...'
  do il = 1, N_MOE_LAYERS
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_gate_shexp.weight'
    tp = model_tensor_ptr(mdl, trim(tname))
    call c_f_pointer(tp, src_i8, [shexp_gu_bytes])
    shm_ptr(offset+1 : offset+shexp_gu_bytes) = src_i8(1:shexp_gu_bytes)
    offset = offset + shexp_gu_bytes
  end do
  do il = 1, N_MOE_LAYERS
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_up_shexp.weight'
    tp = model_tensor_ptr(mdl, trim(tname))
    call c_f_pointer(tp, src_i8, [shexp_gu_bytes])
    shm_ptr(offset+1 : offset+shexp_gu_bytes) = src_i8(1:shexp_gu_bytes)
    offset = offset + shexp_gu_bytes
  end do
  do il = 1, N_MOE_LAYERS
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_down_shexp.weight'
    tp = model_tensor_ptr(mdl, trim(tname))
    call c_f_pointer(tp, src_i8, [shexp_d_bytes])
    shm_ptr(offset+1 : offset+shexp_d_bytes) = src_i8(1:shexp_d_bytes)
    offset = offset + shexp_d_bytes
  end do

  ! Dense FFN layer 0
  write(*,'(a)') '  copying dense FFN...'
  tp = model_tensor_ptr(mdl, 'blk.0.ffn_gate.weight')
  call c_f_pointer(tp, src_i8, [dense_gu_bytes])
  shm_ptr(offset+1 : offset+dense_gu_bytes) = src_i8(1:dense_gu_bytes)
  offset = offset + dense_gu_bytes
  tp = model_tensor_ptr(mdl, 'blk.0.ffn_up.weight')
  call c_f_pointer(tp, src_i8, [dense_gu_bytes])
  shm_ptr(offset+1 : offset+dense_gu_bytes) = src_i8(1:dense_gu_bytes)
  offset = offset + dense_gu_bytes
  tp = model_tensor_ptr(mdl, 'blk.0.ffn_down.weight')
  call c_f_pointer(tp, src_i8, [dense_d_bytes])
  shm_ptr(offset+1 : offset+dense_d_bytes) = src_i8(1:dense_d_bytes)
  offset = offset + dense_d_bytes

  ! FFN norms (61 layers)
  write(*,'(a)') '  copying norms + router...'
  do il = 1, N_LAYERS
    write(tname, '(a,i0,a)') 'blk.', il-1, '.ffn_norm.weight'
    tp = model_tensor_ptr(mdl, trim(tname))
    call c_f_pointer(tp, src_f32, [N_EMBD])
    shm_ptr(offset+1 : offset+N_EMBD*4) = transfer(src_f32(1:N_EMBD), shm_ptr(1:N_EMBD*4))
    offset = offset + N_EMBD * 4
  end do

  ! Router gate_inp (60 layers)
  do il = 1, N_MOE_LAYERS
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_gate_inp.weight'
    tp = model_tensor_ptr(mdl, trim(tname))
    call c_f_pointer(tp, src_f32, [N_EMBD * N_EXPERT])
    shm_ptr(offset+1 : offset+N_EMBD*N_EXPERT*4) = &
         transfer(src_f32(1:N_EMBD*N_EXPERT), shm_ptr(1:N_EMBD*N_EXPERT*4))
    offset = offset + int(N_EMBD, int64) * int(N_EXPERT, int64) * 4
  end do

  ! exp_probs_b (60 layers)
  do il = 1, N_MOE_LAYERS
    write(tname, '(a,i0,a)') 'blk.', il, '.exp_probs_b.bias'
    tp = model_tensor_ptr(mdl, trim(tname))
    call c_f_pointer(tp, src_f32, [N_EXPERT])
    shm_ptr(offset+1 : offset+N_EXPERT*4) = transfer(src_f32(1:N_EXPERT), shm_ptr(1:N_EXPERT*4))
    offset = offset + N_EXPERT * 4
  end do

  call system_clock(t1)
  write(*,'(a,f6.1,a)') '  done in ', real(t1-t0)/real(trate), 's'

  ! Mark valid
  call c_f_pointer(shm%ptr, hdr_i32, [4])
  hdr_i32(1) = CACHE_MAGIC

  call mmap_close(shm)
  call model_unload(mdl)
  write(*,'(a)') 'prepare_engine: cache ready at '//SHM_PATH

end program prepare_engine
