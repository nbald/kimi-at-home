! prepare_engine.f90 — Pre-populate /dev/shm/kimi-engine.bin on gpu-5.
! Caches shared expert + dense FFN + router + FFN norm weights.
! Run once on gpu-5 (not under oshrun). Reads GGUF from NFS.
!
! Usage: prepare_engine <shard-1.gguf>
program prepare_engine
  use iso_c_binding
  use iso_fortran_env, only: error_unit, int8, int64
  use engine_cache, only: engine_cache_layout_t, ENGINE_CACHE_HEADER_SIZE, &
       ENGINE_CACHE_HEADER_WORDS, engine_cache_fill_header, &
       engine_cache_layout_from_params, engine_cache_validate_header
  use cache_bytes, only: cache_copy_bytes, cache_copy_real32_bytes
  use fmmap, only: mmap_t, mmap_open_rw, mmap_open_populate, mmap_close
  use model, only: model_t, model_load, model_unload, &
       model_require_f32_vector, model_require_f32_matrix, model_require_q8_matrix
  implicit none

  character(len=512) :: gguf_path, tname
  type(model_t) :: mdl
  type(mmap_t) :: shm
  character(len=*), parameter :: SHM_PATH = '/dev/shm/kimi-engine.bin'

  type(engine_cache_layout_t) :: layout
  integer(int64) :: offset
  integer :: il
  integer(int64) :: t0, t1, trate
  type(c_ptr) :: tp
  integer(int8), pointer :: shm_ptr(:)
  integer(int64), pointer :: hdr_i64(:)
  integer(c_intptr_t) :: base_addr
  type(c_ptr) :: pp
  logical :: ok
  character(len=256) :: reason

  if (command_argument_count() < 1) then
    write(*,'(a)') 'Usage: prepare_engine <shard-1.gguf>'; stop
  end if
  call get_command_argument(1, gguf_path)

  mdl = model_load(trim(gguf_path))
  if (.not. mdl%loaded) then
    write(*,'(a)') 'FATAL: model_load failed'; stop
  end if

  call engine_cache_layout_from_params(mdl%params, layout, ok, reason)
  if (.not. ok) then
    write(error_unit,'(a,a)') 'prepare_engine: invalid engine cache layout: ', trim(reason)
    error stop 1
  end if

  ! Layout: [header] [shexp_gate MoE-L] [shexp_up MoE-L] [shexp_down MoE-L]
  !         [dense_g] [dense_u] [dense_d] [ffn_norm 61L] [gate_inp 60L] [exp_probs 60L]
  write(*,'(a,f5.2,a)') 'prepare_engine: total ', real(layout%total_bytes)/1e9, ' GB'

  ! Check existing cache
  shm = mmap_open_populate(SHM_PATH)
  if (int(shm%len, int64) == layout%total_bytes .and. &
      int(shm%len, int64) >= int(ENGINE_CACHE_HEADER_SIZE, int64)) then
    call c_f_pointer(shm%ptr, hdr_i64, [ENGINE_CACHE_HEADER_WORDS])
    if (engine_cache_validate_header(hdr_i64, int(shm%len, int64), layout, reason)) then
      write(*,'(a)') '  SKIP (valid cache exists)'
      call mmap_close(shm); call model_unload(mdl); stop
    else
      write(*,'(a,a)') '  stale engine cache: ', trim(reason)
    end if
  end if
  if (shm%len > 0) call mmap_close(shm)

  ! Create
  shm = mmap_open_rw(SHM_PATH, int(layout%total_bytes, c_size_t))
  if (shm%len == 0) then
    write(*,'(a)') 'FATAL: cannot create '//SHM_PATH; stop
  end if

  ! Header: keep invalid until every section has been copied.
  call c_f_pointer(shm%ptr, hdr_i64, [ENGINE_CACHE_HEADER_WORDS])
  call engine_cache_fill_header(layout, hdr_i64, .false.)

  ! Payload base
  base_addr = transfer(shm%ptr, base_addr) + ENGINE_CACHE_HEADER_SIZE
  pp = transfer(base_addr, pp)
  call c_f_pointer(pp, shm_ptr, [layout%payload_bytes])

  call system_clock(count_rate=trate)
  call system_clock(t0)
  offset = 0

  ! Shared expert (60 layers × gate + up + down)
  write(*,'(a)') '  copying shared expert...'
  do il = layout%dense_lead, layout%n_layers - 1
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_gate_shexp.weight'
    call model_require_q8_matrix(mdl, trim(tname), layout%n_embd, layout%n_ff_dense, tp)
    call cache_copy_bytes(shm_ptr, offset, tp, layout%shexp_gu_bytes, trim(tname))
  end do
  do il = layout%dense_lead, layout%n_layers - 1
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_up_shexp.weight'
    call model_require_q8_matrix(mdl, trim(tname), layout%n_embd, layout%n_ff_dense, tp)
    call cache_copy_bytes(shm_ptr, offset, tp, layout%shexp_gu_bytes, trim(tname))
  end do
  do il = layout%dense_lead, layout%n_layers - 1
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_down_shexp.weight'
    call model_require_q8_matrix(mdl, trim(tname), layout%n_ff_dense, layout%n_embd, tp)
    call cache_copy_bytes(shm_ptr, offset, tp, layout%shexp_d_bytes, trim(tname))
  end do

  ! Dense FFN layer 0
  write(*,'(a)') '  copying dense FFN...'
  call model_require_q8_matrix(mdl, 'blk.0.ffn_gate.weight', layout%n_embd, layout%n_ff_dense, tp)
  call cache_copy_bytes(shm_ptr, offset, tp, layout%dense_gu_bytes, 'blk.0.ffn_gate.weight')
  call model_require_q8_matrix(mdl, 'blk.0.ffn_up.weight', layout%n_embd, layout%n_ff_dense, tp)
  call cache_copy_bytes(shm_ptr, offset, tp, layout%dense_gu_bytes, 'blk.0.ffn_up.weight')
  call model_require_q8_matrix(mdl, 'blk.0.ffn_down.weight', layout%n_ff_dense, layout%n_embd, tp)
  call cache_copy_bytes(shm_ptr, offset, tp, layout%dense_d_bytes, 'blk.0.ffn_down.weight')

  ! FFN norms (61 layers)
  write(*,'(a)') '  copying norms + router...'
  do il = 1, layout%n_layers
    write(tname, '(a,i0,a)') 'blk.', il-1, '.ffn_norm.weight'
    call model_require_f32_vector(mdl, trim(tname), layout%n_embd, tp)
    call cache_copy_real32_bytes(shm_ptr, offset, tp, int(layout%n_embd, int64), trim(tname))
  end do

  ! Router gate_inp (60 layers)
  do il = layout%dense_lead, layout%n_layers - 1
    write(tname, '(a,i0,a)') 'blk.', il, '.ffn_gate_inp.weight'
    call model_require_f32_matrix(mdl, trim(tname), layout%n_embd, layout%n_expert, tp)
    call cache_copy_real32_bytes(shm_ptr, offset, tp, &
         int(layout%n_embd, int64) * int(layout%n_expert, int64), trim(tname))
  end do

  ! exp_probs_b (60 layers)
  do il = layout%dense_lead, layout%n_layers - 1
    write(tname, '(a,i0,a)') 'blk.', il, '.exp_probs_b.bias'
    call model_require_f32_vector(mdl, trim(tname), layout%n_expert, tp)
    call cache_copy_real32_bytes(shm_ptr, offset, tp, int(layout%n_expert, int64), trim(tname))
  end do

  if (offset /= layout%payload_bytes) then
    write(error_unit,'(a,i0,a,i0)') 'prepare_engine: payload size mismatch: copied ', &
         offset, ' expected ', layout%payload_bytes
    error stop 1
  end if

  call system_clock(t1)
  write(*,'(a,f6.1,a)') '  done in ', real(t1-t0)/real(trate), 's'

  ! Mark valid
  call c_f_pointer(shm%ptr, hdr_i64, [ENGINE_CACHE_HEADER_WORDS])
  call engine_cache_fill_header(layout, hdr_i64, .true.)

  call mmap_close(shm)
  call model_unload(mdl)
  write(*,'(a)') 'prepare_engine: cache ready at '//SHM_PATH

end program prepare_engine
