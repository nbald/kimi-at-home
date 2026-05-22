module worker
  use iso_fortran_env, only: error_unit, int8, int64, real32
  use iso_c_binding, only: c_ptr, c_float, c_int, c_loc, c_intptr_t, c_f_pointer
  use quant, only: q4_0_matvec_f32, q4_0_matvec_q8_0_int, q4_0_matvec_q8_0_asm, &
                   q4_0_matvec_q8_0_asm_preq, q4_0_matvec_q8_0_int_preq, &
                   q8_0_quantize_row, q4_0_row_bytes, Q4_0_BLOCK_SIZE, &
                   Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES
  implicit none
  private

  integer, public, parameter :: WORKER_BACKEND_F32 = 0
  integer, public, parameter :: WORKER_BACKEND_INT = 1
  integer, public, parameter :: WORKER_BACKEND_ASM = 2

  ! CACHE_HEADER_SIZE, CACHE_MAGIC, SHMEM_CMP_GE from dispatch module

  type, public :: worker_state_t
    type(c_ptr) :: gate_cp, up_cp, down_cp
    integer(int64) :: layer_gate_bytes, layer_up_bytes, layer_down_bytes
    integer(int64) :: gate_exp_bytes, up_exp_bytes, down_exp_bytes
    integer :: n_embd, n_ff, n_moe_layers, n_total
    integer :: n_expert
    integer :: n_primary
    integer :: w_id
    integer, allocatable :: global_to_local(:)
    logical :: ready = .false.
  end type

  public :: worker_q4_0_selected_matvec
  public :: worker_expert_byte_offset
  public :: worker_swiglu_expert
  public :: worker_swiglu_q8_0
  public :: worker_init, worker_loop
  public :: worker_cache_failure_reason, worker_cache_mmap_status_name

  interface
    real(c_float) function c_q4_0_dot_avx2(q4_row, q8_qs, q8_d, nb) &
        bind(C, name="q4_0_dot_q8_0_avx2")
      import :: c_ptr, c_float, c_int
      type(c_ptr), value :: q4_row, q8_qs, q8_d
      integer(c_int), value :: nb
    end function

    real(c_float) function c_q8_0_dot_avx2(q8_row, q8_qs, q8_d, nb) &
        bind(C, name="q8_0_dot_q8_0_avx2")
      import :: c_ptr, c_float, c_int
      type(c_ptr), value :: q8_row, q8_qs, q8_d
      integer(c_int), value :: nb
    end function

  end interface

  ! Pre-allocated scratch buffers (lazy init, persist across calls)
  integer, save :: buf_ne = 0, buf_nf = 0
  real(real32), allocatable, save, target :: buf_gate(:), buf_up(:), buf_hidden(:)
  integer(int8), allocatable, save, target :: buf_q8e(:), buf_q8f(:)
  real(real32), allocatable, save, target :: buf_sce(:), buf_scf(:)

contains

  subroutine ensure_bufs(n_embd, n_ff)
    integer, intent(in) :: n_embd, n_ff
    if (n_embd == buf_ne .and. n_ff == buf_nf) return
    if (allocated(buf_gate)) then
      deallocate(buf_gate, buf_up, buf_hidden, buf_q8e, buf_q8f, buf_sce, buf_scf)
    end if
    allocate(buf_gate(n_ff), buf_up(n_ff), buf_hidden(n_ff))
    allocate(buf_q8e(n_embd), buf_sce(n_embd / Q4_0_BLOCK_SIZE))
    allocate(buf_q8f(n_ff), buf_scf(n_ff / Q4_0_BLOCK_SIZE))
    buf_ne = n_embd; buf_nf = n_ff
  end subroutine

  ! --- Q4_0 selected-expert matvec (unchanged, serial) ---

  subroutine worker_q4_0_selected_matvec(expert_blocks, activation, n_cols, n_rows, &
                                         n_local_experts, selected_local_ids, outputs, &
                                         backend)
    integer(int8), intent(in), target :: expert_blocks(:)
    real(real32), intent(in) :: activation(:)
    integer, intent(in) :: n_cols, n_rows, n_local_experts
    integer, intent(in) :: selected_local_ids(:)
    real(real32), intent(out) :: outputs(:, :)
    integer, intent(in), optional :: backend
    integer :: row_bytes, expert_bytes, slot, expert_id, be
    integer(int64) :: expert_bytes_64, slice_offset
    integer(c_intptr_t) :: base_addr, slice_addr
    type(c_ptr) :: slice_cp
    integer(int8), pointer :: expert_slice(:)
    character(len=160) :: offset_reason

    be = WORKER_BACKEND_ASM
    if (present(backend)) be = backend

    if (n_cols <= 0) error stop 'worker_q4_0_selected_matvec: n_cols must be positive'
    if (n_rows <= 0) error stop 'worker_q4_0_selected_matvec: n_rows must be positive'
    if (n_local_experts <= 0) &
      error stop 'worker_q4_0_selected_matvec: n_local_experts must be positive'

    row_bytes = q4_0_row_bytes(n_cols)
    expert_bytes_64 = int(row_bytes, int64) * int(n_rows, int64)
    if (expert_bytes_64 > int(huge(0), int64)) &
      error stop 'worker_q4_0_selected_matvec: expert slice exceeds Fortran shape limit'
    expert_bytes = int(expert_bytes_64)
    if (size(selected_local_ids) > 0) then
      if (size(expert_blocks, kind=int64) <= 0_int64) &
        error stop 'worker_q4_0_selected_matvec: expert_blocks is empty'
      base_addr = transfer(c_loc(expert_blocks(1)), base_addr)
    end if

    do slot = 1, size(selected_local_ids)
      expert_id = selected_local_ids(slot)
      if (.not. worker_expert_byte_offset(expert_id, n_local_experts, &
           expert_bytes_64, slice_offset, offset_reason)) then
        write(error_unit,'(a,a)') 'worker_q4_0_selected_matvec: ', trim(offset_reason)
        error stop 'worker expert offset invalid'
      end if
      if (slice_offset > size(expert_blocks, kind=int64) - expert_bytes_64) then
        write(error_unit,'(a,i0,a,i0,a,i0)') &
             'worker_q4_0_selected_matvec: expert slice exceeds buffer: offset=', &
             slice_offset, ' bytes=', expert_bytes_64, ' buffer=', &
             size(expert_blocks, kind=int64)
        error stop 'worker expert slice exceeds buffer'
      end if
      slice_addr = base_addr + int(slice_offset, c_intptr_t)
      slice_cp = transfer(slice_addr, slice_cp)
      call c_f_pointer(slice_cp, expert_slice, [expert_bytes])

      select case (be)
      case (WORKER_BACKEND_ASM)
        call q4_0_matvec_q8_0_asm(expert_slice, activation, &
                                   n_cols, n_rows, outputs(1:n_rows, slot))
      case (WORKER_BACKEND_INT)
        call q4_0_matvec_q8_0_int(expert_slice, activation, &
                                   n_cols, n_rows, outputs(1:n_rows, slot))
      case default
        call q4_0_matvec_f32(expert_slice, activation, &
                              n_cols, n_rows, outputs(1:n_rows, slot))
      end select
    end do
  end subroutine

  logical function worker_expert_byte_offset(local_id, n_local_experts, &
       expert_bytes, offset, reason) result(ok)
    integer, intent(in) :: local_id, n_local_experts
    integer(int64), intent(in) :: expert_bytes
    integer(int64), intent(out) :: offset
    character(len=*), intent(out), optional :: reason
    integer(int64) :: max_i64, max_shape, max_ptr, local_id_64

    ok = .false.
    offset = 0_int64
    max_i64 = huge(0_int64)
    max_shape = int(huge(0), int64)
    max_ptr = int(huge(0_c_intptr_t), int64)

    if (n_local_experts <= 0) then
      call set_offset_reason(reason, 'n_local_experts must be positive')
      return
    end if
    if (local_id < 0 .or. local_id >= n_local_experts) then
      call set_offset_reason(reason, 'local expert id is outside cache placement')
      return
    end if
    if (expert_bytes <= 0_int64) then
      call set_offset_reason(reason, 'expert byte size must be positive')
      return
    end if
    if (expert_bytes > max_shape) then
      call set_offset_reason(reason, 'single expert slice exceeds Fortran shape limit')
      return
    end if

    local_id_64 = int(local_id, int64)
    if (local_id_64 > max_i64 / expert_bytes) then
      call set_offset_reason(reason, 'local expert byte offset overflows int64')
      return
    end if
    offset = local_id_64 * expert_bytes
    if (offset > max_i64 - expert_bytes) then
      call set_offset_reason(reason, 'local expert byte range overflows int64')
      offset = 0_int64
      return
    end if
    if (offset > max_ptr - expert_bytes) then
      call set_offset_reason(reason, 'local expert byte range overflows c_intptr_t')
      offset = 0_int64
      return
    end if

    call set_offset_reason(reason, '')
    ok = .true.
  end function

  subroutine set_offset_reason(reason, msg)
    character(len=*), intent(out), optional :: reason
    character(len=*), intent(in) :: msg

    if (present(reason)) reason = msg
  end subroutine

  ! Unpack Q8_0 wire format into worker internal buffers (buf_q8e, buf_sce).
  ! Wire: nb blocks × 34 bytes = [2 FP16 scale | 32 int8 qs] per block.
  ! Output: buf_q8e(1:n) int8 flat, buf_sce(1:nb) float32 scales.
  ! Skips the F32→Q8_0 quantize: wire Q8_0 → worker Q8_0 directly.
  subroutine q8_0_unpack_to_bufs(wire_bytes, tok, n_embd)
    use quant, only: fp16_to_real32_bits
    integer(1), intent(in) :: wire_bytes(*)
    integer, intent(in) :: tok, n_embd
    integer, parameter :: QK = 32, BB = 34
    integer :: nb, ib, src
    integer(4) :: hbits

    nb = n_embd / QK
    src = (tok - 1) * nb * BB

    do ib = 0, nb - 1
      hbits = iand(int(wire_bytes(src + 1), 4), 255) + &
              ishft(iand(int(wire_bytes(src + 2), 4), 255), 8)
      buf_sce(ib + 1) = fp16_to_real32_bits(hbits)
      buf_q8e(ib * QK + 1 : ib * QK + QK) = wire_bytes(src + 3 : src + 2 + QK)
      src = src + BB
    end do
  end subroutine

  ! --- Q4_0 SwiGLU: single parallel region (gate+up+SiLU+quantize+down) ---

  subroutine worker_swiglu_expert(gate_blocks, up_blocks, down_blocks, &
                                   activation, n_embd, n_ff, output, backend, &
                                   pre_quantized)
    integer(int8), intent(in), target :: gate_blocks(:)
    integer(int8), intent(in), target :: up_blocks(:)
    integer(int8), intent(in), target :: down_blocks(:)
    real(real32), intent(in) :: activation(:)
    integer, intent(in) :: n_embd, n_ff
    real(real32), intent(out) :: output(:)
    integer, intent(in), optional :: backend
    logical, intent(in), optional :: pre_quantized

    integer :: be, row, nb_gu, rb_gu, nb_d, rb_d, ib, bk, j
    integer(c_intptr_t) :: base_g, base_u, base_d
    type(c_ptr) :: qs_p, sc_p, qs_d_p, sc_d_p
    real(real32) :: g, amax, qd, qid
    logical :: preq

    be = WORKER_BACKEND_ASM
    if (present(backend)) be = backend
    preq = .false.
    if (present(pre_quantized)) preq = pre_quantized

    call ensure_bufs(n_embd, n_ff)

    select case (be)
    case (WORKER_BACKEND_ASM)
      if (.not. preq) call q8_0_quantize_row(activation, n_embd, buf_q8e, buf_sce)

      nb_gu = n_embd / Q4_0_BLOCK_SIZE
      rb_gu = q4_0_row_bytes(n_embd)
      nb_d = n_ff / Q4_0_BLOCK_SIZE
      rb_d = q4_0_row_bytes(n_ff)
      base_g = transfer(c_loc(gate_blocks(1)), base_g)
      base_u = transfer(c_loc(up_blocks(1)), base_u)
      base_d = transfer(c_loc(down_blocks(1)), base_d)
      qs_p = c_loc(buf_q8e(1))
      sc_p = c_loc(buf_sce(1))
      qs_d_p = c_loc(buf_q8f(1))
      sc_d_p = c_loc(buf_scf(1))

      !$omp parallel private(row, g, ib, bk, j, amax, qd, qid)
      !$omp do schedule(static)
      do row = 0, n_ff - 1
        buf_gate(row + 1) = c_q4_0_dot_avx2( &
          transfer(base_g + int(row, c_intptr_t) * int(rb_gu, c_intptr_t), qs_p), &
          qs_p, sc_p, nb_gu)
      end do
      !$omp end do
      !$omp do schedule(static)
      do row = 0, n_ff - 1
        buf_up(row + 1) = c_q4_0_dot_avx2( &
          transfer(base_u + int(row, c_intptr_t) * int(rb_gu, c_intptr_t), qs_p), &
          qs_p, sc_p, nb_gu)
      end do
      !$omp end do
      !$omp do schedule(static)
      do ib = 0, nb_d - 1
        bk = ib * Q8_0_BLOCK_SIZE
        amax = 0.0_real32
        do j = 1, Q8_0_BLOCK_SIZE
          g = buf_gate(bk + j)
          buf_hidden(bk + j) = (g / (1.0_real32 + exp(-g))) * buf_up(bk + j)
          amax = max(amax, abs(buf_hidden(bk + j)))
        end do
        qd = amax / 127.0_real32
        buf_scf(ib + 1) = qd
        if (amax > 0.0_real32) then
          qid = 127.0_real32 / amax
        else
          qid = 0.0_real32
        end if
        do j = 1, Q8_0_BLOCK_SIZE
          buf_q8f(bk + j) = int(nint(buf_hidden(bk + j) * qid), int8)
        end do
      end do
      !$omp end do
      !$omp do schedule(static)
      do row = 0, n_embd - 1
        output(row + 1) = c_q4_0_dot_avx2( &
          transfer(base_d + int(row, c_intptr_t) * int(rb_d, c_intptr_t), qs_d_p), &
          qs_d_p, sc_d_p, nb_d)
      end do
      !$omp end do
      !$omp end parallel

    case (WORKER_BACKEND_INT)
      call q8_0_quantize_row(activation, n_embd, buf_q8e, buf_sce)
      call q4_0_matvec_q8_0_int_preq(gate_blocks, buf_q8e, buf_sce, &
                                      n_embd, n_ff, buf_gate)
      call q4_0_matvec_q8_0_int_preq(up_blocks, buf_q8e, buf_sce, &
                                      n_embd, n_ff, buf_up)
      do row = 1, n_ff
        g = buf_gate(row)
        buf_hidden(row) = (g / (1.0_real32 + exp(-g))) * buf_up(row)
      end do
      call q8_0_quantize_row(buf_hidden, n_ff, buf_q8f, buf_scf)
      call q4_0_matvec_q8_0_int_preq(down_blocks, buf_q8f, buf_scf, &
                                      n_ff, n_embd, output)

    case default
      call q4_0_matvec_f32(gate_blocks, activation, n_embd, n_ff, buf_gate)
      call q4_0_matvec_f32(up_blocks, activation, n_embd, n_ff, buf_up)
      do row = 1, n_ff
        g = buf_gate(row)
        buf_hidden(row) = (g / (1.0_real32 + exp(-g))) * buf_up(row)
      end do
      call q4_0_matvec_f32(down_blocks, buf_hidden, n_ff, n_embd, output)
    end select
  end subroutine

  ! --- Q8_0 SwiGLU for shared expert: fused gate+up+SiLU then down ---

  subroutine worker_swiglu_q8_0(gate_blocks, up_blocks, down_blocks, &
                                 activation, n_embd, n_ff, output)
    integer(int8), intent(in), target :: gate_blocks(:)
    integer(int8), intent(in), target :: up_blocks(:)
    integer(int8), intent(in), target :: down_blocks(:)
    real(real32), intent(in) :: activation(:)
    integer, intent(in) :: n_embd, n_ff
    real(real32), intent(out) :: output(:)

    integer :: row, nb_gu, rb_gu, nb_d, rb_d
    integer(c_intptr_t) :: base_g, base_u, base_d
    type(c_ptr) :: qs_p, sc_p
    real(real32) :: g

    call ensure_bufs(n_embd, n_ff)

    call q8_0_quantize_row(activation, n_embd, buf_q8e, buf_sce)

    nb_gu = n_embd / Q8_0_BLOCK_SIZE
    rb_gu = nb_gu * Q8_0_BLOCK_BYTES
    base_g = transfer(c_loc(gate_blocks(1)), base_g)
    base_u = transfer(c_loc(up_blocks(1)), base_u)
    qs_p = c_loc(buf_q8e(1))
    sc_p = c_loc(buf_sce(1))

    !$omp parallel private(row, g)
    !$omp do schedule(static)
    do row = 0, n_ff - 1
      buf_gate(row + 1) = c_q8_0_dot_avx2( &
        transfer(base_g + int(row, c_intptr_t) * int(rb_gu, c_intptr_t), qs_p), &
        qs_p, sc_p, nb_gu)
    end do
    !$omp end do nowait
    !$omp do schedule(static)
    do row = 0, n_ff - 1
      buf_up(row + 1) = c_q8_0_dot_avx2( &
        transfer(base_u + int(row, c_intptr_t) * int(rb_gu, c_intptr_t), qs_p), &
        qs_p, sc_p, nb_gu)
    end do
    !$omp end do
    !$omp do schedule(static)
    do row = 1, n_ff
      g = buf_gate(row)
      buf_hidden(row) = (g / (1.0_real32 + exp(-g))) * buf_up(row)
    end do
    !$omp end do
    !$omp end parallel

    call q8_0_quantize_row(buf_hidden, n_ff, buf_q8f, buf_scf)

    nb_d = n_ff / Q8_0_BLOCK_SIZE
    rb_d = nb_d * Q8_0_BLOCK_BYTES
    base_d = transfer(c_loc(down_blocks(1)), base_d)
    qs_p = c_loc(buf_q8f(1))
    sc_p = c_loc(buf_scf(1))

    !$omp parallel do schedule(static) private(row)
    do row = 0, n_embd - 1
      output(row + 1) = c_q8_0_dot_avx2( &
        transfer(base_d + int(row, c_intptr_t) * int(rb_d, c_intptr_t), qs_p), &
        qs_p, sc_p, nb_d)
    end do
    !$omp end parallel do
  end subroutine

  subroutine worker_init(ws, disp, moe_cfg, me, n_workers, n_embd, n_ff, n_moe_layers, &
       n_expert)
    use iso_c_binding, only: c_size_t, c_intptr_t, c_f_pointer, c_int32_t => c_int32_t
    use dispatch, only: dispatch_t, c_ptr_add, CACHE_HEADER_SIZE, CACHE_MAGIC
    use moe, only: moe_config_t, moe_config_hash, moe_expert_local_id
    use fmmap, only: mmap_t, mmap_open_populate, mmap_status_ok
    type(worker_state_t), intent(inout) :: ws
    type(dispatch_t), intent(in) :: disp
    type(moe_config_t), intent(in) :: moe_cfg
    integer, intent(in) :: me, n_workers, n_embd, n_ff, n_moe_layers
    integer, intent(in), optional :: n_expert
    type(mmap_t) :: shm_cache
    character(len=128) :: shm_path
    integer(c_size_t) :: total_bytes
    integer(4), pointer :: hdr_i32(:)
    integer(int64), pointer :: hdr_i64(:)
    integer(c_intptr_t) :: base_addr
    integer(int64) :: my_hash, total_gate, total_up, total_down
    integer(int64) :: actual_bytes, actual_hash
    integer :: actual_magic
    logical :: have_header

    ws%w_id = me
    call worker_pin_socket(me)
    ws%n_embd = n_embd
    ws%n_ff = n_ff
    ws%n_moe_layers = n_moe_layers
    ws%n_total = moe_cfg%n_total
    ws%gate_exp_bytes = int(q4_0_row_bytes(ws%n_embd), int64) * int(ws%n_ff, int64)
    ws%up_exp_bytes = ws%gate_exp_bytes
    ws%down_exp_bytes = int(q4_0_row_bytes(ws%n_ff), int64) * int(ws%n_embd, int64)
    ws%layer_gate_bytes = int(ws%n_total, int64) * ws%gate_exp_bytes
    ws%layer_up_bytes = int(ws%n_total, int64) * ws%up_exp_bytes
    ws%layer_down_bytes = int(ws%n_total, int64) * ws%down_exp_bytes
    total_gate = ws%layer_gate_bytes * int(ws%n_moe_layers, int64)
    total_up = ws%layer_up_bytes * int(ws%n_moe_layers, int64)
    total_down = ws%layer_down_bytes * int(ws%n_moe_layers, int64)

    total_bytes = int(total_gate + total_up + total_down + CACHE_HEADER_SIZE, c_size_t)
    my_hash = moe_config_hash(moe_cfg, n_workers, me)
    write(shm_path, '(a,i0,a,i0,a)') '/dev/shm/numa', mod(me - 1, 2), &
         '/kimi-w', me - 1, '-experts.bin'

    shm_cache = mmap_open_populate(trim(shm_path))
    actual_bytes = int(shm_cache%len, int64)
    have_header = shm_cache%status == mmap_status_ok .and. &
         actual_bytes >= int(CACHE_HEADER_SIZE, int64)
    actual_magic = -1
    actual_hash = 0_int64

    if (have_header) then
      call c_f_pointer(shm_cache%ptr, hdr_i32, [16])
      call c_f_pointer(shm_cache%ptr, hdr_i64, [8])
      actual_magic = hdr_i32(1)
      actual_hash = hdr_i64(2)
    end if

    if (shm_cache%status /= mmap_status_ok) then
      call worker_cache_fail(me, trim(shm_path), &
           worker_cache_failure_reason(shm_cache%status, shm_cache%err), &
           actual_bytes, int(total_bytes, int64), have_header, actual_magic, &
           CACHE_MAGIC, actual_hash, my_hash, shm_cache%status, shm_cache%err, &
           moe_cfg, n_workers, n_embd, n_ff, n_moe_layers, &
           ws%gate_exp_bytes, ws%up_exp_bytes, ws%down_exp_bytes)
      error stop 'Run prepare_cache before oshrun.'
    end if

    if (actual_bytes /= int(total_bytes, int64)) then
      call worker_cache_fail(me, trim(shm_path), 'wrong cache file size', &
           actual_bytes, int(total_bytes, int64), have_header, actual_magic, &
           CACHE_MAGIC, actual_hash, my_hash, shm_cache%status, shm_cache%err, &
           moe_cfg, n_workers, n_embd, n_ff, n_moe_layers, &
           ws%gate_exp_bytes, ws%up_exp_bytes, ws%down_exp_bytes)
      error stop 'Run prepare_cache before oshrun.'
    end if

    if (actual_magic /= CACHE_MAGIC) then
      call worker_cache_fail(me, trim(shm_path), 'bad cache magic', &
           actual_bytes, int(total_bytes, int64), have_header, actual_magic, &
           CACHE_MAGIC, actual_hash, my_hash, shm_cache%status, shm_cache%err, &
           moe_cfg, n_workers, n_embd, n_ff, n_moe_layers, &
           ws%gate_exp_bytes, ws%up_exp_bytes, ws%down_exp_bytes)
      error stop 'Re-run prepare_cache.'
    end if

    if (actual_hash /= my_hash) then
      call worker_cache_fail(me, trim(shm_path), 'cache placement hash mismatch', &
           actual_bytes, int(total_bytes, int64), have_header, actual_magic, &
           CACHE_MAGIC, actual_hash, my_hash, shm_cache%status, shm_cache%err, &
           moe_cfg, n_workers, n_embd, n_ff, n_moe_layers, &
           ws%gate_exp_bytes, ws%up_exp_bytes, ws%down_exp_bytes)
      error stop 'Re-run prepare_cache.'
    end if
    if (me == 1) write(*,'(a,a)') '  /dev/shm cache HIT: ', trim(shm_path)

    base_addr = transfer(shm_cache%ptr, base_addr) + int(CACHE_HEADER_SIZE, c_intptr_t)
    ws%gate_cp = transfer(base_addr, ws%gate_cp)
    base_addr = base_addr + int(total_gate, c_intptr_t)
    ws%up_cp = transfer(base_addr, ws%up_cp)
    base_addr = base_addr + int(total_up, c_intptr_t)
    ws%down_cp = transfer(base_addr, ws%down_cp)

    ws%n_expert = 384
    if (present(n_expert)) ws%n_expert = n_expert
    ws%n_primary = moe_cfg%n_primary
    block
      integer :: eid
      allocate(ws%global_to_local(0:ws%n_expert - 1))
      ws%global_to_local = -1
      do eid = 0, ws%n_expert - 1
        ws%global_to_local(eid) = moe_expert_local_id(moe_cfg, n_workers, eid, me - 1)
      end do
    end block

    ws%ready = .true.
  end subroutine

  subroutine worker_cache_fail(me, path, reason, actual_bytes, expected_bytes, &
       have_header, actual_magic, expected_magic, actual_hash, expected_hash, &
       mmap_status, mmap_errno, moe_cfg, n_workers, n_embd, n_ff, n_moe_layers, &
       gate_exp_bytes, up_exp_bytes, down_exp_bytes)
    use dispatch, only: CACHE_HEADER_SIZE
    use moe, only: moe_config_t
    integer, intent(in) :: me, n_workers, n_embd, n_ff, n_moe_layers
    character(*), intent(in) :: path, reason
    integer(int64), intent(in) :: actual_bytes, expected_bytes
    logical, intent(in) :: have_header
    integer, intent(in) :: actual_magic, expected_magic, mmap_status
    integer(c_int), intent(in) :: mmap_errno
    integer(int64), intent(in) :: actual_hash, expected_hash
    type(moe_config_t), intent(in) :: moe_cfg
    integer(int64), intent(in) :: gate_exp_bytes, up_exp_bytes, down_exp_bytes
    integer(int64) :: expected_payload

    expected_payload = expected_bytes - int(CACHE_HEADER_SIZE, int64)

    write(error_unit,'(a,i0,a,a)') 'worker_init: PE ', me, ' invalid worker cache: ', &
         trim(reason)
    write(error_unit,'(a,a)') '  path: ', trim(path)
    write(error_unit,'(a,a)') '  mmap_status: ', trim(worker_cache_mmap_status_name(mmap_status))
    if (mmap_errno /= 0_c_int) write(error_unit,'(a,i0)') '  errno: ', mmap_errno
    write(error_unit,'(a,i0,a,i0)') '  bytes: actual=', actual_bytes, &
         ' expected=', expected_bytes
    write(error_unit,'(a,i0,a,i0,a,i0)') '  layout bytes: header=', CACHE_HEADER_SIZE, &
         ' payload=', expected_payload, ' gate_exp=', gate_exp_bytes
    write(error_unit,'(a,i0,a,i0)') '  layout bytes: up_exp=', up_exp_bytes, &
         ' down_exp=', down_exp_bytes
    write(error_unit,'(a,i0,a,i0,a,i0,a,i0,a,i0)') '  model dims: n_workers=', n_workers, &
         ' n_total=', moe_cfg%n_total, ' n_embd=', n_embd, ' n_ff=', n_ff, &
         ' n_moe_layers=', n_moe_layers
    write(error_unit,'(a,i0,a,i0,a,i0)') '  placement: n_primary=', moe_cfg%n_primary, &
         ' n_replicas=', moe_cfg%n_replicas, ' worker_index=', me - 1
    if (have_header) then
      write(error_unit,'(a,i0,a,i0)') '  magic: actual=', actual_magic, &
           ' expected=', expected_magic
      write(error_unit,'(a,i0,a,i0)') '  hash: actual=', actual_hash, &
           ' expected=', expected_hash
    else
      write(error_unit,'(a)') '  header: unavailable (file missing, zero-sized, ' // &
           'mapping failed, or shorter than cache header)'
      write(error_unit,'(a,i0)') '  magic expected: ', expected_magic
      write(error_unit,'(a,i0)') '  hash expected: ', expected_hash
    end if
  end subroutine

  function worker_cache_failure_reason(status, err) result(reason)
    use fmmap, only: mmap_status_open_failed, mmap_status_empty, &
         mmap_status_size_failed, mmap_status_map_failed, mmap_status_invalid_size, &
         mmap_status_truncate_failed
    integer, intent(in) :: status
    integer(c_int), intent(in) :: err
    character(len=48) :: reason
    integer, parameter :: ENOENT = 2

    select case (status)
    case (mmap_status_open_failed)
      if (err == ENOENT) then
        reason = 'missing cache file'
      else
        reason = 'cache open failed'
      end if
    case (mmap_status_empty)
      reason = 'zero-sized cache file'
    case (mmap_status_size_failed)
      reason = 'cache size query failed'
    case (mmap_status_map_failed)
      reason = 'cache mapping failed'
    case (mmap_status_invalid_size)
      reason = 'invalid cache size'
    case (mmap_status_truncate_failed)
      reason = 'cache truncate failed'
    case default
      reason = 'cache mapping unavailable'
    end select
  end function

  function worker_cache_mmap_status_name(status) result(name)
    use fmmap, only: mmap_status_ok, mmap_status_open_failed, mmap_status_empty, &
         mmap_status_size_failed, mmap_status_map_failed, mmap_status_invalid_size, &
         mmap_status_truncate_failed
    integer, intent(in) :: status
    character(len=32) :: name

    select case (status)
    case (mmap_status_ok)
      name = 'ok'
    case (mmap_status_open_failed)
      name = 'open_failed'
    case (mmap_status_empty)
      name = 'empty'
    case (mmap_status_size_failed)
      name = 'size_failed'
    case (mmap_status_truncate_failed)
      name = 'truncate_failed'
    case (mmap_status_map_failed)
      name = 'map_failed'
    case (mmap_status_invalid_size)
      name = 'invalid_size'
    case default
      write(name,'(a,i0)') 'unknown:', status
    end select
  end function

  subroutine worker_loop(ws, disp)
    use iso_c_binding, only: c_size_t, c_int32_t, c_intptr_t, c_f_pointer
    use dispatch, only: dispatch_t, c_ptr_add, SHMEM_CMP_GT
    use shmem, only: shmem_int32_wait_until, shmem_float_put_nbi, &
         shmem_putmem_nbi, shmem_quiet
    type(worker_state_t), intent(in) :: ws
    type(dispatch_t), intent(in) :: disp

    integer :: request_id, last_request_id, moe_layer, ns, k, il, lid, resp_off
    integer :: ntok, t, tok_off, ids_off
    real(real32), allocatable :: partial(:), local_out(:), batch_out(:)
    integer(int8), pointer :: g_slice(:), u_slice(:), d_slice(:)
    integer(c_int) :: fbuf(1)
    integer(int64) :: offset
    integer(c_int), contiguous, pointer :: my_rflag(:)
    type(c_ptr) :: my_rflag_cp

    allocate(partial(ws%n_embd), local_out(ws%n_embd))
    allocate(batch_out(ws%n_embd * disp%max_batch))
    my_rflag_cp = c_ptr_add(disp%rflag_cp, int(ws%w_id - 1, c_size_t) * 4_c_size_t)
    call c_f_pointer(my_rflag_cp, my_rflag, [1])

    last_request_id = 0
    do
      call shmem_int32_wait_until(disp%req_flag(1), SHMEM_CMP_GT, &
           int(last_request_id, c_int32_t))
      request_id = disp%req_flag(1)
      if (request_id <= last_request_id) cycle
      last_request_id = request_id

      moe_layer = disp%req_layer(1)
      if (moe_layer < 0) exit

      ntok = disp%req_ntok(1)

      if (ntok > 1) then
        ! --- Batch path: expert-first iteration for L3 cache reuse ---
        ! Build (expert_lid, token, weight) work list, sorted by expert.
        ! Expert weights (~8 MB) stay in L3 CCD (32 MB) across all tokens
        ! that selected that expert, avoiding DRAM reloads.
        block
          integer :: n_work, iw, eid, prev_lid
          integer :: work_lid(disp%n_used * ntok)
          integer :: work_tok(disp%n_used * ntok)
          real(real32) :: work_wt(disp%n_used * ntok)

          ! Phase 1: collect work items from pre-partitioned routes.
          ! PE 0 already ran moe_partition_routes per token and packed
          ! LOCAL expert IDs for this worker. No global→local mapping needed.
          n_work = 0
          do t = 1, ntok
            ids_off = (t - 1) * disp%n_used
            ns = disp%req_tok_nsel(t)
            do k = 1, ns
              lid = disp%req_tok_ids(ids_off + k)
              if (lid < 0) cycle
              n_work = n_work + 1
              work_lid(n_work) = lid
              work_tok(n_work) = t
              work_wt(n_work) = disp%req_tok_wts(ids_off + k)
            end do
          end do

          ! Phase 2: sort by expert local_id (insertion sort, n_work ~ 500)
          call sort_work_by_expert(work_lid, work_tok, work_wt, n_work)

          ! Phase 3: zero batch output
          batch_out(1:ws%n_embd * ntok) = 0.0_real32

          ! Ensure scratch buffers exist before q8_0_unpack_to_bufs writes
          ! to buf_q8e/buf_sce (they are module-level allocatables).
          call ensure_bufs(ws%n_embd, ws%n_ff)

          ! Phase 4: iterate expert-first — weights stay in L3
          prev_lid = -1
          do iw = 1, n_work
            lid = work_lid(iw)
            t = work_tok(iw)
            tok_off = (t - 1) * ws%n_embd

            if (lid /= prev_lid) then
              offset = int(moe_layer - 1, int64) * ws%layer_gate_bytes
              call get_slice_cp(ws%gate_cp, offset, lid, ws%n_total, &
                   ws%gate_exp_bytes, g_slice)
              offset = int(moe_layer - 1, int64) * ws%layer_up_bytes
              call get_slice_cp(ws%up_cp, offset, lid, ws%n_total, &
                   ws%up_exp_bytes, u_slice)
              offset = int(moe_layer - 1, int64) * ws%layer_down_bytes
              call get_slice_cp(ws%down_cp, offset, lid, ws%n_total, &
                   ws%down_exp_bytes, d_slice)
              prev_lid = lid
            end if

            ! Unpack Q8_0 wire bytes directly into worker buffers,
            ! skipping the F32 round-trip (dequant + re-quantize).
            block
              integer(1), pointer :: act_bytes(:)
              call c_f_pointer(disp%act_cp, act_bytes, &
                   [34 * (ws%n_embd / 32) * ntok])
              call q8_0_unpack_to_bufs(act_bytes, t, ws%n_embd)
            end block
            call worker_swiglu_expert(g_slice, u_slice, d_slice, &
                 partial, &
                 ws%n_embd, ws%n_ff, local_out, WORKER_BACKEND_ASM, &
                 pre_quantized=.true.)
            do il = 1, ws%n_embd
              batch_out(tok_off + il) = batch_out(tok_off + il) + &
                   work_wt(iw) * local_out(il)
            end do
          end do
        end block

        resp_off = (ws%w_id - 1) * (ws%n_embd * ntok) + 1
        call shmem_putmem_nbi(disp%resp_out(resp_off:resp_off + ws%n_embd * ntok - 1), &
             batch_out(1:ws%n_embd * ntok), &
             int(ws%n_embd * ntok, c_size_t) * 4_c_size_t, 0_c_int)
      else
        ! --- Single-token path ---
        ns = disp%req_nsel(1)

        if (ns > 0) then
          call ensure_bufs(ws%n_embd, ws%n_ff)
          if (ntok == -1) then
            block
              integer(1), pointer :: act_bytes(:)
              call c_f_pointer(disp%act_cp, act_bytes, [34 * (ws%n_embd / 32)])
              call q8_0_unpack_to_bufs(act_bytes, 1, ws%n_embd)
            end block
          else
            call q8_0_quantize_row(disp%req_act, ws%n_embd, buf_q8e, buf_sce)
          end if
          if (ns == 1) then
            lid = disp%req_ids(1)
            offset = int(moe_layer - 1, int64) * ws%layer_gate_bytes
            call get_slice_cp(ws%gate_cp, offset, lid, ws%n_total, &
                 ws%gate_exp_bytes, g_slice)
            offset = int(moe_layer - 1, int64) * ws%layer_up_bytes
            call get_slice_cp(ws%up_cp, offset, lid, ws%n_total, &
                 ws%up_exp_bytes, u_slice)
            offset = int(moe_layer - 1, int64) * ws%layer_down_bytes
            call get_slice_cp(ws%down_cp, offset, lid, ws%n_total, &
                 ws%down_exp_bytes, d_slice)

            call worker_swiglu_expert(g_slice, u_slice, d_slice, &
                 disp%req_act, ws%n_embd, ws%n_ff, local_out, WORKER_BACKEND_ASM, &
                 pre_quantized=.true.)
            do il = 1, ws%n_embd
              partial(il) = disp%req_wts(1) * local_out(il)
            end do
          else
            partial = 0.0_real32
            do k = 1, ns
              lid = disp%req_ids(k)
              offset = int(moe_layer - 1, int64) * ws%layer_gate_bytes
              call get_slice_cp(ws%gate_cp, offset, lid, ws%n_total, &
                   ws%gate_exp_bytes, g_slice)
              offset = int(moe_layer - 1, int64) * ws%layer_up_bytes
              call get_slice_cp(ws%up_cp, offset, lid, ws%n_total, &
                   ws%up_exp_bytes, u_slice)
              offset = int(moe_layer - 1, int64) * ws%layer_down_bytes
              call get_slice_cp(ws%down_cp, offset, lid, ws%n_total, &
                   ws%down_exp_bytes, d_slice)

              call worker_swiglu_expert(g_slice, u_slice, d_slice, &
                   disp%req_act, ws%n_embd, ws%n_ff, local_out, WORKER_BACKEND_ASM, &
                   pre_quantized=.true.)
              do il = 1, ws%n_embd
                partial(il) = partial(il) + disp%req_wts(k) * local_out(il)
              end do
            end do
          end if
        else
          partial = 0.0_real32
        end if

        resp_off = (ws%w_id - 1) * ws%n_embd + 1
        call shmem_putmem_nbi(disp%resp_out(resp_off:resp_off + ws%n_embd - 1), &
             partial, int(ws%n_embd, c_size_t) * 4_c_size_t, 0_c_int)
      end if

      fbuf(1) = request_id
      call shmem_putmem_nbi(my_rflag, fbuf, 4_c_size_t, 0_c_int)
      call shmem_quiet()
    end do

    deallocate(partial, local_out, batch_out)
  end subroutine

  subroutine sort_work_by_expert(lid, tok, wt, n)
    integer, intent(inout) :: lid(:), tok(:)
    real(real32), intent(inout) :: wt(:)
    integer, intent(in) :: n
    integer :: i, j, tl, tt
    real(real32) :: tw

    do i = 2, n
      tl = lid(i); tt = tok(i); tw = wt(i)
      j = i - 1
      do while (j >= 1 .and. lid(j) > tl)
        lid(j+1) = lid(j); tok(j+1) = tok(j); wt(j+1) = wt(j)
        j = j - 1
      end do
      lid(j+1) = tl; tok(j+1) = tt; wt(j+1) = tw
    end do
  end subroutine

  subroutine get_slice_cp(base, layer_offset, local_id, n_total, expert_bytes, slice)
    type(c_ptr), intent(in) :: base
    integer(int64), intent(in) :: layer_offset, expert_bytes
    integer, intent(in) :: local_id, n_total
    integer(int8), pointer, intent(out) :: slice(:)
    integer(c_intptr_t) :: addr
    integer(int64) :: within_layer
    type(c_ptr) :: p
    character(len=160) :: offset_reason

    if (layer_offset < 0_int64) error stop 'get_slice_cp: negative layer offset'
    if (.not. worker_expert_byte_offset(local_id, n_total, expert_bytes, &
         within_layer, offset_reason)) then
      write(error_unit,'(a,a)') 'get_slice_cp: ', trim(offset_reason)
      error stop 'worker cache slice offset invalid'
    end if
    if (layer_offset > int(huge(0_c_intptr_t), int64) - within_layer) then
      error stop 'get_slice_cp: layer byte offset overflows c_intptr_t'
    end if

    addr = transfer(base, addr) + int(layer_offset + within_layer, c_intptr_t)
    p = transfer(addr, p)
    call c_f_pointer(p, slice, [int(expert_bytes)])
  end subroutine

  subroutine worker_pin_socket(me)
    use iso_c_binding, only: c_int, c_long, c_size_t
    !$ use omp_lib, only: omp_get_max_threads, omp_set_num_threads
    integer, intent(in) :: me
    integer :: socket, cpu, pkg, first_sib, u, ios
    integer :: n_total, n_physical
    integer(c_long) :: mask(16)  ! 1024 bits
    character(len=128) :: path, buf

    interface
      integer(c_int) function sched_setaffinity(pid, cpusetsize, mask) bind(C)
        import :: c_int, c_size_t, c_long
        integer(c_int), value :: pid
        integer(c_size_t), value :: cpusetsize
        integer(c_long), intent(in) :: mask(*)
      end function
    end interface

    socket = mod(me - 1, 2)
    mask = 0
    n_total = 0
    n_physical = 0

    do cpu = 0, 1023
      ! Check socket
      write(path, '(a,i0,a)') &
           '/sys/devices/system/cpu/cpu', cpu, '/topology/physical_package_id'
      open(newunit=u, file=trim(path), status='old', action='read', iostat=ios)
      if (ios /= 0) exit
      read(u, *, iostat=ios) pkg
      close(u)
      if (pkg /= socket) cycle

      ! This CPU is on our socket — add to affinity mask (physical + SMT)
      mask(cpu / 64 + 1) = ior(mask(cpu / 64 + 1), ishft(1_c_long, mod(cpu, 64)))
      n_total = n_total + 1

      ! Check if this is a physical core (first in siblings list)
      write(path, '(a,i0,a)') &
           '/sys/devices/system/cpu/cpu', cpu, '/topology/thread_siblings_list'
      open(newunit=u, file=trim(path), status='old', action='read', iostat=ios)
      if (ios /= 0) cycle
      read(u, '(a)', iostat=ios) buf
      close(u)
      read(buf, *, iostat=ios) first_sib
      if (first_sib == cpu) n_physical = n_physical + 1
    end do

    if (n_total > 0) then
      ios = sched_setaffinity(0, int(size(mask) * 8, c_size_t), mask)
      if (ios == 0) then
        !$ call omp_set_num_threads(min(21, n_physical))
        write(*, '(a,i0,a,i0,a,i0,a,i0,a)', advance='no') &
             '  PE ', me, ': socket ', socket, &
             ' (', n_physical, ' cores, ', n_total, ' hw threads)'
        !$ write(*, '(a,i0,a)', advance='no') ' omp_max=', omp_get_max_threads(), ','
        write(*, '(a)') ''
      else
        write(*, '(a,i0,a)') '  PE ', me, ': pin failed (non-fatal)'
      end if
    end if
  end subroutine

end module worker
