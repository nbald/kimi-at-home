module worker
  use iso_fortran_env, only: int8, int64, real32
  use iso_c_binding, only: c_ptr, c_float, c_int, c_loc, c_intptr_t
  use quant, only: q4_0_matvec_f32, q4_0_matvec_q8_0_int, q4_0_matvec_q8_0_asm, &
                   q4_0_matvec_q8_0_asm_preq, q4_0_matvec_q8_0_int_preq, &
                   q8_0_quantize_row, q4_0_row_bytes, Q4_0_BLOCK_SIZE, &
                   Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES
  implicit none
  private

  integer, public, parameter :: WORKER_BACKEND_F32 = 0
  integer, public, parameter :: WORKER_BACKEND_INT = 1
  integer, public, parameter :: WORKER_BACKEND_ASM = 2

  public :: worker_q4_0_selected_matvec
  public :: worker_swiglu_expert
  public :: worker_swiglu_q8_0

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
    integer :: row_bytes, expert_bytes, slot, expert_id, first, last, be
    integer(int64) :: expert_bytes_64, local_bytes_64, first_64

    be = WORKER_BACKEND_ASM
    if (present(backend)) be = backend

    if (n_cols <= 0) error stop 'worker_q4_0_selected_matvec: n_cols must be positive'
    if (n_rows <= 0) error stop 'worker_q4_0_selected_matvec: n_rows must be positive'
    if (n_local_experts <= 0) &
      error stop 'worker_q4_0_selected_matvec: n_local_experts must be positive'

    row_bytes = q4_0_row_bytes(n_cols)
    expert_bytes_64 = int(row_bytes, int64) * int(n_rows, int64)
    local_bytes_64 = expert_bytes_64 * int(n_local_experts, int64)
    expert_bytes = int(expert_bytes_64)

    do slot = 1, size(selected_local_ids)
      expert_id = selected_local_ids(slot)
      first_64 = int(expert_id, int64) * expert_bytes_64 + 1_int64
      first = int(first_64)
      last = first + expert_bytes - 1

      select case (be)
      case (WORKER_BACKEND_ASM)
        call q4_0_matvec_q8_0_asm(expert_blocks(first:last), activation, &
                                   n_cols, n_rows, outputs(1:n_rows, slot))
      case (WORKER_BACKEND_INT)
        call q4_0_matvec_q8_0_int(expert_blocks(first:last), activation, &
                                   n_cols, n_rows, outputs(1:n_rows, slot))
      case default
        call q4_0_matvec_f32(expert_blocks(first:last), activation, &
                              n_cols, n_rows, outputs(1:n_rows, slot))
      end select
    end do
  end subroutine

  ! --- Q4_0 SwiGLU: single parallel region (gate+up+SiLU+quantize+down) ---

  subroutine worker_swiglu_expert(gate_blocks, up_blocks, down_blocks, &
                                   activation, n_embd, n_ff, output, backend)
    integer(int8), intent(in), target :: gate_blocks(:)
    integer(int8), intent(in), target :: up_blocks(:)
    integer(int8), intent(in), target :: down_blocks(:)
    real(real32), intent(in) :: activation(:)
    integer, intent(in) :: n_embd, n_ff
    real(real32), intent(out) :: output(:)
    integer, intent(in), optional :: backend

    integer :: be, row, nb_gu, rb_gu, nb_d, rb_d, ib, bk, j
    integer(c_intptr_t) :: base_g, base_u, base_d
    type(c_ptr) :: qs_p, sc_p, qs_d_p, sc_d_p
    real(real32) :: g, amax, qd, qid

    be = WORKER_BACKEND_ASM
    if (present(backend)) be = backend

    call ensure_bufs(n_embd, n_ff)

    select case (be)
    case (WORKER_BACKEND_ASM)
      call q8_0_quantize_row(activation, n_embd, buf_q8e, buf_sce)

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
      !$omp end do nowait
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

end module worker
