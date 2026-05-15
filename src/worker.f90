module worker
  use iso_fortran_env, only: int8, int64, real32
  use quant, only: q4_0_matvec_f32, q4_0_matvec_q8_0_int, q4_0_matvec_q8_0_asm, &
                   q4_0_matvec_q8_0_asm_preq, q4_0_matvec_q8_0_int_preq, &
                   q8_0_quantize_row, q4_0_row_bytes, Q4_0_BLOCK_SIZE
  implicit none
  private

  integer, public, parameter :: WORKER_BACKEND_F32 = 0
  integer, public, parameter :: WORKER_BACKEND_INT = 1
  integer, public, parameter :: WORKER_BACKEND_ASM = 2

  public :: worker_q4_0_selected_matvec
  public :: worker_swiglu_expert

contains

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
    if (size(activation) < n_cols) &
      error stop 'worker_q4_0_selected_matvec: activation vector too short'
    if (size(outputs, 1) < n_rows) &
      error stop 'worker_q4_0_selected_matvec: output rows too short'
    if (size(outputs, 2) < size(selected_local_ids)) &
      error stop 'worker_q4_0_selected_matvec: output expert slots too short'

    row_bytes = q4_0_row_bytes(n_cols)
    if (row_bytes < 0) &
      error stop 'worker_q4_0_selected_matvec: n_cols must be a multiple of 32'

    expert_bytes_64 = int(row_bytes, int64) * int(n_rows, int64)
    local_bytes_64 = expert_bytes_64 * int(n_local_experts, int64)
    if (expert_bytes_64 > int(huge(1), int64)) &
      error stop 'worker_q4_0_selected_matvec: single expert slice too large'
    if (local_bytes_64 > int(huge(1), int64)) &
      error stop 'worker_q4_0_selected_matvec: local expert buffer too large'
    if (size(expert_blocks, kind=int64) < local_bytes_64) &
      error stop 'worker_q4_0_selected_matvec: not enough expert bytes'

    expert_bytes = int(expert_bytes_64)

    do slot = 1, size(selected_local_ids)
      expert_id = selected_local_ids(slot)
      if (expert_id < 0 .or. expert_id >= n_local_experts) &
        error stop 'worker_q4_0_selected_matvec: selected local expert id out of range'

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

  subroutine worker_swiglu_expert(gate_blocks, up_blocks, down_blocks, &
                                   activation, n_embd, n_ff, output, backend)
    integer(int8), intent(in), target :: gate_blocks(:)
    integer(int8), intent(in), target :: up_blocks(:)
    integer(int8), intent(in), target :: down_blocks(:)
    real(real32), intent(in) :: activation(:)
    integer, intent(in) :: n_embd, n_ff
    real(real32), intent(out) :: output(:)
    integer, intent(in), optional :: backend

    integer :: be, i
    real(real32), allocatable :: gate_out(:), up_out(:), hidden(:)
    integer(int8), allocatable :: q8_qs(:)
    real(real32), allocatable :: q8_sc(:)

    be = WORKER_BACKEND_ASM
    if (present(backend)) be = backend

    if (size(activation) < n_embd) &
      error stop 'worker_swiglu_expert: activation too short'
    if (size(output) < n_embd) &
      error stop 'worker_swiglu_expert: output too short'
    if (size(gate_blocks) < q4_0_row_bytes(n_embd) * int(n_ff, int64)) &
      error stop 'worker_swiglu_expert: gate_blocks too short'
    if (size(up_blocks) < q4_0_row_bytes(n_embd) * int(n_ff, int64)) &
      error stop 'worker_swiglu_expert: up_blocks too short'
    if (size(down_blocks) < q4_0_row_bytes(n_ff) * int(n_embd, int64)) &
      error stop 'worker_swiglu_expert: down_blocks too short'

    allocate(gate_out(n_ff), up_out(n_ff), hidden(n_ff))

    select case (be)
    case (WORKER_BACKEND_ASM, WORKER_BACKEND_INT)
      allocate(q8_qs(n_embd), q8_sc(n_embd / Q4_0_BLOCK_SIZE))
      call q8_0_quantize_row(activation, n_embd, q8_qs, q8_sc)

      if (be == WORKER_BACKEND_ASM) then
        call q4_0_matvec_q8_0_asm_preq(gate_blocks, q8_qs, q8_sc, &
                                        n_embd, n_ff, gate_out)
        call q4_0_matvec_q8_0_asm_preq(up_blocks, q8_qs, q8_sc, &
                                        n_embd, n_ff, up_out)
      else
        call q4_0_matvec_q8_0_int_preq(gate_blocks, q8_qs, q8_sc, &
                                        n_embd, n_ff, gate_out)
        call q4_0_matvec_q8_0_int_preq(up_blocks, q8_qs, q8_sc, &
                                        n_embd, n_ff, up_out)
      end if
      deallocate(q8_qs, q8_sc)

      do i = 1, n_ff
        hidden(i) = (gate_out(i) / (1.0_real32 + exp(-gate_out(i)))) * up_out(i)
      end do

      allocate(q8_qs(n_ff), q8_sc(n_ff / Q4_0_BLOCK_SIZE))
      call q8_0_quantize_row(hidden, n_ff, q8_qs, q8_sc)

      if (be == WORKER_BACKEND_ASM) then
        call q4_0_matvec_q8_0_asm_preq(down_blocks, q8_qs, q8_sc, &
                                        n_ff, n_embd, output)
      else
        call q4_0_matvec_q8_0_int_preq(down_blocks, q8_qs, q8_sc, &
                                        n_ff, n_embd, output)
      end if
      deallocate(q8_qs, q8_sc)

    case default
      call q4_0_matvec_f32(gate_blocks, activation, n_embd, n_ff, gate_out)
      call q4_0_matvec_f32(up_blocks, activation, n_embd, n_ff, up_out)

      do i = 1, n_ff
        hidden(i) = (gate_out(i) / (1.0_real32 + exp(-gate_out(i)))) * up_out(i)
      end do

      call q4_0_matvec_f32(down_blocks, hidden, n_ff, n_embd, output)
    end select

    deallocate(gate_out, up_out, hidden)
  end subroutine

end module worker
