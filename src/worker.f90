module worker
  use iso_fortran_env, only: int8, int64, real32
  use quant, only: q4_0_matvec_f32, q4_0_row_bytes
  implicit none
  private

  public :: worker_q4_0_selected_matvec_f32

contains

  subroutine worker_q4_0_selected_matvec_f32(expert_blocks, activation, n_cols, n_rows, &
                                             n_local_experts, selected_local_ids, outputs)
    integer(int8), intent(in) :: expert_blocks(:)
    real(real32), intent(in) :: activation(:)
    integer, intent(in) :: n_cols, n_rows, n_local_experts
    integer, intent(in) :: selected_local_ids(:)
    real(real32), intent(out) :: outputs(:, :)
    integer :: row_bytes, expert_bytes, slot, expert_id, first, last
    integer(int64) :: expert_bytes_64, local_bytes_64, first_64

    if (n_cols <= 0) error stop 'worker_q4_0_selected_matvec_f32: n_cols must be positive'
    if (n_rows <= 0) error stop 'worker_q4_0_selected_matvec_f32: n_rows must be positive'
    if (n_local_experts <= 0) &
      error stop 'worker_q4_0_selected_matvec_f32: n_local_experts must be positive'
    if (size(activation) < n_cols) &
      error stop 'worker_q4_0_selected_matvec_f32: activation vector too short'
    if (size(outputs, 1) < n_rows) &
      error stop 'worker_q4_0_selected_matvec_f32: output rows too short'
    if (size(outputs, 2) < size(selected_local_ids)) &
      error stop 'worker_q4_0_selected_matvec_f32: output expert slots too short'

    row_bytes = q4_0_row_bytes(n_cols)
    if (row_bytes < 0) &
      error stop 'worker_q4_0_selected_matvec_f32: n_cols must be a multiple of 32'

    expert_bytes_64 = int(row_bytes, int64) * int(n_rows, int64)
    local_bytes_64 = expert_bytes_64 * int(n_local_experts, int64)
    if (expert_bytes_64 > int(huge(1), int64)) &
      error stop 'worker_q4_0_selected_matvec_f32: single expert slice too large'
    if (local_bytes_64 > int(huge(1), int64)) &
      error stop 'worker_q4_0_selected_matvec_f32: local expert buffer too large'
    if (size(expert_blocks, kind=int64) < local_bytes_64) &
      error stop 'worker_q4_0_selected_matvec_f32: not enough expert bytes'

    expert_bytes = int(expert_bytes_64)

    do slot = 1, size(selected_local_ids)
      expert_id = selected_local_ids(slot)
      if (expert_id < 0 .or. expert_id >= n_local_experts) &
        error stop 'worker_q4_0_selected_matvec_f32: selected local expert id out of range'

      ! Local expert IDs are zero-based because they arrive from routing.
      first_64 = int(expert_id, int64) * expert_bytes_64 + 1_int64
      first = int(first_64)
      last = first + expert_bytes - 1
      call q4_0_matvec_f32(expert_blocks(first:last), activation, n_cols, n_rows, &
                           outputs(1:n_rows, slot))
    end do
  end subroutine

end module worker
