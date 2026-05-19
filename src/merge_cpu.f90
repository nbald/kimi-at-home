module merge_cpu
  use iso_fortran_env, only: real32
  implicit none
  private
  public :: merge_worker_responses
contains
  subroutine merge_worker_responses(merged, resp_out, n_elem, n_workers)
    real(real32), intent(out) :: merged(*)
    real(real32), intent(in) :: resp_out(*)
    integer, intent(in) :: n_elem, n_workers
    integer :: w, i
    real(real32) :: s

    !$omp parallel do schedule(static) private(i, w, s)
    do i = 1, n_elem
      s = resp_out(i)
      do w = 1, n_workers - 1
        s = s + resp_out(w * n_elem + i)
      end do
      merged(i) = s
    end do
    !$omp end parallel do
  end subroutine
end module
