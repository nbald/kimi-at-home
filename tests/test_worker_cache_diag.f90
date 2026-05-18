program test_worker_cache_diag
  use iso_c_binding, only: c_int
  use fmmap, only: mmap_status_open_failed, mmap_status_empty, &
       mmap_status_size_failed, mmap_status_truncate_failed, &
       mmap_status_map_failed, mmap_status_invalid_size
  use worker, only: worker_cache_failure_reason, worker_cache_mmap_status_name
  implicit none

  integer(c_int), parameter :: ENOENT = 2_c_int

  call expect_reason(mmap_status_open_failed, ENOENT, 'missing cache file')
  call expect_reason(mmap_status_open_failed, 13_c_int, 'cache open failed')
  call expect_reason(mmap_status_empty, 0_c_int, 'zero-sized cache file')
  call expect_reason(mmap_status_size_failed, 0_c_int, 'cache size query failed')
  call expect_reason(mmap_status_truncate_failed, 0_c_int, 'cache truncate failed')
  call expect_reason(mmap_status_map_failed, 0_c_int, 'cache mapping failed')
  call expect_reason(mmap_status_invalid_size, 0_c_int, 'invalid cache size')

  call expect_status(mmap_status_open_failed, 'open_failed')
  call expect_status(mmap_status_empty, 'empty')
  call expect_status(mmap_status_map_failed, 'map_failed')
  call expect_status(999, 'unknown:999')

  write(*,'(a)') 'PASS test_worker_cache_diag'

contains

  subroutine expect_reason(status, err, expected)
    integer, intent(in) :: status
    integer(c_int), intent(in) :: err
    character(*), intent(in) :: expected
    character(len=48) :: got

    got = worker_cache_failure_reason(status, err)
    if (trim(got) /= expected) then
      write(*,'(a,a,a,a)') 'FAIL reason: got="', trim(got), &
           '" expected="', expected, '"'
      error stop
    end if
  end subroutine

  subroutine expect_status(status, expected)
    integer, intent(in) :: status
    character(*), intent(in) :: expected
    character(len=32) :: got

    got = worker_cache_mmap_status_name(status)
    if (trim(got) /= expected) then
      write(*,'(a,a,a,a)') 'FAIL status: got="', trim(got), &
           '" expected="', expected, '"'
      error stop
    end if
  end subroutine

end program
