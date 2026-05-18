program test_fmmap
  use iso_c_binding
  use fmmap
  implicit none

  type(mmap_t) :: mm
  integer :: tick, unit
  character(len=256) :: base, missing_path, empty_path, rw_path
  integer(c_int8_t), pointer :: bytes(:)

  call system_clock(tick)
  write(base,'(a,i0)') '/tmp/kimi_fmmap_test_', tick
  missing_path = trim(base) // '_missing.bin'
  empty_path   = trim(base) // '_empty.bin'
  rw_path      = trim(base) // '_rw.bin'

  call delete_file(empty_path)
  call delete_file(rw_path)

  mm = mmap_open(trim(missing_path))
  call expect(mm%status == mmap_status_open_failed, 'missing file status')
  call expect(mm%err /= 0_c_int, 'missing file errno')
  call expect(mm%len == 0_c_size_t .and. mm%fd < 0, 'missing file closed')

  open(newunit=unit, file=trim(empty_path), status='replace', &
       action='write', access='stream', form='unformatted')
  close(unit)
  mm = mmap_open(trim(empty_path))
  call expect(mm%status == mmap_status_empty, 'empty file status')
  call expect(mm%err == 0_c_int, 'empty file errno')
  call expect(mm%len == 0_c_size_t .and. mm%fd < 0, 'empty file closed')

  mm = mmap_open('/proc/self/stat')
  call expect(mm%status == mmap_status_size_failed, 'lseek failure status')
  call expect(mm%err /= 0_c_int, 'lseek failure errno')
  call expect(mm%len == 0_c_size_t .and. mm%fd < 0, 'lseek failure closed')

  mm = mmap_open_rw(trim(rw_path), 4096_c_size_t)
  call expect(mm%status == mmap_status_ok, 'rw map status')
  call expect(mm%err == 0_c_int, 'rw map errno')
  call expect(mm%len == 4096_c_size_t .and. mm%fd >= 0, 'rw map size/fd')
  call c_f_pointer(mm%ptr, bytes, [4096])
  bytes(1) = 42_c_int8_t
  bytes(4096) = 24_c_int8_t
  call mmap_close(mm)
  call expect(mm%status == mmap_status_ok, 'close resets status')
  call expect(mm%len == 0_c_size_t .and. mm%fd < 0, 'close resets handle')

  mm = mmap_open_populate(trim(rw_path))
  call expect(mm%status == mmap_status_ok, 'populate status')
  call expect(mm%len == 4096_c_size_t, 'populate size')
  call c_f_pointer(mm%ptr, bytes, [4096])
  call expect(bytes(1) == 42_c_int8_t, 'populate first byte')
  call expect(bytes(4096) == 24_c_int8_t, 'populate last byte')
  call mmap_close(mm)

  call delete_file(empty_path)
  call delete_file(rw_path)
  write(*,'(a)') 'PASS'

contains

  subroutine expect(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      write(*,'(a,a)') 'FAIL: ', trim(msg)
      stop 1
    end if
  end subroutine

  subroutine delete_file(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    open(newunit=u, file=trim(path), status='old', iostat=ios)
    if (ios == 0) close(u, status='delete')
  end subroutine

end program test_fmmap
