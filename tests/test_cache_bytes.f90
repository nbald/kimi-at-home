program test_cache_bytes
  use iso_c_binding, only: c_loc, c_f_pointer
  use iso_fortran_env, only: int8, int64, real32
  use cache_bytes, only: cache_copy_bytes, cache_copy_real32_bytes
  implicit none

  integer(int8), target :: raw(5)
  real(real32), target :: values(2)
  integer(int8), pointer :: expected_f32(:)
  integer(int8) :: dst(32)
  integer(int64) :: offset

  raw = [1_int8, -2_int8, 3_int8, 4_int8, 5_int8]
  values = [1.0_real32, -2.5_real32]
  dst = 0_int8
  offset = 0_int64

  call cache_copy_bytes(dst, offset, c_loc(raw(1)), 5_int64, 'raw fixture')
  call expect(offset == 5_int64, 'raw copy advances offset')
  call expect(all(dst(1:5) == raw), 'raw copy preserves bytes')

  call c_f_pointer(c_loc(values(1)), expected_f32, [8])
  call cache_copy_real32_bytes(dst, offset, c_loc(values(1)), 2_int64, 'f32 fixture')
  call expect(offset == 13_int64, 'f32 copy advances by byte size')
  call expect(all(dst(6:13) == expected_f32), 'f32 copy preserves host bit pattern')

  call cache_copy_bytes(dst, offset, c_loc(raw(1)), 0_int64, 'empty section')
  call expect(offset == 13_int64, 'zero-byte copy leaves offset unchanged')

  write(*,'(a)') 'PASS test_cache_bytes'

contains

  subroutine expect(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg

    if (.not. cond) then
      write(*,'(a,a)') 'FAIL: ', trim(msg)
      error stop 1
    end if
  end subroutine

end program test_cache_bytes
