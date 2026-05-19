module cache_bytes
  use iso_c_binding, only: c_ptr, c_associated, c_f_pointer
  use iso_fortran_env, only: error_unit, int8, int64, real32
  implicit none
  private

  public :: cache_copy_bytes
  public :: cache_copy_real32_bytes

  integer(int64), parameter :: REAL32_BYTES = int(storage_size(0.0_real32) / 8, int64)

contains

  subroutine cache_copy_bytes(dst, offset, src_cp, nbytes, label)
    integer(int8), intent(inout) :: dst(:)
    integer(int64), intent(inout) :: offset
    type(c_ptr), intent(in) :: src_cp
    integer(int64), intent(in) :: nbytes
    character(len=*), intent(in) :: label

    integer(int8), pointer :: src(:)
    integer(int64) :: dst_len
    integer :: nshape

    dst_len = size(dst, kind=int64)
    call validate_copy_bounds(offset, nbytes, dst_len, label)
    if (nbytes == 0_int64) return

    if (.not. c_associated(src_cp)) then
      write(error_unit,'(a,a)') 'cache_copy_bytes: null source pointer for ', trim(label)
      error stop 1
    end if
    if (nbytes > int(huge(nshape), int64)) then
      write(error_unit,'(a,a)') 'cache_copy_bytes: source section too large for Fortran shape: ', trim(label)
      write(error_unit,'(a,i0)') '  bytes: ', nbytes
      error stop 1
    end if

    nshape = int(nbytes)
    call c_f_pointer(src_cp, src, [nshape])
    dst(offset + 1_int64 : offset + nbytes) = src(1:nshape)
    offset = offset + nbytes
  end subroutine

  subroutine cache_copy_real32_bytes(dst, offset, src_cp, nvalues, label)
    integer(int8), intent(inout) :: dst(:)
    integer(int64), intent(inout) :: offset
    type(c_ptr), intent(in) :: src_cp
    integer(int64), intent(in) :: nvalues
    character(len=*), intent(in) :: label

    integer(int64) :: nbytes, max_values

    if (REAL32_BYTES /= 4_int64) then
      write(error_unit,'(a,i0)') 'cache_copy_real32_bytes: real32 storage bytes=', REAL32_BYTES
      write(error_unit,'(a)') '  engine cache F32 sections require 4-byte IEEE real32 storage'
      error stop 1
    end if
    if (nvalues < 0_int64) then
      write(error_unit,'(a,a)') 'cache_copy_real32_bytes: negative value count for ', trim(label)
      write(error_unit,'(a,i0)') '  values: ', nvalues
      error stop 1
    end if
    max_values = huge(max_values)
    max_values = max_values / REAL32_BYTES
    if (nvalues > max_values) then
      write(error_unit,'(a,a)') 'cache_copy_real32_bytes: byte count overflow for ', trim(label)
      write(error_unit,'(a,i0)') '  values: ', nvalues
      error stop 1
    end if

    ! Engine caches are host-local byte images: producer and consumer run on
    ! the same ABI/endian, so this intentionally preserves the GGUF F32 bits.
    nbytes = nvalues * REAL32_BYTES
    call cache_copy_bytes(dst, offset, src_cp, nbytes, label)
  end subroutine

  subroutine validate_copy_bounds(offset, nbytes, dst_len, label)
    integer(int64), intent(in) :: offset, nbytes, dst_len
    character(len=*), intent(in) :: label

    if (offset < 0_int64) then
      write(error_unit,'(a,a)') 'cache_copy_bytes: negative destination offset for ', trim(label)
      write(error_unit,'(a,i0)') '  offset: ', offset
      error stop 1
    end if
    if (nbytes < 0_int64) then
      write(error_unit,'(a,a)') 'cache_copy_bytes: negative byte count for ', trim(label)
      write(error_unit,'(a,i0)') '  bytes: ', nbytes
      error stop 1
    end if
    if (offset > dst_len .or. nbytes > dst_len - offset) then
      write(error_unit,'(a,a)') 'cache_copy_bytes: destination range exceeds payload for ', trim(label)
      write(error_unit,'(a,i0,a,i0,a,i0)') '  offset=', offset, ' bytes=', nbytes, &
           ' payload=', dst_len
      error stop 1
    end if
  end subroutine

end module cache_bytes
