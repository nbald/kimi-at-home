program test_gguf_invalid
  use iso_fortran_env, only: int32, int64
  use gguf
  implicit none

  character(len=*), parameter :: PREFIX = '/tmp/kimi-engine-gguf-invalid-'
  integer :: failures = 0

  call expect_invalid('truncated-header', write_truncated_header)
  call expect_invalid('bad-magic', write_bad_magic)
  call expect_invalid('oversized-kv-string', write_oversized_kv_string)
  call expect_invalid('invalid-alignment', write_invalid_alignment)
  call expect_invalid('bad-tensor-rank', write_bad_tensor_rank)
  call expect_invalid('bad-tensor-offset', write_bad_tensor_offset)
  call expect_valid('minimal-valid', write_minimal_valid)

  if (failures /= 0) then
    write(*, '(a,i0)') 'FAIL: malformed GGUF checks failed: ', failures
    stop 1
  end if

  write(*, '(a)') 'PASS: malformed GGUF inputs are rejected'

contains

  subroutine expect_invalid(label, writer)
    character(len=*), intent(in) :: label
    interface
      subroutine writer(path)
        character(len=*), intent(in) :: path
      end subroutine
    end interface
    character(len=256) :: path
    type(gguf_file_t) :: gf

    path = PREFIX // trim(label) // '.gguf'
    call writer(trim(path))
    gf = gguf_load(trim(path))
    if (gf%valid) then
      write(*, '(a,a)') 'FAIL: accepted invalid GGUF: ', trim(label)
      failures = failures + 1
      call gguf_unload(gf)
    end if
    call delete_file(trim(path))
  end subroutine

  subroutine expect_valid(label, writer)
    character(len=*), intent(in) :: label
    interface
      subroutine writer(path)
        character(len=*), intent(in) :: path
      end subroutine
    end interface
    character(len=256) :: path
    type(gguf_file_t) :: gf

    path = PREFIX // trim(label) // '.gguf'
    call writer(trim(path))
    gf = gguf_load(trim(path))
    if (.not. gf%valid) then
      write(*, '(a,a)') 'FAIL: rejected valid GGUF: ', trim(label)
      failures = failures + 1
    else
      if (gf%n_tensors /= 1 .or. gf%n_kv /= 1 .or. gf%data_offset /= 128) then
        write(*, '(a,a)') 'FAIL: parsed minimal GGUF incorrectly: ', trim(label)
        failures = failures + 1
      end if
      call gguf_unload(gf)
    end if
    call delete_file(trim(path))
  end subroutine

  subroutine write_truncated_header(path)
    character(len=*), intent(in) :: path
    integer :: u

    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    call write_bytes(u, 'GGUF')
    call write_i32(u, 3_int32)
    close(u)
  end subroutine

  subroutine write_bad_magic(path)
    character(len=*), intent(in) :: path
    integer :: u

    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    call write_bytes(u, 'NOPE')
    call write_i32(u, 3_int32)
    call write_i64(u, 0_int64)
    call write_i64(u, 0_int64)
    close(u)
  end subroutine

  subroutine write_oversized_kv_string(path)
    character(len=*), intent(in) :: path
    integer :: u

    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    call write_header(u, 0_int64, 1_int64)
    call write_i64(u, 128_int64)
    close(u)
  end subroutine

  subroutine write_invalid_alignment(path)
    character(len=*), intent(in) :: path
    integer :: u

    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    call write_header(u, 0_int64, 1_int64)
    call write_string(u, 'general.alignment')
    call write_i32(u, 4_int32)
    call write_i32(u, 3_int32)
    close(u)
  end subroutine

  subroutine write_bad_tensor_rank(path)
    character(len=*), intent(in) :: path
    integer :: u

    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    call write_header(u, 1_int64, 0_int64)
    call write_string(u, 'bad.rank')
    call write_i32(u, 5_int32)
    close(u)
  end subroutine

  subroutine write_bad_tensor_offset(path)
    character(len=*), intent(in) :: path
    integer :: u

    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    call write_header(u, 1_int64, 0_int64)
    call write_tensor_f32(u, 'bad.offset', 1_int64, 32_int64)
    call pad_to(u, 32_int64)
    call write_i32(u, 0_int32)
    close(u)
  end subroutine

  subroutine write_minimal_valid(path)
    character(len=*), intent(in) :: path
    integer :: u

    open(newunit=u, file=path, access='stream', form='unformatted', status='replace')
    call write_header(u, 1_int64, 1_int64)
    call write_string(u, 'general.alignment')
    call write_i32(u, 4_int32)
    call write_i32(u, 32_int32)
    call write_tensor_f32(u, 'tiny.weight', 1_int64, 0_int64)
    call pad_to(u, 32_int64)
    call write_i32(u, 0_int32)
    close(u)
  end subroutine

  subroutine write_header(u, n_tensors, n_kv)
    integer, intent(in) :: u
    integer(int64), intent(in) :: n_tensors, n_kv

    call write_bytes(u, 'GGUF')
    call write_i32(u, 3_int32)
    call write_i64(u, n_tensors)
    call write_i64(u, n_kv)
  end subroutine

  subroutine write_tensor_f32(u, name, n0, offset)
    integer, intent(in) :: u
    character(len=*), intent(in) :: name
    integer(int64), intent(in) :: n0, offset

    call write_string(u, name)
    call write_i32(u, 1_int32)
    call write_i64(u, n0)
    call write_i32(u, 0_int32)
    call write_i64(u, offset)
  end subroutine

  subroutine write_string(u, s)
    integer, intent(in) :: u
    character(len=*), intent(in) :: s

    call write_i64(u, int(len_trim(s), int64))
    call write_bytes(u, s(1:len_trim(s)))
  end subroutine

  subroutine write_bytes(u, s)
    integer, intent(in) :: u
    character(len=*), intent(in) :: s

    write(u) s
  end subroutine

  subroutine write_i32(u, v)
    integer, intent(in) :: u
    integer(int32), intent(in) :: v

    write(u) v
  end subroutine

  subroutine write_i64(u, v)
    integer, intent(in) :: u
    integer(int64), intent(in) :: v

    write(u) v
  end subroutine

  subroutine pad_to(u, alignment)
    integer, intent(in) :: u
    integer(int64), intent(in) :: alignment
    integer(int64) :: pos, used, pad, i
    character(len=1) :: zero

    zero = achar(0)
    inquire(unit=u, pos=pos)
    used = pos - 1
    pad = modulo(alignment - modulo(used, alignment), alignment)
    do i = 1, pad
      write(u) zero
    end do
  end subroutine

  subroutine delete_file(path)
    character(len=*), intent(in) :: path
    integer :: u, ios

    open(newunit=u, file=path, status='old', iostat=ios)
    if (ios == 0) close(u, status='delete')
  end subroutine

end program test_gguf_invalid
