module utils
  use iso_c_binding
  implicit none
  private
  public :: stdout_line_buffered, get_bindir

  interface
    type(c_ptr) function c_fdopen(fd, mode) bind(C, name='fdopen')
      import :: c_ptr, c_int, c_char
      integer(c_int), value :: fd
      character(c_char), intent(in) :: mode(*)
    end function
    integer(c_int) function c_setvbuf(stream, buf, mode, sz) bind(C, name='setvbuf')
      import :: c_ptr, c_int, c_size_t
      type(c_ptr), value :: stream, buf
      integer(c_int), value :: mode
      integer(c_size_t), value :: sz
    end function
  end interface

contains

  function get_bindir() result(dir)
    character(len=512) :: argv0, dir
    integer :: i
    call get_command_argument(0, argv0)
    i = index(argv0, '/', back=.true.)
    if (i > 0) then
      dir = argv0(1:i)
    else
      dir = './'
    end if
  end function

  subroutine stdout_line_buffered()
    integer(c_int) :: rc
    rc = c_setvbuf(c_fdopen(1_c_int, c_char_'w'//c_null_char), &
         c_null_ptr, 1_c_int, 0_c_size_t)
  end subroutine

end module utils
