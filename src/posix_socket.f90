module posix_socket
  use iso_c_binding
  use iso_fortran_env, only: error_unit
  implicit none
  private

  public :: socket_listen, socket_accept, socket_read, socket_read_full
  public :: socket_write, socket_write_str, socket_close

  interface
    integer(c_int) function c_socket(domain, stype, protocol) &
        bind(C, name='socket')
      import :: c_int
      integer(c_int), value :: domain, stype, protocol
    end function

    integer(c_int) function c_bind(fd, addr, addrlen) &
        bind(C, name='bind')
      import :: c_int, c_ptr
      integer(c_int), value :: fd
      type(c_ptr), value :: addr
      integer(c_int), value :: addrlen
    end function

    integer(c_int) function c_listen(fd, backlog) &
        bind(C, name='listen')
      import :: c_int
      integer(c_int), value :: fd, backlog
    end function

    integer(c_int) function c_accept(fd, addr, addrlen) &
        bind(C, name='accept')
      import :: c_int, c_ptr
      integer(c_int), value :: fd
      type(c_ptr), value :: addr, addrlen
    end function

    integer(c_long) function c_read(fd, buf, count) &
        bind(C, name='read')
      import :: c_int, c_long, c_ptr
      integer(c_int), value :: fd
      type(c_ptr), value :: buf
      integer(c_long), value :: count
    end function

    integer(c_long) function c_write(fd, buf, count) &
        bind(C, name='write')
      import :: c_int, c_long, c_ptr
      integer(c_int), value :: fd
      type(c_ptr), value :: buf
      integer(c_long), value :: count
    end function

    integer(c_int) function c_close(fd) bind(C, name='close')
      import :: c_int
      integer(c_int), value :: fd
    end function

    integer(c_int) function c_setsockopt(fd, level, optname, optval, optlen) &
        bind(C, name='setsockopt')
      import :: c_int, c_ptr
      integer(c_int), value :: fd, level, optname
      type(c_ptr), value :: optval
      integer(c_int), value :: optlen
    end function

    integer(c_short) function c_htons(hostshort) bind(C, name='htons')
      import :: c_short
      integer(c_short), value :: hostshort
    end function

    type(c_ptr) function c_errno_location() bind(C, name='__errno_location')
      import :: c_ptr
    end function

    subroutine c_perror(prefix) bind(C, name='perror')
      import :: c_char
      character(c_char), intent(in) :: prefix(*)
    end subroutine

    integer(c_int) function c_memset(ptr, val, n) bind(C, name='memset')
      import :: c_int, c_ptr, c_size_t
      type(c_ptr), value :: ptr
      integer(c_int), value :: val
      integer(c_size_t), value :: n
    end function
  end interface

  integer(c_int), parameter :: AF_INET     = 2
  integer(c_int), parameter :: SOCK_STREAM = 1
  integer(c_int), parameter :: SOL_SOCKET  = 1
  integer(c_int), parameter :: SO_REUSEADDR = 2
  integer(c_int), parameter :: IPPROTO_TCP = 6

  ! struct sockaddr_in (Linux x86_64, 16 bytes)
  type, bind(C) :: sockaddr_in_t
    integer(c_short) :: sin_family
    integer(c_short) :: sin_port
    integer(c_int)   :: sin_addr    ! INADDR_ANY = 0
    character(c_char) :: sin_zero(8)
  end type

  integer, parameter :: READ_BUF_SIZE = 65536

contains

  function socket_listen(port) result(fd)
    integer, intent(in) :: port
    integer(c_int) :: fd
    type(sockaddr_in_t), target :: addr
    integer(c_int), target :: optval
    integer(c_int) :: rc

    fd = c_socket(AF_INET, SOCK_STREAM, 0)
    if (fd < 0) then
      call c_perror('socket' // c_null_char)
      return
    end if

    optval = 1
    rc = c_setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, c_loc(optval), 4_c_int)

    addr%sin_family = int(AF_INET, c_short)
    addr%sin_port   = c_htons(int(port, c_short))
    addr%sin_addr   = 0  ! INADDR_ANY
    addr%sin_zero   = c_null_char

    rc = c_bind(fd, c_loc(addr), int(16, c_int))
    if (rc < 0) then
      call c_perror('bind' // c_null_char)
      rc = c_close(fd); fd = -1; return
    end if

    rc = c_listen(fd, 16_c_int)
    if (rc < 0) then
      call c_perror('listen' // c_null_char)
      rc = c_close(fd); fd = -1; return
    end if
  end function

  function socket_accept(listen_fd) result(fd)
    integer(c_int), intent(in) :: listen_fd
    integer(c_int) :: fd
    fd = c_accept(listen_fd, c_null_ptr, c_null_ptr)
  end function

  function socket_read(fd, buf, maxlen) result(n)
    integer(c_int), intent(in) :: fd
    character(len=1), target, intent(out) :: buf(*)
    integer, intent(in) :: maxlen
    integer :: n
    integer(c_long) :: nr
    nr = c_read(fd, c_loc(buf(1)), int(maxlen, c_long))
    n = int(nr)
  end function

  subroutine socket_read_full(fd, buf, maxlen, total)
    integer(c_int), intent(in) :: fd
    character(len=1), target, intent(out) :: buf(*)
    integer, intent(in) :: maxlen
    integer, intent(out) :: total
    integer(c_long) :: nr
    integer :: hdr_end, cl, i, body_have, body_need
    character(len=16) :: cl_str

    total = 0
    ! First read: get headers + possibly partial body
    nr = c_read(fd, c_loc(buf(1)), int(maxlen, c_long))
    if (nr <= 0) return
    total = int(nr)

    ! Find \r\n\r\n (end of headers)
    hdr_end = 0
    do i = 1, total - 3
      if (buf(i) == char(13) .and. buf(i+1) == char(10) .and. &
          buf(i+2) == char(13) .and. buf(i+3) == char(10)) then
        hdr_end = i + 3
        exit
      end if
    end do
    if (hdr_end == 0) return  ! no complete headers yet

    ! Find Content-Length in headers
    cl = find_content_length(buf, hdr_end)
    if (cl <= 0) return  ! no body expected or GET

    body_have = total - hdr_end
    body_need = cl - body_have

    ! Read remaining body bytes
    do while (body_need > 0 .and. total < maxlen)
      nr = c_read(fd, c_loc(buf(total + 1)), &
                  int(min(body_need, maxlen - total), c_long))
      if (nr <= 0) exit
      total = total + int(nr)
      body_need = body_need - int(nr)
    end do
  end subroutine

  function find_content_length(buf, hdr_end) result(cl)
    character(len=1), intent(in) :: buf(*)
    integer, intent(in) :: hdr_end
    integer :: cl
    integer :: i, j
    character(len=16) :: needle
    character(len=16) :: val_str
    character(len=1) :: ch

    cl = 0
    needle = 'content-length:'

    ! Scan for "content-length:" (case-insensitive) in header bytes
    do i = 1, hdr_end - 15
      if (to_lower_ch(buf(i))     == 'c' .and. &
          to_lower_ch(buf(i+1))   == 'o' .and. &
          to_lower_ch(buf(i+2))   == 'n' .and. &
          to_lower_ch(buf(i+3))   == 't' .and. &
          to_lower_ch(buf(i+4))   == 'e' .and. &
          to_lower_ch(buf(i+5))   == 'n' .and. &
          to_lower_ch(buf(i+6))   == 't' .and. &
          to_lower_ch(buf(i+7))   == '-' .and. &
          to_lower_ch(buf(i+8))   == 'l' .and. &
          to_lower_ch(buf(i+9))   == 'e' .and. &
          to_lower_ch(buf(i+10))  == 'n' .and. &
          to_lower_ch(buf(i+11))  == 'g' .and. &
          to_lower_ch(buf(i+12))  == 't' .and. &
          to_lower_ch(buf(i+13))  == 'h' .and. &
          buf(i+14) == ':') then
        ! Found it. Extract digits after optional space.
        j = i + 15
        if (j <= hdr_end .and. buf(j) == ' ') j = j + 1
        val_str = ''
        do while (j <= hdr_end .and. buf(j) /= char(13) .and. buf(j) /= char(10))
          val_str(j - i - 14:j - i - 14) = buf(j)
          j = j + 1
        end do
        read(val_str, *, err=99) cl
99      return
      end if
    end do
  end function

  pure function to_lower_ch(ch) result(lc)
    character(len=1), intent(in) :: ch
    character(len=1) :: lc
    integer :: ic
    ic = ichar(ch)
    if (ic >= ichar('A') .and. ic <= ichar('Z')) then
      lc = char(ic + 32)
    else
      lc = ch
    end if
  end function

  subroutine socket_write_all(fd, buf, nbytes)
    integer(c_int), intent(in) :: fd
    character(len=1), target, intent(in) :: buf(*)
    integer, intent(in) :: nbytes
    integer(c_long) :: nw, off, remain
    off = 0
    remain = int(nbytes, c_long)
    do while (remain > 0)
      nw = c_write(fd, c_loc(buf(int(off) + 1)), remain)
      if (nw <= 0) exit
      off = off + nw
      remain = remain - nw
    end do
  end subroutine

  subroutine socket_write(fd, str)
    integer(c_int), intent(in) :: fd
    character(len=*), target, intent(in) :: str
    integer :: n
    integer(c_long) :: nw

    n = len(str)
    if (n == 0) return
    nw = c_write(fd, c_loc(str), int(n, c_long))
  end subroutine

  subroutine socket_write_str(fd, str)
    integer(c_int), intent(in) :: fd
    character(len=*), intent(in) :: str
    call socket_write(fd, str)
  end subroutine

  subroutine socket_close(fd)
    integer(c_int), intent(in) :: fd
    integer(c_int) :: rc
    rc = c_close(fd)
  end subroutine

end module posix_socket
