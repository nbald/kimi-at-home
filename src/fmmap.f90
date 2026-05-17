module fmmap
  use iso_c_binding
  implicit none
  private

  public :: mmap_open, mmap_open_rw, mmap_open_populate, mmap_close, mmap_dontneed

  type, public :: mmap_t
    type(c_ptr)       :: ptr  = c_null_ptr
    integer(c_size_t) :: len  = 0
    integer(c_int)    :: fd   = -1
  end type

  interface
    type(c_ptr) function c_mmap(addr, len, prot, flags, fd, offset) &
        bind(C, name='mmap')
      import :: c_ptr, c_size_t, c_int, c_long
      type(c_ptr),       value :: addr
      integer(c_size_t), value :: len
      integer(c_int),    value :: prot
      integer(c_int),    value :: flags
      integer(c_int),    value :: fd
      integer(c_long),   value :: offset
    end function

    integer(c_int) function c_munmap(addr, len) bind(C, name='munmap')
      import :: c_ptr, c_size_t, c_int
      type(c_ptr),       value :: addr
      integer(c_size_t), value :: len
    end function

    integer(c_int) function c_open(path, flags) bind(C, name='open')
      import :: c_int, c_char
      character(c_char), intent(in) :: path(*)
      integer(c_int),    value      :: flags
    end function

    integer(c_int) function c_open3(path, flags, mode) bind(C, name='open')
      import :: c_int, c_char
      character(c_char), intent(in) :: path(*)
      integer(c_int),    value      :: flags
      integer(c_int),    value      :: mode
    end function

    integer(c_int) function c_close(fd) bind(C, name='close')
      import :: c_int
      integer(c_int), value :: fd
    end function

    integer(c_int) function c_fstat(fd, buf) bind(C, name='fstat')
      import :: c_int, c_ptr
      integer(c_int), value :: fd
      type(c_ptr),    value :: buf
    end function
  end interface

  integer(c_int), parameter :: O_RDONLY   = 0
  integer(c_int), parameter :: O_RDWR     = 2
  integer(c_int), parameter :: O_CREAT    = 64
  integer(c_int), parameter :: O_TRUNC    = 512
  integer(c_int), parameter :: PROT_READ  = 1
  integer(c_int), parameter :: PROT_WRITE = 2
  integer(c_int), parameter :: MAP_SHARED  = 1
  integer(c_int), parameter :: MAP_PRIVATE = 2
  integer(c_int), parameter :: MAP_POPULATE = 32768  ! 0x8000
  integer(c_int), parameter :: MADV_DONTNEED = 4

  interface
    integer(c_int) function c_ftruncate(fd, length) bind(C, name='ftruncate')
      import :: c_int, c_long
      integer(c_int), value :: fd
      integer(c_long), value :: length
    end function
    integer(c_int) function c_madvise(addr, len, advice) bind(C, name='madvise')
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), value :: addr
      integer(c_size_t), value :: len
      integer(c_int), value :: advice
    end function
  end interface

contains

  function mmap_open(path) result(m)
    character(len=*), intent(in) :: path
    type(mmap_t) :: m
    integer(c_int) :: fd
    integer(c_size_t) :: fsize
    type(c_ptr) :: p

    fd = c_open(trim(path) // c_null_char, O_RDONLY)
    if (fd < 0) return

    fsize = file_size_fd(fd)
    if (fsize == 0_c_size_t) then
      fd = c_close(fd); return
    end if

    p = c_mmap(c_null_ptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0_c_long)
    if (.not. c_associated(p)) then
      fd = c_close(fd); return
    end if

    m%ptr = p
    m%len = fsize
    m%fd  = fd
  end function

  function mmap_open_rw(path, size) result(m)
    character(len=*), intent(in) :: path
    integer(c_size_t), intent(in) :: size
    type(mmap_t) :: m
    integer(c_int) :: fd, rc
    type(c_ptr) :: p

    fd = c_open3(trim(path) // c_null_char, ior(ior(O_RDWR, O_CREAT), O_TRUNC), 420)
    if (fd < 0) return

    rc = c_ftruncate(fd, int(size, c_long))
    if (rc /= 0) then
      rc = c_close(fd); return
    end if

    p = c_mmap(c_null_ptr, size, ior(PROT_READ, PROT_WRITE), MAP_SHARED, fd, 0_c_long)
    if (.not. c_associated(p)) then
      rc = c_close(fd); return
    end if

    m%ptr = p
    m%len = size
    m%fd  = fd
  end function

  function mmap_open_populate(path) result(m)
    character(len=*), intent(in) :: path
    type(mmap_t) :: m
    integer(c_int) :: fd
    integer(c_size_t) :: fsize
    type(c_ptr) :: p

    fd = c_open(trim(path) // c_null_char, O_RDONLY)
    if (fd < 0) return

    fsize = file_size_fd(fd)
    if (fsize == 0_c_size_t) then
      fd = c_close(fd); return
    end if

    p = c_mmap(c_null_ptr, fsize, PROT_READ, ior(MAP_PRIVATE, MAP_POPULATE), fd, 0_c_long)
    if (.not. c_associated(p)) then
      fd = c_close(fd); return
    end if

    m%ptr = p
    m%len = fsize
    m%fd  = fd
  end function

  subroutine mmap_close(m)
    type(mmap_t), intent(inout) :: m
    integer(c_int) :: rc
    if (c_associated(m%ptr)) rc = c_munmap(m%ptr, m%len)
    if (m%fd >= 0) rc = c_close(m%fd)
    m%ptr = c_null_ptr
    m%len = 0
    m%fd  = -1
  end subroutine

  function file_size_fd(fd) result(sz)
    integer(c_int), intent(in) :: fd
    integer(c_size_t) :: sz
    integer(c_long) :: cur, end_pos

    interface
      integer(c_long) function c_lseek(fd, offset, whence) &
          bind(C, name='lseek')
        import :: c_int, c_long
        integer(c_int),  value :: fd
        integer(c_long), value :: offset
        integer(c_int),  value :: whence
      end function
    end interface

    integer(c_int), parameter :: SEEK_CUR = 1, SEEK_END = 2

    cur     = c_lseek(fd, 0_c_long, SEEK_CUR)
    end_pos = c_lseek(fd, 0_c_long, SEEK_END)
    cur     = c_lseek(fd, cur,      0)  ! SEEK_SET = 0
    sz      = int(end_pos, c_size_t)
  end function

  subroutine mmap_dontneed(ptr, nbytes)
    type(c_ptr), intent(in) :: ptr
    integer(c_size_t), intent(in) :: nbytes
    integer(c_int) :: rc
    rc = c_madvise(ptr, nbytes, MADV_DONTNEED)
  end subroutine

end module fmmap
