module fmmap
  use iso_c_binding
  use iso_fortran_env, only: error_unit
  implicit none
  private

  public :: mmap_open, mmap_open_rw, mmap_open_populate, mmap_close, mmap_dontneed
  public :: mmap_status_ok, mmap_status_open_failed, mmap_status_empty
  public :: mmap_status_size_failed, mmap_status_truncate_failed
  public :: mmap_status_map_failed, mmap_status_invalid_size

  type, public :: mmap_t
    type(c_ptr)       :: ptr  = c_null_ptr
    integer(c_size_t) :: len  = 0
    integer(c_int)    :: fd   = -1
    integer           :: status = 0
    integer(c_int)    :: err  = 0
  end type

  integer, parameter :: mmap_status_ok              = 0
  integer, parameter :: mmap_status_open_failed     = 1
  integer, parameter :: mmap_status_empty           = 2
  integer, parameter :: mmap_status_size_failed     = 3
  integer, parameter :: mmap_status_truncate_failed = 4
  integer, parameter :: mmap_status_map_failed      = 5
  integer, parameter :: mmap_status_invalid_size    = 6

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

    type(c_ptr) function c_errno_location() bind(C, name='__errno_location')
      import :: c_ptr
    end function

    subroutine c_perror(prefix) bind(C, name='perror')
      import :: c_char
      character(c_char), intent(in) :: prefix(*)
    end subroutine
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
    if (fd < 0) then
      call mmap_fail(m, mmap_status_open_failed, errno_get(), 'open', path)
      return
    end if

    fsize = file_size_fd(fd, m%err, path)
    if (m%err /= 0_c_int) then
      m%status = mmap_status_size_failed
      fd = c_close(fd)
      return
    end if
    if (fsize == 0_c_size_t) then
      m%status = mmap_status_empty
      fd = c_close(fd); return
    end if

    p = c_mmap(c_null_ptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0_c_long)
    if (is_map_failed(p)) then
      call mmap_fail(m, mmap_status_map_failed, errno_get(), 'mmap', path)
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

    if (size == 0_c_size_t) then
      call mmap_fail(m, mmap_status_invalid_size, 0_c_int, 'mmap_open_rw size=0', path)
      return
    end if
    if (size > int(huge(0_c_long), c_size_t)) then
      call mmap_fail(m, mmap_status_invalid_size, 0_c_int, 'mmap_open_rw size too large', path)
      return
    end if

    fd = c_open3(trim(path) // c_null_char, ior(ior(O_RDWR, O_CREAT), O_TRUNC), 420)
    if (fd < 0) then
      call mmap_fail(m, mmap_status_open_failed, errno_get(), 'open', path)
      return
    end if

    rc = c_ftruncate(fd, int(size, c_long))
    if (rc /= 0) then
      call mmap_fail(m, mmap_status_truncate_failed, errno_get(), 'ftruncate', path)
      rc = c_close(fd); return
    end if

    p = c_mmap(c_null_ptr, size, ior(PROT_READ, PROT_WRITE), MAP_SHARED, fd, 0_c_long)
    if (is_map_failed(p)) then
      call mmap_fail(m, mmap_status_map_failed, errno_get(), 'mmap', path)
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
    if (fd < 0) then
      call mmap_fail(m, mmap_status_open_failed, errno_get(), 'open', path)
      return
    end if

    fsize = file_size_fd(fd, m%err, path)
    if (m%err /= 0_c_int) then
      m%status = mmap_status_size_failed
      fd = c_close(fd)
      return
    end if
    if (fsize == 0_c_size_t) then
      m%status = mmap_status_empty
      fd = c_close(fd); return
    end if

    p = c_mmap(c_null_ptr, fsize, PROT_READ, ior(MAP_PRIVATE, MAP_POPULATE), fd, 0_c_long)
    if (is_map_failed(p)) then
      call mmap_fail(m, mmap_status_map_failed, errno_get(), 'mmap', path)
      fd = c_close(fd); return
    end if

    m%ptr = p
    m%len = fsize
    m%fd  = fd
  end function

  subroutine mmap_close(m)
    type(mmap_t), intent(inout) :: m
    integer(c_int) :: rc
    if (is_valid_mmap_ptr(m%ptr)) rc = c_munmap(m%ptr, m%len)
    if (m%fd >= 0) rc = c_close(m%fd)
    m%ptr = c_null_ptr
    m%len = 0
    m%fd  = -1
    m%status = mmap_status_ok
    m%err = 0_c_int
  end subroutine

  function file_size_fd(fd, err, path) result(sz)
    integer(c_int), intent(in) :: fd
    integer(c_int), intent(out) :: err
    character(len=*), intent(in) :: path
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

    integer(c_int), parameter :: SEEK_SET = 0, SEEK_CUR = 1, SEEK_END = 2

    sz = 0_c_size_t
    err = 0_c_int
    cur     = c_lseek(fd, 0_c_long, SEEK_CUR)
    if (cur < 0_c_long) then
      err = errno_get()
      call report_errno('lseek(SEEK_CUR)', path, err)
      return
    end if

    end_pos = c_lseek(fd, 0_c_long, SEEK_END)
    if (end_pos < 0_c_long) then
      err = errno_get()
      call report_errno('lseek(SEEK_END)', path, err)
      return
    end if

    if (c_lseek(fd, cur, SEEK_SET) < 0_c_long) then
      err = errno_get()
      call report_errno('lseek(SEEK_SET)', path, err)
      return
    end if

    sz = int(end_pos, c_size_t)
  end function

  subroutine mmap_dontneed(ptr, nbytes)
    type(c_ptr), intent(in) :: ptr
    integer(c_size_t), intent(in) :: nbytes
    integer(c_int) :: rc
    rc = c_madvise(ptr, nbytes, MADV_DONTNEED)
  end subroutine

  logical function is_map_failed(ptr)
    type(c_ptr), intent(in) :: ptr
    integer(c_intptr_t) :: addr
    if (.not. c_associated(ptr)) then
      is_map_failed = .true.
      return
    end if
    addr = transfer(ptr, addr)
    is_map_failed = (addr == -1_c_intptr_t)
  end function

  logical function is_valid_mmap_ptr(ptr)
    type(c_ptr), intent(in) :: ptr
    is_valid_mmap_ptr = c_associated(ptr) .and. .not. is_map_failed(ptr)
  end function

  integer(c_int) function errno_get() result(err)
    type(c_ptr) :: p
    integer(c_int), pointer :: errno_ptr
    p = c_errno_location()
    if (.not. c_associated(p)) then
      err = 0_c_int
      return
    end if
    call c_f_pointer(p, errno_ptr)
    err = errno_ptr
  end function

  subroutine errno_set(err)
    integer(c_int), intent(in) :: err
    type(c_ptr) :: p
    integer(c_int), pointer :: errno_ptr
    p = c_errno_location()
    if (.not. c_associated(p)) return
    call c_f_pointer(p, errno_ptr)
    errno_ptr = err
  end subroutine

  subroutine mmap_fail(m, status, err, where, path)
    type(mmap_t), intent(inout) :: m
    integer, intent(in) :: status
    integer(c_int), intent(in) :: err
    character(len=*), intent(in) :: where, path
    m%status = status
    m%err = err
    call report_errno(where, path, err)
  end subroutine

  subroutine report_errno(where, path, err)
    character(len=*), intent(in) :: where, path
    integer(c_int), intent(in) :: err
    character(kind=c_char, len=:), allocatable :: prefix

    if (err == 0_c_int) then
      write(error_unit,'(a,a,a,a)') 'fmmap: ', trim(where), ' failed for ', trim(path)
      return
    end if

    write(error_unit,'(a,a,a,a,a,i0,a)') &
      'fmmap: ', trim(where), ' failed for ', trim(path), ' (errno=', err, ')'
    prefix = 'fmmap' // c_null_char
    call errno_set(err)
    call c_perror(prefix)
  end subroutine

end module fmmap
