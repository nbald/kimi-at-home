module gguf
  use iso_c_binding
  use fmmap
  implicit none
  private

  type, public :: gguf_kv_t
    character(len=:), allocatable :: key
    integer(4) :: vtype = -1
    integer(4) :: val_u32 = 0
    integer(8) :: val_u64 = 0
    real(4)    :: val_f32 = 0.0
    real(8)    :: val_f64 = 0.0d0
    character(len=:), allocatable :: val_str
    integer(4) :: arr_type = -1
    integer(8) :: arr_n = 0
  end type

  type, public :: gguf_tensor_t
    character(len=:), allocatable :: name
    integer(4) :: n_dims = 0
    integer(8) :: dims(4) = 0
    integer(4) :: ttype = 0
    integer(8) :: offset = 0
  end type

  type, public :: gguf_file_t
    type(mmap_t) :: mm
    integer(4)   :: version = 0
    integer(8)   :: n_tensors = 0
    integer(8)   :: n_kv = 0
    integer(8)   :: file_size = 0
    integer(8)   :: data_offset = 0
    type(gguf_kv_t), allocatable :: kvs(:)
    type(gguf_tensor_t), allocatable :: tensors(:)
    logical :: valid = .false.
  end type

  public :: gguf_load, gguf_unload, gguf_find_key, gguf_tensor_ptr

contains

  ! --- byte-level readers from mmap'd buffer ---

  function rd8(base, off) result(v)
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    integer(1) :: v
    integer(1), pointer :: p
    call c_f_pointer(c_ptr_offset(base, off), p)
    v = p
  end function

  function rd16(base, off) result(v)
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    integer(2) :: v
    integer(2), pointer :: p
    call c_f_pointer(c_ptr_offset(base, off), p)
    v = p
  end function

  function rd32(base, off) result(v)
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    integer(4) :: v
    integer(4), pointer :: p
    call c_f_pointer(c_ptr_offset(base, off), p)
    v = p
  end function

  function rd64(base, off) result(v)
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    integer(8) :: v
    integer(8), pointer :: p
    call c_f_pointer(c_ptr_offset(base, off), p)
    v = p
  end function

  function rdf32(base, off) result(v)
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    real(4) :: v
    real(4), pointer :: p
    call c_f_pointer(c_ptr_offset(base, off), p)
    v = p
  end function

  function rdf64(base, off) result(v)
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    real(8) :: v
    real(8), pointer :: p
    call c_f_pointer(c_ptr_offset(base, off), p)
    v = p
  end function

  function rd_str(base, off) result(str)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    character(len=:), allocatable :: str
    integer(8) :: n
    character(kind=c_char), pointer :: cp(:)
    integer :: j

    n = rd64(base, off); off = off + 8
    if (n > 0) then
      call c_f_pointer(c_ptr_offset(base, off), cp, [int(n)])
      allocate(character(len=n) :: str)
      do j = 1, int(n)
        str(j:j) = cp(j)
      end do
      off = off + n
    else
      str = ''
    end if
  end function

  ! --- pointer arithmetic ---

  function c_ptr_offset(base, off) result(p)
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    type(c_ptr) :: p
    integer(c_intptr_t) :: addr
    addr = transfer(base, addr) + int(off, c_intptr_t)
    p = transfer(addr, p)
  end function

  ! --- scalar size for skip ---

  function scalar_sz(t) result(n)
    integer(4), intent(in) :: t
    integer(8) :: n
    select case (t)
    case (0, 1, 7);    n = 1
    case (2, 3);       n = 2
    case (4, 5, 6);    n = 4
    case (10, 11, 12); n = 8
    case default;      n = 0
    end select
  end function

  recursive subroutine skip_val(base, off, vtype)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(4), intent(in) :: vtype
    integer(8) :: slen, n, i
    integer(4) :: et

    select case (vtype)
    case (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12)
      off = off + scalar_sz(vtype)
    case (8)
      slen = rd64(base, off); off = off + 8 + slen
    case (9)
      et = rd32(base, off);   off = off + 4
      n  = rd64(base, off);   off = off + 8
      if (et == 8 .or. et == 9) then
        do i = 1, n
          call skip_val(base, off, et)
        end do
      else
        off = off + n * scalar_sz(et)
      end if
    end select
  end subroutine

  ! --- public API ---

  function gguf_load(path) result(gf)
    character(len=*), intent(in) :: path
    type(gguf_file_t) :: gf
    type(c_ptr) :: b
    integer(8) :: off, i, a
    integer(4) :: nd, j, alignment
    character(kind=c_char), pointer :: magic(:)

    gf%mm = mmap_open(path)
    if (.not. c_associated(gf%mm%ptr)) return

    gf%file_size = int(gf%mm%len, 8)
    if (gf%file_size < 24) then; call mmap_close(gf%mm); return; end if

    b = gf%mm%ptr

    call c_f_pointer(b, magic, [4])
    if (magic(1)/='G' .or. magic(2)/='G' .or. magic(3)/='U' .or. magic(4)/='F') then
      call mmap_close(gf%mm); return
    end if

    off = 4
    gf%version   = rd32(b, off); off = off + 4
    gf%n_tensors = rd64(b, off); off = off + 8
    gf%n_kv      = rd64(b, off); off = off + 8

    ! metadata
    allocate(gf%kvs(gf%n_kv))
    do i = 1, gf%n_kv
      gf%kvs(i)%key = rd_str(b, off)
      gf%kvs(i)%vtype = rd32(b, off); off = off + 4
      call read_kv_val(b, off, gf%kvs(i))
    end do

    ! tensor directory
    allocate(gf%tensors(gf%n_tensors))
    do i = 1, gf%n_tensors
      gf%tensors(i)%name = rd_str(b, off)
      nd = rd32(b, off); off = off + 4
      gf%tensors(i)%n_dims = nd
      gf%tensors(i)%dims = 0
      do j = 1, min(nd, 4)
        gf%tensors(i)%dims(j) = rd64(b, off); off = off + 8
      end do
      if (nd > 4) off = off + int(nd - 4, 8) * 8
      gf%tensors(i)%ttype  = rd32(b, off); off = off + 4
      gf%tensors(i)%offset = rd64(b, off); off = off + 8
    end do

    ! data section alignment
    alignment = 32
    do i = 1, gf%n_kv
      if (gf%kvs(i)%key == 'general.alignment' .and. gf%kvs(i)%vtype == 4) &
        alignment = gf%kvs(i)%val_u32
    end do
    a = int(alignment, 8)
    gf%data_offset = ((off + a - 1) / a) * a

    gf%valid = .true.
  end function

  subroutine gguf_unload(gf)
    type(gguf_file_t), intent(inout) :: gf
    call mmap_close(gf%mm)
    if (allocated(gf%kvs))     deallocate(gf%kvs)
    if (allocated(gf%tensors)) deallocate(gf%tensors)
    gf%valid = .false.
  end subroutine

  function gguf_find_key(gf, key) result(idx)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: key
    integer :: idx
    integer(8) :: i
    idx = 0
    do i = 1, gf%n_kv
      if (gf%kvs(i)%key == key) then
        idx = int(i); return
      end if
    end do
  end function

  function gguf_tensor_ptr(gf, i) result(p)
    type(gguf_file_t), intent(in) :: gf
    integer(8), intent(in) :: i
    type(c_ptr) :: p
    p = c_ptr_offset(gf%mm%ptr, gf%data_offset + gf%tensors(i)%offset)
  end function

  ! --- internal: read kv value ---

  subroutine read_kv_val(base, off, kv)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    type(gguf_kv_t), intent(inout) :: kv

    select case (kv%vtype)
    case (0, 1, 7)
      kv%val_u32 = int(rd8(base, off), 4);  off = off + 1
    case (2, 3)
      kv%val_u32 = int(rd16(base, off), 4); off = off + 2
    case (4, 5)
      kv%val_u32 = rd32(base, off); off = off + 4
    case (6)
      kv%val_f32 = rdf32(base, off); off = off + 4
    case (8)
      kv%val_str = rd_str(base, off)
    case (9)
      kv%arr_type = rd32(base, off); off = off + 4
      kv%arr_n    = rd64(base, off); off = off + 8
      call skip_arr_data(base, off, kv%arr_type, kv%arr_n)
    case (10, 11)
      kv%val_u64 = rd64(base, off); off = off + 8
    case (12)
      kv%val_f64 = rdf64(base, off); off = off + 8
    end select
  end subroutine

  recursive subroutine skip_arr_data(base, off, etype, n)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(4), intent(in) :: etype
    integer(8), intent(in) :: n
    integer(8) :: i, slen
    integer(4) :: st
    integer(8) :: sn

    select case (etype)
    case (0, 1, 7);    off = off + n
    case (2, 3);       off = off + n * 2
    case (4, 5, 6);    off = off + n * 4
    case (10, 11, 12); off = off + n * 8
    case (8)
      do i = 1, n
        slen = rd64(base, off); off = off + 8 + slen
      end do
    case (9)
      do i = 1, n
        st = rd32(base, off); off = off + 4
        sn = rd64(base, off); off = off + 8
        call skip_arr_data(base, off, st, sn)
      end do
    end select
  end subroutine

end module gguf
