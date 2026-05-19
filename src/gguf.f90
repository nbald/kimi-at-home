module gguf
  use iso_c_binding
  use fmmap
  implicit none
  private

  integer(8), parameter :: GGUF_HEADER_BYTES = 24_8
  integer(8), parameter :: GGUF_MAX_STRING_BYTES = 16_8 * 1024_8 * 1024_8
  integer(8), parameter :: GGUF_MAX_TABLE_ENTRIES = 1000000_8
  integer(4), parameter :: GGUF_DEFAULT_ALIGNMENT = 32

  integer(4), parameter :: GGUF_TYPE_UINT8   = 0
  integer(4), parameter :: GGUF_TYPE_INT8    = 1
  integer(4), parameter :: GGUF_TYPE_UINT16  = 2
  integer(4), parameter :: GGUF_TYPE_INT16   = 3
  integer(4), parameter :: GGUF_TYPE_UINT32  = 4
  integer(4), parameter :: GGUF_TYPE_INT32   = 5
  integer(4), parameter :: GGUF_TYPE_FLOAT32 = 6
  integer(4), parameter :: GGUF_TYPE_BOOL    = 7
  integer(4), parameter :: GGUF_TYPE_STRING  = 8
  integer(4), parameter :: GGUF_TYPE_ARRAY   = 9
  integer(4), parameter :: GGUF_TYPE_UINT64  = 10
  integer(4), parameter :: GGUF_TYPE_INT64   = 11
  integer(4), parameter :: GGUF_TYPE_FLOAT64 = 12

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
    integer(8) :: arr_data_off = 0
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
  public :: gguf_read_str_array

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

  logical function can_read(off, n, file_size) result(ok)
    integer(8), intent(in) :: off, n, file_size

    ok = .false.
    if (off < 0 .or. n < 0 .or. file_size < 0) return
    if (off > file_size) return
    if (n > file_size - off) return
    ok = .true.
  end function

  subroutine read_i8(base, off, file_size, v, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    integer(1), intent(out) :: v
    logical, intent(inout) :: ok

    if (.not. ok) return
    if (.not. can_read(off, 1_8, file_size)) then
      ok = .false.; return
    end if
    v = rd8(base, off); off = off + 1
  end subroutine

  subroutine read_i16(base, off, file_size, v, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    integer(2), intent(out) :: v
    logical, intent(inout) :: ok

    if (.not. ok) return
    if (.not. can_read(off, 2_8, file_size)) then
      ok = .false.; return
    end if
    v = rd16(base, off); off = off + 2
  end subroutine

  subroutine read_i32(base, off, file_size, v, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    integer(4), intent(out) :: v
    logical, intent(inout) :: ok

    if (.not. ok) return
    if (.not. can_read(off, 4_8, file_size)) then
      ok = .false.; return
    end if
    v = rd32(base, off); off = off + 4
  end subroutine

  subroutine read_i64(base, off, file_size, v, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    integer(8), intent(out) :: v
    logical, intent(inout) :: ok

    if (.not. ok) return
    if (.not. can_read(off, 8_8, file_size)) then
      ok = .false.; return
    end if
    v = rd64(base, off); off = off + 8
  end subroutine

  subroutine read_r32(base, off, file_size, v, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    real(4), intent(out) :: v
    logical, intent(inout) :: ok

    if (.not. ok) return
    if (.not. can_read(off, 4_8, file_size)) then
      ok = .false.; return
    end if
    v = rdf32(base, off); off = off + 4
  end subroutine

  subroutine read_r64(base, off, file_size, v, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    real(8), intent(out) :: v
    logical, intent(inout) :: ok

    if (.not. ok) return
    if (.not. can_read(off, 8_8, file_size)) then
      ok = .false.; return
    end if
    v = rdf64(base, off); off = off + 8
  end subroutine

  subroutine read_string(base, off, file_size, str, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    character(len=:), allocatable, intent(out) :: str
    logical, intent(inout) :: ok
    integer(8) :: n
    character(kind=c_char), pointer :: cp(:)
    integer :: j

    call read_i64(base, off, file_size, n, ok)
    if (.not. ok) return
    if (n < 0 .or. n > GGUF_MAX_STRING_BYTES .or. n > int(huge(0), 8)) then
      ok = .false.; return
    end if
    if (.not. can_read(off, n, file_size)) then
      ok = .false.; return
    end if

    if (n > 0) then
      call c_f_pointer(c_ptr_offset(base, off), cp, [int(n)])
      allocate(character(len=int(n)) :: str)
      do j = 1, int(n)
        str(j:j) = cp(j)
      end do
      off = off + n
    else
      str = ''
    end if
  end subroutine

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

  logical function is_valid_kv_type(t) result(ok)
    integer(4), intent(in) :: t
    ok = (scalar_sz(t) > 0) .or. t == GGUF_TYPE_STRING .or. t == GGUF_TYPE_ARRAY
  end function

  logical function is_valid_array_type(t) result(ok)
    integer(4), intent(in) :: t
    ok = (scalar_sz(t) > 0) .or. t == GGUF_TYPE_STRING
  end function

  logical function checked_mul_i8(a, b, out) result(ok)
    integer(8), intent(in) :: a, b
    integer(8), intent(out) :: out

    out = 0
    ok = .false.
    if (a < 0 .or. b < 0) return
    if (a /= 0 .and. b > huge(out) / a) return
    out = a * b
    ok = .true.
  end function

  logical function align_up_i8(v, alignment, out) result(ok)
    integer(8), intent(in) :: v, alignment
    integer(8), intent(out) :: out
    integer(8) :: rem

    out = 0
    ok = .false.
    if (v < 0 .or. alignment <= 0) return
    rem = mod(v, alignment)
    if (rem == 0) then
      out = v
    else
      if (v > huge(out) - (alignment - rem)) return
      out = v + (alignment - rem)
    end if
    ok = .true.
  end function

  logical function is_power_of_two_i8(v) result(ok)
    integer(8), intent(in) :: v
    integer(8) :: x

    if (v <= 0) then
      ok = .false.; return
    end if
    x = v
    do while (mod(x, 2_8) == 0 .and. x > 1)
      x = x / 2_8
    end do
    ok = (x == 1)
  end function

  integer(8) function ggml_block_size(ttype) result(n)
    integer(4), intent(in) :: ttype

    select case (ttype)
    case (0, 1, 24, 25, 26, 27, 28, 30)
      n = 1
    case (2, 3, 6, 7, 8, 9)
      n = 32
    case (10:15, 34, 35)
      n = 256
    case default
      n = 0
    end select
  end function

  integer(8) function ggml_type_size(ttype) result(n)
    integer(4), intent(in) :: ttype

    select case (ttype)
    case (0);  n = 4     ! F32
    case (1);  n = 2     ! F16
    case (2);  n = 18    ! Q4_0
    case (3);  n = 20    ! Q4_1
    case (6);  n = 22    ! Q5_0
    case (7);  n = 24    ! Q5_1
    case (8);  n = 34    ! Q8_0
    case (9);  n = 40    ! Q8_1
    case (10); n = 84    ! Q2_K
    case (11); n = 110   ! Q3_K
    case (12); n = 144   ! Q4_K
    case (13); n = 176   ! Q5_K
    case (14); n = 210   ! Q6_K
    case (15); n = 292   ! Q8_K
    case (24); n = 1     ! I8
    case (25); n = 2     ! I16
    case (26); n = 4     ! I32
    case (27); n = 8     ! I64
    case (28); n = 8     ! F64
    case (30); n = 2     ! BF16
    case (34); n = 54    ! TQ1_0
    case (35); n = 66    ! TQ2_0
    case default
      n = 0
    end select
  end function

  logical function tensor_nbytes(t, nbytes) result(ok)
    type(gguf_tensor_t), intent(in) :: t
    integer(8), intent(out) :: nbytes
    integer(8) :: ne(4), block_size, type_size, row_blocks, tmp
    integer :: j

    nbytes = 0
    ok = .false.
    if (t%n_dims < 0 .or. t%n_dims > 4) return

    ne = 1
    do j = 1, t%n_dims
      if (t%dims(j) < 0) return
      ne(j) = t%dims(j)
    end do

    block_size = ggml_block_size(t%ttype)
    type_size = ggml_type_size(t%ttype)
    if (block_size <= 0 .or. type_size <= 0) return
    if (mod(ne(1), block_size) /= 0) return

    row_blocks = ne(1) / block_size
    if (.not. checked_mul_i8(row_blocks, type_size, nbytes)) return
    do j = 2, 4
      tmp = nbytes
      if (.not. checked_mul_i8(tmp, ne(j), nbytes)) return
    end do
    ok = .true.
  end function

  ! --- public API ---

  function gguf_load(path) result(gf)
    character(len=*), intent(in) :: path
    type(gguf_file_t) :: gf
    type(c_ptr) :: b
    integer(8) :: off, i, a, nbytes, expected_next, padded_end
    integer(4) :: nd, j, alignment
    character(kind=c_char), pointer :: magic(:)
    logical :: ok

    gf%mm = mmap_open(path)
    if (.not. c_associated(gf%mm%ptr)) return

    gf%file_size = int(gf%mm%len, 8)
    if (gf%file_size < GGUF_HEADER_BYTES) then; call gguf_unload(gf); return; end if

    b = gf%mm%ptr
    ok = .true.

    call c_f_pointer(b, magic, [4])
    if (magic(1)/='G' .or. magic(2)/='G' .or. magic(3)/='U' .or. magic(4)/='F') then
      call gguf_unload(gf); return
    end if

    off = 4
    call read_i32(b, off, gf%file_size, gf%version, ok)
    call read_i64(b, off, gf%file_size, gf%n_tensors, ok)
    call read_i64(b, off, gf%file_size, gf%n_kv, ok)
    if (.not. ok) then; call gguf_unload(gf); return; end if
    if (gf%version <= 0) then; call gguf_unload(gf); return; end if
    if (gf%n_tensors < 0 .or. gf%n_kv < 0) then; call gguf_unload(gf); return; end if
    if (gf%n_tensors > GGUF_MAX_TABLE_ENTRIES .or. gf%n_kv > GGUF_MAX_TABLE_ENTRIES) then
      call gguf_unload(gf); return
    end if
    if (gf%n_kv > gf%file_size / 13_8) then; call gguf_unload(gf); return; end if
    if (gf%n_tensors > gf%file_size / 24_8) then; call gguf_unload(gf); return; end if

    ! metadata
    allocate(gf%kvs(gf%n_kv))
    do i = 1, gf%n_kv
      call read_string(b, off, gf%file_size, gf%kvs(i)%key, ok)
      call read_i32(b, off, gf%file_size, gf%kvs(i)%vtype, ok)
      if (.not. ok .or. .not. is_valid_kv_type(gf%kvs(i)%vtype)) then
        call gguf_unload(gf); return
      end if
      call read_kv_val(b, off, gf%file_size, gf%kvs(i), ok)
      if (.not. ok) then; call gguf_unload(gf); return; end if
    end do

    ! tensor directory
    allocate(gf%tensors(gf%n_tensors))
    do i = 1, gf%n_tensors
      call read_string(b, off, gf%file_size, gf%tensors(i)%name, ok)
      call read_i32(b, off, gf%file_size, nd, ok)
      if (.not. ok .or. nd < 0 .or. nd > 4) then
        call gguf_unload(gf); return
      end if
      gf%tensors(i)%n_dims = nd
      gf%tensors(i)%dims = 0
      do j = 1, nd
        call read_i64(b, off, gf%file_size, gf%tensors(i)%dims(j), ok)
        if (.not. ok .or. gf%tensors(i)%dims(j) < 0) then
          call gguf_unload(gf); return
        end if
      end do
      call read_i32(b, off, gf%file_size, gf%tensors(i)%ttype, ok)
      call read_i64(b, off, gf%file_size, gf%tensors(i)%offset, ok)
      if (.not. ok) then; call gguf_unload(gf); return; end if
      if (.not. tensor_nbytes(gf%tensors(i), nbytes)) then
        call gguf_unload(gf); return
      end if
    end do

    ! data section alignment
    alignment = GGUF_DEFAULT_ALIGNMENT
    do i = 1, gf%n_kv
      if (gf%kvs(i)%key == 'general.alignment' .and. gf%kvs(i)%vtype == GGUF_TYPE_UINT32) &
        alignment = gf%kvs(i)%val_u32
    end do
    a = int(alignment, 8)
    if (.not. is_power_of_two_i8(a)) then; call gguf_unload(gf); return; end if
    if (.not. align_up_i8(off, a, gf%data_offset)) then; call gguf_unload(gf); return; end if
    if (gf%data_offset > gf%file_size) then; call gguf_unload(gf); return; end if

    expected_next = 0
    do i = 1, gf%n_tensors
      if (.not. tensor_nbytes(gf%tensors(i), nbytes)) then
        call gguf_unload(gf); return
      end if
      if (gf%tensors(i)%offset /= expected_next) then
        call gguf_unload(gf); return
      end if
      if (gf%tensors(i)%offset < 0) then; call gguf_unload(gf); return; end if
      if (mod(gf%tensors(i)%offset, a) /= 0) then; call gguf_unload(gf); return; end if
      if (gf%tensors(i)%offset > gf%file_size - gf%data_offset) then
        call gguf_unload(gf); return
      end if
      if (nbytes > gf%file_size - gf%data_offset - gf%tensors(i)%offset) then
        call gguf_unload(gf); return
      end if
      if (.not. align_up_i8(gf%tensors(i)%offset + nbytes, a, padded_end)) then
        call gguf_unload(gf); return
      end if
      expected_next = padded_end
    end do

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

  subroutine read_kv_val(base, off, file_size, kv, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    type(gguf_kv_t), intent(inout) :: kv
    logical, intent(inout) :: ok
    integer(1) :: v8
    integer(2) :: v16

    select case (kv%vtype)
    case (0, 1, 7)
      call read_i8(base, off, file_size, v8, ok)
      if (.not. ok) return
      kv%val_u32 = int(v8, 4)
    case (2, 3)
      call read_i16(base, off, file_size, v16, ok)
      if (.not. ok) return
      kv%val_u32 = int(v16, 4)
    case (4, 5)
      call read_i32(base, off, file_size, kv%val_u32, ok)
    case (6)
      call read_r32(base, off, file_size, kv%val_f32, ok)
    case (8)
      call read_string(base, off, file_size, kv%val_str, ok)
    case (9)
      call read_i32(base, off, file_size, kv%arr_type, ok)
      call read_i64(base, off, file_size, kv%arr_n, ok)
      if (.not. ok .or. kv%arr_n < 0 .or. .not. is_valid_array_type(kv%arr_type)) then
        ok = .false.; return
      end if
      kv%arr_data_off = off
      call skip_arr_data(base, off, file_size, kv%arr_type, kv%arr_n, ok)
    case (10, 11)
      call read_i64(base, off, file_size, kv%val_u64, ok)
    case (12)
      call read_r64(base, off, file_size, kv%val_f64, ok)
    case default
      ok = .false.
    end select
  end subroutine

  recursive subroutine skip_arr_data(base, off, file_size, etype, n, ok)
    type(c_ptr), intent(in) :: base
    integer(8), intent(inout) :: off
    integer(8), intent(in) :: file_size
    integer(4), intent(in) :: etype
    integer(8), intent(in) :: n
    logical, intent(inout) :: ok
    integer(8) :: i, slen
    integer(8) :: bytes

    if (.not. ok) return
    if (n < 0 .or. .not. is_valid_array_type(etype)) then
      ok = .false.; return
    end if
    select case (etype)
    case (0, 1, 7)
      bytes = n
      if (.not. can_read(off, bytes, file_size)) then; ok = .false.; return; end if
      off = off + bytes
    case (2, 3)
      if (.not. checked_mul_i8(n, 2_8, bytes)) then; ok = .false.; return; end if
      if (.not. can_read(off, bytes, file_size)) then; ok = .false.; return; end if
      off = off + bytes
    case (4, 5, 6)
      if (.not. checked_mul_i8(n, 4_8, bytes)) then; ok = .false.; return; end if
      if (.not. can_read(off, bytes, file_size)) then; ok = .false.; return; end if
      off = off + bytes
    case (10, 11, 12)
      if (.not. checked_mul_i8(n, 8_8, bytes)) then; ok = .false.; return; end if
      if (.not. can_read(off, bytes, file_size)) then; ok = .false.; return; end if
      off = off + bytes
    case (8)
      do i = 1, n
        call read_i64(base, off, file_size, slen, ok)
        if (.not. ok) return
        if (slen < 0 .or. slen > GGUF_MAX_STRING_BYTES) then
          ok = .false.; return
        end if
        if (.not. can_read(off, slen, file_size)) then
          ok = .false.; return
        end if
        off = off + slen
      end do
    case (9)
      ok = .false.
    case default
      ok = .false.
    end select
  end subroutine

  subroutine gguf_read_str_array(gf, kv_idx, buf, offsets, lengths, nstr, ok)
    type(gguf_file_t), intent(in) :: gf
    integer, intent(in) :: kv_idx
    character(len=1), allocatable, intent(out) :: buf(:)
    integer, allocatable, intent(out) :: offsets(:), lengths(:)
    integer, intent(out) :: nstr
    logical, intent(out) :: ok

    integer(8) :: off, slen, total, i, j
    type(c_ptr) :: base
    character(kind=c_char), pointer :: cp(:)

    ok = .false.; nstr = 0
    if (kv_idx < 1 .or. kv_idx > int(gf%n_kv)) return
    if (gf%kvs(kv_idx)%arr_type /= GGUF_TYPE_STRING) return

    nstr = int(gf%kvs(kv_idx)%arr_n)
    if (nstr <= 0) then; nstr = 0; return; end if
    base = gf%mm%ptr
    allocate(offsets(nstr), lengths(nstr))

    ok = .true.
    off = gf%kvs(kv_idx)%arr_data_off
    total = 0
    do i = 1, nstr
      call read_i64(base, off, gf%file_size, slen, ok)
      if (.not. ok .or. slen < 0 .or. slen > GGUF_MAX_STRING_BYTES) then
        ok = .false.; return
      end if
      offsets(int(i)) = int(total) + 1
      lengths(int(i)) = int(slen)
      total = total + slen
      off = off + slen
    end do

    allocate(buf(int(total)))
    off = gf%kvs(kv_idx)%arr_data_off
    j = 1
    do i = 1, nstr
      call read_i64(base, off, gf%file_size, slen, ok)
      if (.not. ok) return
      if (slen > 0) then
        call c_f_pointer(c_ptr_offset(base, off), cp, [int(slen)])
        buf(int(j):int(j + slen - 1)) = cp(1:int(slen))
        j = j + slen
      end if
      off = off + slen
    end do
    ok = .true.
  end subroutine

end module gguf
