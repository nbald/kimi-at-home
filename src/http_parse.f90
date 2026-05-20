module http_parse
  implicit none
  private

  public :: http_request_t, http_parse_request

  integer, parameter, public :: HTTP_METHOD_GET  = 1
  integer, parameter, public :: HTTP_METHOD_POST = 2
  integer, parameter, public :: HTTP_METHOD_OPTIONS = 3
  integer, parameter, public :: HTTP_METHOD_UNKNOWN = 0

  type :: http_request_t
    integer :: method = HTTP_METHOD_UNKNOWN
    character(len=256) :: path = ''
    character(len=:), allocatable :: body
    character(len=512) :: content_type = ''
    character(len=512) :: authorization = ''
    integer :: body_len = 0
    integer :: content_length = 0
    logical :: valid = .false.
  end type

contains

  subroutine http_parse_request(raw, raw_len, req)
    character(len=1), intent(in) :: raw(*)
    integer, intent(in) :: raw_len
    type(http_request_t), intent(out) :: req

    character(len=:), allocatable :: str
    integer :: i, line_start, line_end, colon_pos
    integer :: header_end, body_start
    character(len=256) :: hdr_name, hdr_val
    character(len=16) :: method_str

    req%valid = .false.
    if (raw_len < 10) return

    ! Copy raw bytes to string
    allocate(character(len=raw_len) :: str)
    do i = 1, raw_len
      str(i:i) = raw(i)
    end do

    ! Find end of headers (blank line: \r\n\r\n)
    header_end = 0
    do i = 1, raw_len - 3
      if (str(i:i+3) == char(13) // char(10) // char(13) // char(10)) then
        header_end = i
        body_start = i + 4
        exit
      end if
    end do
    if (header_end == 0) return

    ! Parse request line: METHOD PATH HTTP/1.x\r\n
    line_end = index(str(1:header_end), char(13))
    if (line_end == 0) return

    ! Extract method
    i = index(str(1:line_end), ' ')
    if (i == 0) return
    method_str = str(1:i-1)
    select case (trim(method_str))
    case ('GET');     req%method = HTTP_METHOD_GET
    case ('POST');    req%method = HTTP_METHOD_POST
    case ('OPTIONS'); req%method = HTTP_METHOD_OPTIONS
    case default;     req%method = HTTP_METHOD_UNKNOWN
    end select

    ! Extract path
    line_start = i + 1
    i = index(str(line_start:line_end), ' ')
    if (i == 0) then
      req%path = str(line_start:line_end-1)
    else
      req%path = str(line_start:line_start+i-2)
    end if

    ! Parse headers
    line_start = index(str(1:header_end), char(10)) + 1
    do while (line_start < header_end)
      line_end = line_start + index(str(line_start:header_end), char(13)) - 2
      if (line_end < line_start) exit

      colon_pos = index(str(line_start:line_end), ':')
      if (colon_pos > 0) then
        hdr_name = str(line_start:line_start+colon_pos-2)
        call to_lower(hdr_name)
        ! Skip colon and optional space
        i = line_start + colon_pos
        if (i <= line_end .and. str(i:i) == ' ') i = i + 1
        hdr_val = str(i:line_end)

        select case (trim(hdr_name))
        case ('content-type');    req%content_type = trim(hdr_val)
        case ('content-length');  read(hdr_val, *, err=10) req%content_length
        case ('authorization');   req%authorization = trim(hdr_val)
        end select
      end if
10    continue

      ! Advance to next line
      line_start = line_end + 3  ! skip \r\n
    end do

    ! Extract body
    if (body_start > 0 .and. body_start <= raw_len) then
      req%body_len = raw_len - body_start + 1
      req%body = str(body_start:body_start + req%body_len - 1)
    else
      req%body = ''
      req%body_len = 0
    end if

    req%valid = .true.
  end subroutine

  subroutine to_lower(str)
    character(len=*), intent(inout) :: str
    integer :: i, ic
    do i = 1, len_trim(str)
      ic = ichar(str(i:i))
      if (ic >= ichar('A') .and. ic <= ichar('Z')) then
        str(i:i) = char(ic + 32)
      end if
    end do
  end subroutine

end module http_parse
