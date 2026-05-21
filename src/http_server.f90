module http_server
  use iso_c_binding
  use iso_fortran_env, only: error_unit
  use posix_socket
  use http_parse
  use json_module
  implicit none
  private

  public :: http_server_t, server_init, server_run_once
  public :: api_request_t, api_format_openai, api_format_anthropic
  public :: send_sse_headers
  public :: send_sse_openai_delta, send_sse_openai_done
  public :: send_sse_anthropic_start, send_sse_anthropic_delta, send_sse_anthropic_stop
  public :: send_json_response

  integer, parameter :: api_format_openai    = 1
  integer, parameter :: api_format_anthropic = 2

  character(len=*), parameter :: CRLF = char(13) // char(10)

  integer, parameter :: MAX_MESSAGES = 256

  type :: api_message_t
    character(len=16) :: role = ''
    character(len=:), allocatable :: content
  end type

  type :: api_request_t
    integer :: format = 0          ! openai or anthropic
    logical :: is_chat = .false.   ! chat vs raw completion
    logical :: stream = .false.
    character(len=256) :: model = ''
    character(len=:), allocatable :: prompt       ! raw completion
    character(len=:), allocatable :: system_msg   ! system prompt
    type(api_message_t) :: messages(MAX_MESSAGES)
    integer :: n_messages = 0
    integer :: max_tokens = 256
    real    :: temperature = 0.0
    real    :: top_p = 1.0
    integer :: top_k = 0
    character(len=64) :: route_id = ''
    integer :: moe_buddies_substitute = -1
    integer :: moe_leverage_idle = -1
    logical :: valid = .false.
  end type

  type :: http_server_t
    integer(c_int) :: listen_fd = -1
    integer :: port = 8080
    character(len=256) :: api_key = ''
    logical :: require_key = .false.
  end type

contains

  subroutine server_init(srv, port, api_key)
    type(http_server_t), intent(out) :: srv
    integer, intent(in) :: port
    character(len=*), intent(in) :: api_key

    srv%port = port
    srv%api_key = trim(api_key)
    srv%require_key = len_trim(api_key) > 0

    srv%listen_fd = socket_listen(port)
    if (srv%listen_fd < 0) then
      write(error_unit, '(a,i0)') 'ERROR: cannot listen on port ', port
      stop 1
    end if
    write(*, '(a,i0)') 'HTTP server listening on port ', port
  end subroutine

  subroutine server_run_once(srv, client_fd, req)
    type(http_server_t), intent(in) :: srv
    integer(c_int), intent(out) :: client_fd
    type(api_request_t), intent(out) :: req
    type(http_request_t) :: http_req
    integer, parameter :: HTTP_BUF_SIZE = 5242880  ! 5 MB
    character(len=1), allocatable :: buf(:)
    integer :: n

    req%valid = .false.
    client_fd = socket_accept(srv%listen_fd)
    if (client_fd < 0) return

    allocate(buf(HTTP_BUF_SIZE))
    call socket_read_full(client_fd, buf, HTTP_BUF_SIZE, n)
    if (n <= 0) then
      call socket_close(client_fd)
      client_fd = -1
      return
    end if

    call http_parse_request(buf, n, http_req)
    if (.not. http_req%valid) then
      call send_error(client_fd, 400, 'Bad Request')
      return
    end if

    ! OPTIONS for CORS
    if (http_req%method == HTTP_METHOD_OPTIONS) then
      call send_cors_preflight(client_fd)
      return
    end if

    ! API key check
    if (srv%require_key) then
      if (.not. check_auth(http_req%authorization, srv%api_key)) then
        call send_error(client_fd, 401, 'Unauthorized')
        return
      end if
    end if

    ! Route
    select case (trim(http_req%path))
    case ('/v1/chat/completions')
      call parse_openai_chat(http_req%body, http_req%body_len, req)
    case ('/v1/completions')
      call parse_openai_completion(http_req%body, http_req%body_len, req)
    case ('/v1/messages')
      call parse_anthropic_messages(http_req%body, http_req%body_len, req)
    case ('/v1/models')
      call send_models_response(client_fd)
      return
    case default
      call send_error(client_fd, 404, 'Not Found')
      return
    end select
  end subroutine

  ! --- SSE streaming helpers ---

  subroutine send_sse_headers(fd)
    integer(c_int), intent(in) :: fd
    call socket_write_str(fd, &
      'HTTP/1.1 200 OK' // CRLF // &
      'Content-Type: text/event-stream' // CRLF // &
      'Cache-Control: no-cache' // CRLF // &
      'Connection: close' // CRLF // &
      'Access-Control-Allow-Origin: *' // CRLF // &
      CRLF)
  end subroutine

  function json_serialize_compact(json, root) result(s)
    type(json_core), intent(inout) :: json
    type(json_value), pointer, intent(in) :: root
    character(len=:), allocatable :: s
    character(len=:), allocatable :: raw
    integer :: n, i
    call json%serialize(root, raw)
    ! nvfortran: serialize may return a padded buffer where trailing
    ! bytes are NOT spaces (uninitialized memory). Scan backwards for
    ! the last JSON structural char (} or ]).
    n = len(raw)
    do i = n, 1, -1
      if (raw(i:i) == '}' .or. raw(i:i) == ']' .or. &
          raw(i:i) == '"' .or. raw(i:i) == 'l' .or. &
          raw(i:i) == 'e') then
        n = i; exit
      end if
    end do
    allocate(character(len=n) :: s)
    s = raw(1:n)
  end function

  subroutine send_sse_openai_delta(fd, id, content, finish_reason)
    integer(c_int), intent(in) :: fd
    character(len=*), intent(in) :: id, content, finish_reason
    character(len=2048) :: buf
    integer :: p

    p = 1
    call sa('data: {"id":"');    call sa(trim(id))
    call sa('","object":"chat.completion.chunk","choices":[{"index":0,"delta":{')
    if (len_trim(content) > 0) then
      call sa('"content":"');   call sa_escaped(trim(content)); call sa('"')
    end if
    call sa('},"finish_reason":')
    if (len_trim(finish_reason) > 0) then
      call sa('"'); call sa(trim(finish_reason)); call sa('"')
    else
      call sa('null')
    end if
    call sa('}]}')
    call sa(char(10) // char(10))
    call socket_write_str(fd, buf(1:p-1))
  contains
    subroutine sa(s)
      character(len=*), intent(in) :: s
      integer :: sl
      sl = len(s)
      buf(p:p+sl-1) = s
      p = p + sl
    end subroutine
    subroutine sa_escaped(s)
      character(len=*), intent(in) :: s
      integer :: i
      character(len=1) :: c
      do i = 1, len(s)
        c = s(i:i)
        select case (c)
        case ('"');  buf(p:p+1) = achar(92) // '"'; p = p + 2
        case (achar(92)); buf(p:p+1) = achar(92) // achar(92); p = p + 2
        case (char(10)); buf(p:p+1) = achar(92) // 'n'; p = p + 2
        case (char(13)); buf(p:p+1) = achar(92) // 'r'; p = p + 2
        case default; buf(p:p) = c; p = p + 1
        end select
      end do
    end subroutine
  end subroutine

  subroutine send_sse_openai_done(fd)
    integer(c_int), intent(in) :: fd
    call socket_write_str(fd, 'data: [DONE]' // char(10) // char(10))
  end subroutine

  subroutine send_sse_anthropic_start(fd, id, model)
    integer(c_int), intent(in) :: fd
    character(len=*), intent(in) :: id, model
    type(json_core) :: json
    type(json_value), pointer :: root, msg, content_arr
    character(len=:), allocatable :: json_str

    call json%initialize(no_whitespace=.true.)
    call json%create_object(root, '')
    call json%add(root, 'type', 'message_start')
    call json%create_object(msg, 'message')
    call json%add(msg, 'id', trim(id))
    call json%add(msg, 'type', 'message')
    call json%add(msg, 'role', 'assistant')
    call json%create_array(content_arr, 'content')
    call json%add(msg, content_arr)
    nullify(content_arr)
    call json%add(msg, 'model', trim(model))
    call json%add(root, msg)
    nullify(msg)
    json_str = json_serialize_compact(json, root)
    call socket_write_str(fd, 'event: message_start' // char(10))
    call socket_write_str(fd, 'data: ')
    call socket_write_str(fd, json_str)
    call socket_write_str(fd, char(10) // char(10))
    call json%destroy(root)

    call socket_write_str(fd, &
      'event: content_block_start' // char(10) // &
      'data: {"type":"content_block_start","index":0,' // &
      '"content_block":{"type":"text","text":""}}' // char(10) // char(10))
  end subroutine

  subroutine send_sse_anthropic_delta(fd, text)
    integer(c_int), intent(in) :: fd
    character(len=*), intent(in) :: text
    character(len=2048) :: buf
    integer :: p, i
    character(len=1) :: c

    p = 1
    buf(p:p+72) = 'event: content_block_delta' // char(10) // &
                   'data: {"type":"content_block_delta","index":0,' // &
                   '"delta":{"type":"text_delta","text":"'
    p = 73
    do i = 1, len_trim(text)
      c = text(i:i)
      select case (c)
      case ('"');      buf(p:p+1) = achar(92) // '"'; p = p + 2
      case (achar(92)); buf(p:p+1) = achar(92) // achar(92); p = p + 2
      case (char(10)); buf(p:p+1) = achar(92) // 'n'; p = p + 2
      case (char(13)); buf(p:p+1) = achar(92) // 'r'; p = p + 2
      case default;    buf(p:p) = c; p = p + 1
      end select
    end do
    buf(p:p+3) = '"}}' // char(10)
    p = p + 4
    buf(p:p) = char(10)
    p = p + 1
    call socket_write_str(fd, buf(1:p-1))
  end subroutine

  subroutine send_sse_anthropic_stop(fd, n_output)
    integer(c_int), intent(in) :: fd
    integer, intent(in) :: n_output

    call socket_write_str(fd, &
      'event: content_block_stop' // char(10) // &
      'data: {"type":"content_block_stop","index":0}' // char(10) // char(10))

    call socket_write_str(fd, &
      'event: message_delta' // char(10) // &
      'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},' // &
      '"usage":{"output_tokens":' // trim(int_to_str(n_output)) // '}}' // &
      char(10) // char(10))

    call socket_write_str(fd, &
      'event: message_stop' // char(10) // &
      'data: {"type":"message_stop"}' // char(10) // char(10))
  end subroutine

  ! --- JSON response for non-streaming ---

  subroutine send_json_response(fd, status, body_str)
    integer(c_int), intent(in) :: fd
    integer, intent(in) :: status
    character(len=*), intent(in) :: body_str
    character(len=16) :: status_text, cl_str

    select case (status)
    case (200); status_text = '200 OK'
    case (400); status_text = '400 Bad Request'
    case (401); status_text = '401 Unauthorized'
    case (404); status_text = '404 Not Found'
    case (500); status_text = '500 Error'
    case default; status_text = '500 Error'
    end select

    write(cl_str, '(i0)') len_trim(body_str)

    call socket_write_str(fd, &
      'HTTP/1.1 ' // trim(status_text) // CRLF // &
      'Content-Type: application/json' // CRLF // &
      'Content-Length: ' // trim(adjustl(cl_str)) // CRLF // &
      'Access-Control-Allow-Origin: *' // CRLF // &
      'Connection: close' // CRLF // &
      CRLF // trim(body_str))
  end subroutine

  ! --- Internal helpers ---

  subroutine send_error(fd, status, msg)
    integer(c_int), intent(in) :: fd
    integer, intent(in) :: status
    character(len=*), intent(in) :: msg
    call send_json_response(fd, status, &
      '{"error":{"message":"' // trim(msg) // '","type":"error"}}')
    call socket_close(fd)
  end subroutine

  subroutine send_cors_preflight(fd)
    integer(c_int), intent(in) :: fd
    call socket_write_str(fd, &
      'HTTP/1.1 204 No Content' // CRLF // &
      'Access-Control-Allow-Origin: *' // CRLF // &
      'Access-Control-Allow-Methods: POST, GET, OPTIONS' // CRLF // &
      'Access-Control-Allow-Headers: Content-Type, Authorization' // CRLF // &
      'Access-Control-Max-Age: 86400' // CRLF // &
      CRLF)
    call socket_close(fd)
  end subroutine

  subroutine send_models_response(fd)
    integer(c_int), intent(in) :: fd
    call send_json_response(fd, 200, &
      '{"object":"list","data":[{"id":"kimi-k2.6","object":"model",' // &
      '"owned_by":"moonshot"}]}')
    call socket_close(fd)
  end subroutine

  function check_auth(header, expected_key) result(ok)
    character(len=*), intent(in) :: header, expected_key
    logical :: ok
    integer :: n
    ok = .false.
    n = len_trim(header)
    if (n < 8) return
    if (header(1:7) /= 'Bearer ') return
    ok = trim(header(8:)) == trim(expected_key)
  end function

  ! --- Request parsers using json-fortran ---

  subroutine parse_openai_chat(body, body_len, req)
    character(len=*), intent(in) :: body
    integer, intent(in) :: body_len
    type(api_request_t), intent(out) :: req
    type(json_file) :: jf
    logical :: found
    integer :: n_msg, i
    character(len=:), allocatable :: str_val

    req%format = api_format_openai
    req%is_chat = .true.

    call jf%initialize()
    call jf%deserialize(body(1:body_len))
    if (jf%failed()) then
      req%valid = .false.; return
    end if

    call jf%get('model', str_val, found); if (found) req%model = str_val
    call jf%get('stream', req%stream, found)
    call jf%get('max_tokens', req%max_tokens, found)
    call jf%get('temperature', req%temperature, found)
    call jf%get('top_p', req%top_p, found)
    call jf%get('route_id', str_val, found); if (found) req%route_id = str_val
    call jf%get('moe_buddies_substitute', req%moe_buddies_substitute, found)
    call jf%get('moe_leverage_idle', req%moe_leverage_idle, found)

    ! Parse messages array
    call jf%info('messages', found, n_children=n_msg)
    if (found) then
      do i = 1, min(n_msg, 64)
        call jf%get('messages(' // int_to_str(i) // ').role', str_val, found)
        if (found) req%messages(i)%role = str_val
        call jf%get('messages(' // int_to_str(i) // ').content', str_val, found)
        if (found) req%messages(i)%content = str_val
      end do
      req%n_messages = min(n_msg, 64)
    end if

    call jf%destroy()
    req%valid = .true.
  end subroutine

  subroutine parse_openai_completion(body, body_len, req)
    character(len=*), intent(in) :: body
    integer, intent(in) :: body_len
    type(api_request_t), intent(out) :: req
    type(json_file) :: jf
    logical :: found
    character(len=:), allocatable :: str_val

    req%format = api_format_openai
    req%is_chat = .false.

    call jf%initialize()
    call jf%deserialize(body(1:body_len))
    if (jf%failed()) then
      req%valid = .false.; return
    end if

    call jf%get('model', str_val, found); if (found) req%model = str_val
    call jf%get('prompt', str_val, found); if (found) req%prompt = str_val
    call jf%get('stream', req%stream, found)
    call jf%get('max_tokens', req%max_tokens, found)
    call jf%get('temperature', req%temperature, found)
    call jf%get('top_p', req%top_p, found)
    call jf%get('route_id', str_val, found); if (found) req%route_id = str_val
    call jf%get('moe_buddies_substitute', req%moe_buddies_substitute, found)
    call jf%get('moe_leverage_idle', req%moe_leverage_idle, found)

    call jf%destroy()
    req%valid = .true.
  end subroutine

  subroutine parse_anthropic_messages(body, body_len, req)
    character(len=*), intent(in) :: body
    integer, intent(in) :: body_len
    type(api_request_t), intent(out) :: req
    type(json_file) :: jf
    logical :: found
    integer :: n_msg, i
    character(len=:), allocatable :: str_val

    req%format = api_format_anthropic
    req%is_chat = .true.

    call jf%initialize()
    call jf%deserialize(body(1:body_len))
    if (jf%failed()) then
      req%valid = .false.; return
    end if

    call jf%get('model', str_val, found); if (found) req%model = str_val
    call jf%get('stream', req%stream, found)
    call jf%get('max_tokens', req%max_tokens, found)
    call jf%get('temperature', req%temperature, found)
    call jf%get('top_p', req%top_p, found)
    call jf%get('top_k', req%top_k, found)
    call jf%get('moe_buddies_substitute', req%moe_buddies_substitute, found)
    call jf%get('moe_leverage_idle', req%moe_leverage_idle, found)

    ! Anthropic: system is top-level
    call jf%get('system', str_val, found)
    if (found) req%system_msg = str_val

    ! Messages array
    call jf%info('messages', found, n_children=n_msg)
    if (found) then
      do i = 1, min(n_msg, 64)
        call jf%get('messages(' // int_to_str(i) // ').role', str_val, found)
        if (found) req%messages(i)%role = str_val
        call jf%get('messages(' // int_to_str(i) // ').content', str_val, found)
        if (found) req%messages(i)%content = str_val
      end do
      req%n_messages = min(n_msg, 64)
    end if

    call jf%destroy()
    req%valid = .true.
  end subroutine

  pure function int_to_str(n) result(s)
    integer, intent(in) :: n
    character(len=16) :: s
    write(s, '(i0)') n
  end function

end module http_server
