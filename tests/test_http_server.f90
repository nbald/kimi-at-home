program test_http_server
  use posix_socket
  use http_parse
  use http_server
  use iso_c_binding
  implicit none

  type(http_server_t) :: srv
  type(api_request_t) :: req
  integer(c_int) :: client_fd
  integer :: i

  call server_init(srv, 9876, 'test-key-123')

  print *, 'Waiting for request...'
  print *, 'Test with:'
  print *, '  curl -N http://localhost:9876/v1/chat/completions \'
  print *, '    -H "Authorization: Bearer test-key-123" \'
  print *, '    -H "Content-Type: application/json" \'
  print *, '    -d ''{"model":"kimi","messages":[{"role":"user","content":"Hi"}],"stream":true}'''

  call server_run_once(srv, client_fd, req)

  if (client_fd < 0) then
    print *, 'FAIL: no connection'
    stop 1
  end if

  if (.not. req%valid) then
    print *, 'FAIL: invalid request (may have been error response)'
    call socket_close(srv%listen_fd)
    stop 0
  end if

  print '(a,i0)',   '  format:      ', req%format
  print '(a,l1)',   '  is_chat:     ', req%is_chat
  print '(a,l1)',   '  stream:      ', req%stream
  print '(a,i0)',   '  max_tokens:  ', req%max_tokens
  print '(a,f5.2)', '  temperature: ', req%temperature
  print '(a,i0)',   '  n_messages:  ', req%n_messages
  do i = 1, req%n_messages
    print '(a,a,a,a)', '  msg ', trim(req%messages(i)%role), ': ', &
      trim(req%messages(i)%content)
  end do

  ! Simulate SSE streaming
  if (req%stream) then
    call send_sse_headers(client_fd)
    if (req%format == api_format_openai) then
      call send_sse_openai_delta(client_fd, 'cmpl-test', 'Hello', '')
      call send_sse_openai_delta(client_fd, 'cmpl-test', ' world', '')
      call send_sse_openai_delta(client_fd, 'cmpl-test', '!', 'stop')
      call send_sse_openai_done(client_fd)
    else
      call send_sse_anthropic_start(client_fd, 'msg-test', 'kimi-k2.6')
      call send_sse_anthropic_delta(client_fd, 'Hello')
      call send_sse_anthropic_delta(client_fd, ' world')
      call send_sse_anthropic_delta(client_fd, '!')
      call send_sse_anthropic_stop(client_fd, 3)
    end if
  end if

  call socket_close(client_fd)
  call socket_close(srv%listen_fd)
  print *, 'PASS'
end program
