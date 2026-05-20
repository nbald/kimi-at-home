program test_socket
  use posix_socket
  use iso_c_binding
  implicit none

  integer(c_int) :: listen_fd, client_fd
  character(len=1) :: buf(4096)
  integer :: n, port

  port = 9999

  listen_fd = socket_listen(port)
  if (listen_fd < 0) then
    print *, 'FAIL: socket_listen'
    stop 1
  end if
  print '(a,i0)', 'Listening on port ', port

  client_fd = socket_accept(listen_fd)
  if (client_fd < 0) then
    print *, 'FAIL: socket_accept'
    stop 1
  end if
  print *, 'Accepted connection'

  n = socket_read(client_fd, buf, 4096)
  if (n > 0) then
    print '(a,i0,a)', 'Received ', n, ' bytes'
    ! Echo back as HTTP 200
    call socket_write_str(client_fd, &
      'HTTP/1.1 200 OK' // char(13) // char(10) // &
      'Content-Type: text/plain' // char(13) // char(10) // &
      'Content-Length: 3' // char(13) // char(10) // &
      char(13) // char(10) // &
      'OK' // char(10))
  end if

  call socket_close(client_fd)
  call socket_close(listen_fd)
  print *, 'PASS'
end program
