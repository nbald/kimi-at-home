program test_sampling_dist
  use sampling, only: sampling_params_t, sampling_init, sample_token
  use iso_fortran_env, only: real32
  implicit none

  integer, parameter :: MAX_K = 20
  character(len=4096) :: arg_ids, arg_vals, arg_temp, arg_topp, arg_n, arg_seed
  integer :: top_ids(MAX_K), n_k, n_samples, seed, i, j, token
  real(real32) :: top_vals(MAX_K), temp, top_p
  type(sampling_params_t) :: sp
  integer :: counts(MAX_K)

  if (command_argument_count() < 6) then
    write(*,'(a)') 'Usage: test_sampling_dist ids vals temp top_p n_samples seed'
    stop 1
  end if
  call get_command_argument(1, arg_ids)
  call get_command_argument(2, arg_vals)
  call get_command_argument(3, arg_temp)
  call get_command_argument(4, arg_topp)
  call get_command_argument(5, arg_n)
  call get_command_argument(6, arg_seed)

  read(arg_temp, *) temp
  read(arg_topp, *) top_p
  read(arg_n, *) n_samples
  read(arg_seed, *) seed

  call parse_int_list(arg_ids, top_ids, n_k)
  call parse_float_list(arg_vals, top_vals, n_k)

  call sampling_init(sp, temp, top_p, 0, seed)

  counts = 0
  do i = 1, n_samples
    token = sample_token(sp, top_ids, top_vals, n_k)
    do j = 1, n_k
      if (top_ids(j) == token) then
        counts(j) = counts(j) + 1
        exit
      end if
    end do
  end do

  call parse_int_list(arg_ids, top_ids, n_k)
  do i = 1, n_k
    if (counts(i) > 0) then
      write(*,'(a,i0,a,i0)') 'COUNT ', top_ids(i), ' ', counts(i)
    end if
  end do

contains

  subroutine parse_int_list(str, arr, n)
    character(len=*), intent(in) :: str
    integer, intent(out) :: arr(:), n
    integer :: pos, comma, val
    character(len=len(str)) :: buf
    n = 0; buf = trim(str); pos = 1
    do while (pos <= len_trim(buf))
      comma = index(buf(pos:), ',')
      if (comma == 0) then
        read(buf(pos:), *) val
        n = n + 1; arr(n) = val; exit
      else
        read(buf(pos:pos+comma-2), *) val
        n = n + 1; arr(n) = val; pos = pos + comma
      end if
    end do
  end subroutine

  subroutine parse_float_list(str, arr, n)
    character(len=*), intent(in) :: str
    real(real32), intent(out) :: arr(:)
    integer, intent(out) :: n
    integer :: pos, comma
    real(real32) :: val
    character(len=len(str)) :: buf
    n = 0; buf = trim(str); pos = 1
    do while (pos <= len_trim(buf))
      comma = index(buf(pos:), ',')
      if (comma == 0) then
        read(buf(pos:), *) val
        n = n + 1; arr(n) = val; exit
      else
        read(buf(pos:pos+comma-2), *) val
        n = n + 1; arr(n) = val; pos = pos + comma
      end if
    end do
  end subroutine

end program
