program test_router
  use iso_c_binding, only: c_associated, c_f_pointer, c_ptr
  use iso_fortran_env, only: int64, real32, real64
  use model
  use moe
  implicit none

  character(len=512) :: path
  type(model_t) :: m

  call test_rmsnorm()
  call test_synthetic_router()

  if (command_argument_count() >= 1) then
    call get_command_argument(1, path)
    m = model_load(trim(path))
    if (.not. m%loaded) then
      write(*, '(a)') 'FAIL: model_load failed'
      error stop
    end if
    call test_real_router(m)
    call model_unload(m)
  else
    write(*, '(a)') 'Model path not provided; skipped real router test'
  end if

  write(*, '(a)') 'PASS'

contains

  subroutine test_rmsnorm()
    real(real32) :: x(4), w(4), y(4), expected(4)
    real(real32) :: ss, scale, maxerr

    ! Test 1: unit weights, eps=0
    x = [1.0_real32, 2.0_real32, 3.0_real32, 4.0_real32]
    w = [1.0_real32, 1.0_real32, 1.0_real32, 1.0_real32]
    ! mean(x²) = (1+4+9+16)/4 = 7.5, scale = 1/sqrt(7.5)
    scale = 1.0_real32 / sqrt(7.5_real32)
    expected = x * scale

    call rmsnorm(x, w, 4, 0.0_real32, y)
    maxerr = maxval(abs(y - expected))
    if (maxerr > 1.0e-6_real32) then
      write(*, '(a,es10.3)') '  FAIL rmsnorm unit: maxerr=', maxerr
      error stop
    end if

    ! Test 2: non-unit weights
    w = [2.0_real32, 1.0_real32, 0.5_real32, 0.25_real32]
    expected = x * w * scale

    call rmsnorm(x, w, 4, 0.0_real32, y)
    maxerr = maxval(abs(y - expected))
    if (maxerr > 1.0e-6_real32) then
      write(*, '(a,es10.3)') '  FAIL rmsnorm weighted: maxerr=', maxerr
      error stop
    end if

    ! Test 3: eps matters when input is small
    x = [1.0e-6_real32, 1.0e-6_real32, 1.0e-6_real32, 1.0e-6_real32]
    w = [1.0_real32, 1.0_real32, 1.0_real32, 1.0_real32]
    ss = 4.0 * 1.0e-12_real32
    scale = 1.0_real32 / sqrt(ss / 4.0_real32 + 1.0e-5_real32)
    expected = x * scale

    call rmsnorm(x, w, 4, 1.0e-5_real32, y)
    maxerr = maxval(abs(y - expected))
    if (maxerr > 1.0e-6_real32) then
      write(*, '(a,es10.3)') '  FAIL rmsnorm eps: maxerr=', maxerr
      error stop
    end if

    ! Test 4: zero input → zero output
    x = 0.0_real32
    call rmsnorm(x, w, 4, 1.0e-5_real32, y)
    if (maxval(abs(y)) > 1.0e-10_real32) then
      write(*, '(a)') '  FAIL rmsnorm zero input should give zero output'
      error stop
    end if

    write(*, '(a)') '  rmsnorm OK (4 tests)'
  end subroutine

  subroutine test_synthetic_router()
    integer, parameter :: ne = 16, nk = 4, nd = 8
    real(real32) :: hidden(nd), gate(nd * ne), bias(ne)
    integer :: ids(nk), i, j
    real(real32) :: weights(nk), wsum

    do i = 1, nd
      hidden(i) = real(mod(i * 7, 17) - 8, real32) / 8.0_real32
    end do

    do i = 1, nd * ne
      gate(i) = real(mod(i * 13, 29) - 14, real32) / 14.0_real32
    end do

    bias = 0.0_real32
    bias(3) = 10.0_real32

    call moe_router(hidden, gate, bias, nd, ne, nk, 1.0_real32, ids, weights)

    if (ids(1) /= 3) then
      write(*, '(a,i0)') 'FAIL: expert with large bias should be selected first, got ids(1)=', ids(1)
      error stop
    end if

    wsum = sum(weights)
    if (abs(wsum - 1.0_real32) > 0.01_real32) then
      write(*, '(a,f10.6)') 'FAIL: weights should sum to ~1.0 (scale=1), got ', wsum
      error stop
    end if

    do i = 1, nk
      if (weights(i) < 0.0_real32 .or. weights(i) > 1.0_real32) then
        write(*, '(a,i0,a,f10.6)') 'FAIL: weight(', i, ') out of range: ', weights(i)
        error stop
      end if
    end do

    do i = 1, nk
      do j = i + 1, nk
        if (ids(i) == ids(j)) then
          write(*, '(a)') 'FAIL: duplicate expert IDs in selection'
          error stop
        end if
      end do
    end do

    write(*, '(a)') '  synthetic router OK'
  end subroutine

  subroutine test_real_router(m)
    type(model_t), intent(in) :: m
    type(c_ptr) :: p_gate, p_bias
    real(real32), pointer :: gate_inp(:), exp_probs_b(:)
    real(real32), allocatable :: hidden(:)
    integer, allocatable :: ids(:)
    real(real32), allocatable :: weights(:)
    integer :: n_embd, n_expert, n_expert_used, i, j
    real(real32) :: scaling, wsum
    integer(int64) :: t0, t1, trate
    real(real64) :: elapsed_us

    n_embd = m%params%n_embd
    n_expert = m%params%n_expert
    n_expert_used = m%params%n_expert_used
    scaling = m%params%routed_scaling_factor

    write(*, '(a,f8.4)') '  routed_scaling_factor = ', scaling
    write(*, '(a,i0)') '  expert_gating_func = ', m%params%expert_gating_func
    write(*, '(a,i0)') '  n_expert_groups = ', m%params%n_expert_groups

    p_gate = model_tensor_ptr(m, 'blk.1.ffn_gate_inp.weight')
    p_bias = model_tensor_ptr(m, 'blk.1.exp_probs_b.bias')
    if (.not. c_associated(p_gate) .or. .not. c_associated(p_bias)) then
      write(*, '(a)') 'FAIL: gate_inp or exp_probs_b not found'
      error stop
    end if
    call c_f_pointer(p_gate, gate_inp, [n_embd * n_expert])
    call c_f_pointer(p_bias, exp_probs_b, [n_expert])

    allocate(hidden(n_embd), ids(n_expert_used), weights(n_expert_used))
    do i = 1, n_embd
      hidden(i) = real(mod(i * 17, 257) - 128, real32) / 128.0_real32
    end do

    call moe_router(hidden, gate_inp, exp_probs_b, n_embd, n_expert, &
                     n_expert_used, scaling, ids, weights)

    write(*, '(a)', advance='no') '  selected experts:'
    do i = 1, n_expert_used
      write(*, '(a,i0)', advance='no') ' ', ids(i) - 1
    end do
    write(*, *)
    write(*, '(a)', advance='no') '  weights:'
    do i = 1, n_expert_used
      write(*, '(f8.4)', advance='no') weights(i)
    end do
    write(*, *)

    do i = 1, n_expert_used
      if (ids(i) < 1 .or. ids(i) > n_expert) then
        write(*, '(a,i0,a,i0)') 'FAIL: expert id out of range: ', ids(i), ' max=', n_expert
        error stop
      end if
    end do

    do i = 1, n_expert_used
      do j = i + 1, n_expert_used
        if (ids(i) == ids(j)) then
          write(*, '(a,i0)') 'FAIL: duplicate expert id: ', ids(i)
          error stop
        end if
      end do
    end do

    wsum = sum(weights)
    if (abs(wsum - scaling) > 0.1_real32) then
      write(*, '(a,f10.4,a,f10.4)') 'FAIL: weight sum ', wsum, &
        ' should be close to scaling_factor ', scaling
      error stop
    end if

    do i = 1, n_expert_used
      if (weights(i) < 0.0_real32) then
        write(*, '(a,i0,a,f10.6)') 'FAIL: negative weight(', i, ')=', weights(i)
        error stop
      end if
    end do

    call system_clock(count_rate=trate)
    call system_clock(t0)
    do i = 1, 1000
      call moe_router(hidden, gate_inp, exp_probs_b, n_embd, n_expert, &
                       n_expert_used, scaling, ids, weights)
    end do
    call system_clock(t1)
    elapsed_us = real(t1 - t0, real64) / real(trate, real64) * 1.0d6 / 1000.0d0
    write(*, '(a,f8.1,a)') '  router time: ', elapsed_us, ' us/call'

    write(*, '(a)') '  real K2.6 router OK'
    deallocate(hidden, ids, weights)
  end subroutine

end program test_router
