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
  call test_moe_config_init()
  call test_placement_topology_matrix()
  call test_partition_routes()
  call test_partition_cache_coherence()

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

  subroutine test_moe_config_init()
    type(moe_config_t) :: cfg
    logical :: ok
    character(len=160) :: reason

    call moe_config_init(cfg, 384, 8, -1, ok, reason)
    if (.not. ok) then
      write(*, '(a,a)') 'FAIL: default K2.6 placement rejected: ', trim(reason)
      error stop
    end if
    if (cfg%n_primary /= 48 .or. cfg%n_replicas /= 38 .or. cfg%n_total /= 86) then
      write(*, '(a,3i0)') 'FAIL: default K2.6 placement: ', &
           cfg%n_primary, cfg%n_replicas, cfg%n_total
      error stop
    end if

    call moe_config_init(cfg, 384, 4, -1, ok, reason)
    if (.not. ok) then
      write(*, '(a,a)') 'FAIL: default 4-worker placement rejected: ', trim(reason)
      error stop
    end if
    if (cfg%n_primary /= 96 .or. cfg%n_replicas /= 0 .or. cfg%n_total /= 96) then
      write(*, '(a,3i0)') 'FAIL: default 4-worker placement: ', &
           cfg%n_primary, cfg%n_replicas, cfg%n_total
      error stop
    end if

    call moe_config_init(cfg, 384, 4, 97, ok, reason)
    if (ok) then
      write(*, '(a)') 'FAIL: replicated non-8-worker placement was accepted'
      error stop
    end if

    call moe_config_init(cfg, 385, 8, -1, ok, reason)
    if (ok) then
      write(*, '(a)') 'FAIL: non-divisible expert count was accepted'
      error stop
    end if

    call moe_config_init(cfg, 384, 8, 47, ok, reason)
    if (ok) then
      write(*, '(a)') 'FAIL: undersized n_total override was accepted'
      error stop
    end if

    write(*, '(a)') '  moe config init OK'
  end subroutine

  subroutine test_placement_topology_matrix()
    integer, parameter :: N_TOPO = 5
    integer, parameter :: topologies(N_TOPO) = [1, 2, 4, 8, 16]
    integer, parameter :: exp_primary(N_TOPO) = [384, 192, 96, 48, 24]
    integer, parameter :: exp_replicas(N_TOPO) = [0, 0, 0, 38, 0]
    integer, parameter :: exp_total(N_TOPO) = [384, 192, 96, 86, 24]
    type(moe_config_t) :: cfg
    logical :: ok
    character(len=160) :: reason
    integer :: i, n_workers

    do i = 1, N_TOPO
      n_workers = topologies(i)
      call moe_config_init(cfg, 384, n_workers, -1, ok, reason)
      if (.not. ok) then
        write(*, '(a,i0,a,a)') 'FAIL: default placement rejected for n_workers=', &
             n_workers, ': ', trim(reason)
        error stop
      end if

      if (moe_default_n_total(384, n_workers) /= exp_total(i)) then
        write(*, '(a,i0,a,i0,a,i0)') 'FAIL: default n_total for n_workers=', &
             n_workers, ' got=', moe_default_n_total(384, n_workers), &
             ' expected=', exp_total(i)
        error stop
      end if

      if (cfg%n_primary /= exp_primary(i) .or. &
          cfg%n_replicas /= exp_replicas(i) .or. &
          cfg%n_total /= exp_total(i)) then
        write(*, '(a,i0,a,3i0,a,3i0)') 'FAIL: placement matrix n_workers=', &
             n_workers, ' got=', cfg%n_primary, cfg%n_replicas, cfg%n_total, &
             ' expected=', exp_primary(i), exp_replicas(i), exp_total(i)
        error stop
      end if

      call assert_topology_roundtrip(cfg, n_workers)
      call assert_partition_topology(cfg, n_workers)

      if (n_workers /= 8) then
        call assert_replicated_override_rejected(n_workers, exp_primary(i) + 1)
      end if
    end do

    write(*, '(a)') '  placement topology matrix OK'
  end subroutine

  subroutine assert_topology_roundtrip(cfg, n_workers)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: n_workers
    integer, allocatable :: coverage(:)
    integer :: n_expert, w, local_id, eid, back_lid, idx, expected

    n_expert = cfg%n_primary * n_workers
    allocate(coverage(n_expert))
    coverage = 0

    do w = 0, n_workers - 1
      do local_id = 0, cfg%n_total - 1
        eid = moe_local_global_expert_id(cfg, n_workers, w, local_id)
        if (eid < 0 .or. eid >= n_expert) then
          write(*, '(a,i0,a,i0,a,i0,a,i0)') 'FAIL: topology roundtrip invalid n_workers=', &
               n_workers, ' worker=', w, ' local_id=', local_id, ' eid=', eid
          error stop
        end if

        back_lid = moe_expert_local_id(cfg, n_workers, eid, w)
        if (back_lid /= local_id) then
          write(*, '(a,i0,a,i0,a,i0,a,i0,a,i0)') 'FAIL: topology roundtrip n_workers=', &
               n_workers, ' worker=', w, ' local_id=', local_id, &
               ' eid=', eid, ' back_lid=', back_lid
          error stop
        end if

        coverage(eid + 1) = coverage(eid + 1) + 1
      end do
    end do

    do eid = 0, n_expert - 1
      expected = 1
      if (cfg%n_replicas > 0) then
        idx = mod(eid, cfg%n_primary)
        if (idx < cfg%n_replicas) expected = 2
      end if
      if (coverage(eid + 1) /= expected) then
        write(*, '(a,i0,a,i0,a,i0,a,i0)') 'FAIL: topology coverage n_workers=', &
             n_workers, ' eid=', eid, ' got=', coverage(eid + 1), &
             ' expected=', expected
        error stop
      end if
    end do
  end subroutine

  subroutine assert_partition_topology(cfg, n_workers)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: n_workers
    integer, allocatable :: nsel(:), lids(:,:)
    real(real32), allocatable :: wts(:,:)
    integer :: ids(2), n_expert
    real(real32) :: weights(2)
    logical :: ok

    n_expert = cfg%n_primary * n_workers
    allocate(nsel(n_workers), lids(2, n_workers), wts(2, n_workers))

    ids(1) = 1
    if (n_workers == 1) then
      ids(2) = n_expert
    else
      ids(2) = cfg%n_primary + 1
    end if
    weights = [0.25_real32, 0.75_real32]

    call moe_partition_routes(cfg, ids, weights, 2, n_expert, n_workers, &
         nsel, lids, wts, ok)
    if (.not. ok) then
      write(*, '(a,i0)') 'FAIL: topology partition rejected n_workers=', n_workers
      error stop
    end if
    if (sum(nsel) /= 2) then
      write(*, '(a,i0,a,i0)') 'FAIL: topology partition route count n_workers=', &
           n_workers, ' sum=', sum(nsel)
      error stop
    end if
    if (n_workers == 1) then
      if (nsel(1) /= 2) then
        write(*, '(a,i0)') 'FAIL: single-worker topology route count=', nsel(1)
        error stop
      end if
    else if (cfg%n_replicas == 0) then
      if (nsel(1) /= 1 .or. nsel(2) /= 1) then
        write(*, '(a,i0,a,2i0)') 'FAIL: non-replicated topology partition n_workers=', &
             n_workers, ' first_counts=', nsel(1), nsel(2)
        error stop
      end if
    end if

    call assert_partition_maps_to_cache(cfg, n_workers, ids, 2, nsel, lids)
  end subroutine

  subroutine assert_replicated_override_rejected(n_workers, n_total_override)
    integer, intent(in) :: n_workers, n_total_override
    type(moe_config_t) :: cfg
    logical :: ok
    character(len=160) :: reason

    call moe_config_init(cfg, 384, n_workers, n_total_override, ok, reason)
    if (ok) then
      write(*, '(a,i0,a,i0)') 'FAIL: replicated override accepted for n_workers=', &
           n_workers, ' n_total=', n_total_override
      error stop
    end if
  end subroutine

  subroutine test_partition_routes()
    type(moe_config_t) :: cfg, cfg4
    integer :: ids(2), nsel(8), lids(2, 8), i
    real(real32) :: weights(2), wts(2, 8)
    integer :: ids17(17), nsel17(8), lids17(17, 8)
    real(real32) :: weights17(17), wts17(17, 8)
    integer :: nsel4(4), lids4(2, 4), small_lids(1, 8)
    real(real32) :: wts4(2, 4), small_wts(1, 8)
    logical :: ok

    call must_init_cfg(cfg, 384, 8, -1)

    ! Experts 0 and 7 both have worker 0 as primary and worker 7 as a
    ! replica. The partitioner should balance them one route per worker.
    ids = [1, 8]
    weights = [0.25_real32, 0.75_real32]
    call moe_partition_routes(cfg, ids, weights, 2, 384, 8, nsel, lids, wts, ok)
    if (.not. ok) then
      write(*, '(a)') 'FAIL: valid replicated partition was rejected'
      error stop
    end if
    if (sum(nsel) /= 2 .or. nsel(1) /= 1 .or. nsel(8) /= 1) then
      write(*, '(a)') 'FAIL: replicated partition did not balance routes'
      error stop
    end if
    if (lids(1, 1) /= 0 .or. lids(1, 8) /= 55) then
      write(*, '(a,2i0)') 'FAIL: replicated local ids: ', lids(1, 1), lids(1, 8)
      error stop
    end if
    if (abs(wts(1, 1) - 0.25_real32) > 1.0e-6_real32 .or. &
        abs(wts(1, 8) - 0.75_real32) > 1.0e-6_real32) then
      write(*, '(a)') 'FAIL: replicated partition weights changed'
      error stop
    end if
    do i = 2, 7
      if (nsel(i) /= 0) then
        write(*, '(a,i0)') 'FAIL: unexpected worker route count at worker ', i
        error stop
      end if
    end do

    ! Experts with idx >= n_replicas have only their primary worker.
    ids = [39, 87]
    weights = [1.0_real32, 2.0_real32]
    call moe_partition_routes(cfg, ids, weights, 2, 384, 8, nsel, lids, wts, ok)
    if (.not. ok) then
      write(*, '(a)') 'FAIL: valid primary-only partition was rejected'
      error stop
    end if
    if (sum(nsel) /= 2 .or. nsel(1) /= 1 .or. nsel(2) /= 1) then
      write(*, '(a)') 'FAIL: primary-only partition routed to wrong workers'
      error stop
    end if
    if (lids(1, 1) /= 38 .or. lids(1, 2) /= 38) then
      write(*, '(a,2i0)') 'FAIL: primary-only local ids: ', lids(1, 1), lids(1, 2)
      error stop
    end if

    ! Non-replicated stripe placement can still support other worker counts.
    call must_init_cfg(cfg4, 384, 4, -1)
    ids = [1, 97]
    weights = [0.5_real32, 0.5_real32]
    call moe_partition_routes(cfg4, ids, weights, 2, 384, 4, nsel4, lids4, wts4, ok)
    if (.not. ok .or. sum(nsel4) /= 2 .or. nsel4(1) /= 1 .or. nsel4(2) /= 1) then
      write(*, '(a)') 'FAIL: non-replicated 4-worker partition failed'
      error stop
    end if

    do i = 1, 17
      ids17(i) = i
      weights17(i) = 1.0_real32
    end do
    call moe_partition_routes(cfg, ids17, weights17, 17, 384, 8, &
         nsel17, lids17, wts17, ok)
    if (ok) then
      write(*, '(a)') 'FAIL: n_used above fixed capacity was accepted'
      error stop
    end if

    ids = [0, 8]
    call moe_partition_routes(cfg, ids, weights, 2, 384, 8, nsel, lids, wts, ok)
    if (ok) then
      write(*, '(a)') 'FAIL: out-of-range selected expert was accepted'
      error stop
    end if

    cfg4%n_primary = 96
    cfg4%n_replicas = 1
    cfg4%n_total = 97
    ids = [1, 97]
    call moe_partition_routes(cfg4, ids, weights, 2, 384, 4, nsel4, lids4, wts4, ok)
    if (ok) then
      write(*, '(a)') 'FAIL: unsupported replicated worker topology was accepted'
      error stop
    end if

    ids = [1, 8]
    call moe_partition_routes(cfg, ids, weights, 2, 384, 8, nsel, small_lids, small_wts, ok)
    if (ok) then
      write(*, '(a)') 'FAIL: undersized worker output arrays were accepted'
      error stop
    end if

    write(*, '(a)') '  partition routes OK'
  end subroutine

  subroutine test_partition_cache_coherence()
    type(moe_config_t) :: cfg
    integer :: coverage(384)
    integer :: nsel(8), lids(8, 8)
    integer :: w, local_id, eid, back_lid, expected, idx
    integer :: ids(2)
    real(real32) :: weights(2), wts(8, 8)
    logical :: ok

    call must_init_cfg(cfg, 384, 8, -1)

    coverage = 0
    do w = 0, 7
      do local_id = 0, cfg%n_total - 1
        eid = moe_local_global_expert_id(cfg, 8, w, local_id)
        if (eid < 0 .or. eid >= 384) then
          write(*, '(a,i0,a,i0,a,i0)') 'FAIL: cache placement invalid worker=', &
               w, ' local_id=', local_id, ' eid=', eid
          error stop
        end if

        back_lid = moe_expert_local_id(cfg, 8, eid, w)
        if (back_lid /= local_id) then
          write(*, '(a,i0,a,i0,a,i0,a,i0)') 'FAIL: placement roundtrip worker=', &
               w, ' local_id=', local_id, ' eid=', eid, ' back_lid=', back_lid
          error stop
        end if

        coverage(eid + 1) = coverage(eid + 1) + 1
      end do
    end do

    do eid = 0, 383
      idx = mod(eid, cfg%n_primary)
      if (idx < cfg%n_replicas) then
        expected = 2
      else
        expected = 1
      end if
      if (coverage(eid + 1) /= expected) then
        write(*, '(a,i0,a,i0,a,i0)') 'FAIL: expert coverage eid=', &
             eid, ' got=', coverage(eid + 1), ' expected=', expected
        error stop
      end if
    end do

    ids = [1, 8]
    weights = [0.25_real32, 0.75_real32]
    call moe_partition_routes(cfg, ids, weights, 2, 384, 8, nsel, lids, wts, ok)
    if (.not. ok) then
      write(*, '(a)') 'FAIL: replicated cache-coherence partition was rejected'
      error stop
    end if
    call assert_partition_maps_to_cache(cfg, 8, ids, 2, nsel, lids)

    ids = [39, 87]
    weights = [1.0_real32, 2.0_real32]
    call moe_partition_routes(cfg, ids, weights, 2, 384, 8, nsel, lids, wts, ok)
    if (.not. ok) then
      write(*, '(a)') 'FAIL: primary-only cache-coherence partition was rejected'
      error stop
    end if
    call assert_partition_maps_to_cache(cfg, 8, ids, 2, nsel, lids)

    write(*, '(a)') '  partition/cache placement coherence OK'
  end subroutine

  subroutine must_init_cfg(cfg, n_expert, n_workers, n_total_override)
    type(moe_config_t), intent(out) :: cfg
    integer, intent(in) :: n_expert, n_workers, n_total_override
    logical :: ok
    character(len=160) :: reason

    call moe_config_init(cfg, n_expert, n_workers, n_total_override, ok, reason)
    if (.not. ok) then
      write(*, '(a,a)') 'FAIL: moe_config_init: ', trim(reason)
      error stop
    end if
  end subroutine

  subroutine assert_partition_maps_to_cache(cfg, n_workers, ids, n_used, nsel, lids)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: n_workers, n_used
    integer, intent(in) :: ids(:), nsel(:), lids(:,:)
    integer :: w, slot, k, eid
    logical :: found

    do w = 1, n_workers
      do slot = 1, nsel(w)
        eid = moe_local_global_expert_id(cfg, n_workers, w - 1, lids(slot, w))
        found = .false.
        do k = 1, n_used
          if (eid == ids(k) - 1) then
            found = .true.
            exit
          end if
        end do
        if (.not. found) then
          write(*, '(a,i0,a,i0,a,i0)') 'FAIL: routed local_id maps to wrong expert worker=', &
               w - 1, ' local_id=', lids(slot, w), ' eid=', eid
          error stop
        end if
      end do
    end do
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
