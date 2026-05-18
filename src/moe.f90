module moe
  use iso_fortran_env, only: int32, int64, real32
  implicit none
  private

  type, public :: moe_config_t
    integer :: n_primary = 0
    integer :: n_replicas = 0
    integer :: n_total = 0
  end type

  public :: moe_router
  public :: moe_router_select
  public :: moe_partition_routes
  public :: moe_config_init
  public :: moe_default_n_total
  public :: moe_config_hash
  public :: moe_expert_owner
  public :: moe_replica_local_id
  public :: moe_expert_local_id
  public :: moe_local_global_expert_id
  public :: rmsnorm

contains

  pure function moe_default_n_total(n_expert, n_workers) result(n_total)
    integer, intent(in) :: n_expert, n_workers
    integer :: n_total
    integer :: n_primary, n_replicas

    n_total = 0
    if (n_expert <= 0 .or. n_workers <= 0) return
    if (mod(n_expert, n_workers) /= 0) return

    n_primary = n_expert / n_workers

    if (n_workers == 8) then
      ! Current Kimi placement policy: replicate roughly 79% of each
      ! worker stripe. For K2.6 this derives 48 primary + 38 replicas.
      n_replicas = min(n_primary, (n_primary * 19) / 24)
      n_total = n_primary + n_replicas
    else
      ! Replica layout is only defined for the validated 8-worker topology.
      n_total = n_primary
    end if
  end function

  subroutine moe_config_init(cfg, n_expert, n_workers, n_total_override, ok, reason)
    type(moe_config_t), intent(out) :: cfg
    integer, intent(in) :: n_expert, n_workers, n_total_override
    logical, intent(out) :: ok
    character(len=*), intent(out) :: reason
    integer :: n_total

    cfg%n_primary = 0
    cfg%n_replicas = 0
    cfg%n_total = 0
    ok = .false.
    reason = ''

    if (n_expert <= 0) then
      reason = 'n_expert must be positive'
      return
    end if
    if (n_workers <= 0) then
      reason = 'n_workers must be positive'
      return
    end if
    if (mod(n_expert, n_workers) /= 0) then
      write(reason, '(a,i0,a,i0)') 'n_expert=', n_expert, &
           ' is not divisible by n_workers=', n_workers
      return
    end if

    cfg%n_primary = n_expert / n_workers
    if (n_total_override > 0) then
      n_total = n_total_override
    else
      n_total = moe_default_n_total(n_expert, n_workers)
    end if

    if (n_total < cfg%n_primary) then
      write(reason, '(a,i0,a,i0)') 'n_total=', n_total, &
           ' is smaller than primary experts per worker=', cfg%n_primary
      cfg%n_primary = 0
      return
    end if

    cfg%n_total = n_total
    cfg%n_replicas = cfg%n_total - cfg%n_primary

    if (cfg%n_replicas > cfg%n_primary) then
      write(reason, '(a,i0,a,i0)') 'n_replicas=', cfg%n_replicas, &
           ' exceeds primary experts per worker=', cfg%n_primary
      cfg%n_primary = 0
      cfg%n_replicas = 0
      cfg%n_total = 0
      return
    end if

    if (cfg%n_replicas > 0 .and. n_workers /= 8) then
      write(reason, '(a,i0)') 'replicated cache placement currently supports exactly 8 workers, got ', &
           n_workers
      cfg%n_primary = 0
      cfg%n_replicas = 0
      cfg%n_total = 0
      return
    end if

    ok = .true.
  end subroutine

  subroutine moe_router(hidden, gate_inp, exp_probs_b, n_embd, n_expert, &
                         n_expert_used, scaling_factor, &
                         selected_ids, selected_weights)
    real(real32), intent(in) :: hidden(:)
    real(real32), intent(in) :: gate_inp(:)
    real(real32), intent(in) :: exp_probs_b(:)
    integer, intent(in) :: n_embd, n_expert, n_expert_used
    real(real32), intent(in) :: scaling_factor
    integer, intent(out) :: selected_ids(:)
    real(real32), intent(out) :: selected_weights(:)

    real(real32) :: logits(n_expert)
    real(real32) :: scores(n_expert)
    real(real32) :: biased(n_expert)
    real(real32) :: wsum
    integer :: i, k

    call matvec_f32(hidden, gate_inp, n_embd, n_expert, logits)

    do i = 1, n_expert
      scores(i) = 1.0_real32 / (1.0_real32 + exp(-logits(i)))
    end do

    do i = 1, n_expert
      biased(i) = scores(i) + exp_probs_b(i)
    end do

    call topk(biased, n_expert, n_expert_used, selected_ids)

    wsum = 0.0_real32
    do k = 1, n_expert_used
      selected_weights(k) = scores(selected_ids(k))
      wsum = wsum + selected_weights(k)
    end do

    if (wsum > 1.0e-20_real32) then
      do k = 1, n_expert_used
        selected_weights(k) = selected_weights(k) / wsum * scaling_factor
      end do
    end if
  end subroutine

  subroutine moe_router_select(scores_biased, scores_raw, n_expert, &
                               n_expert_used, scaling_factor, &
                               selected_ids, selected_weights)
    real(real32), intent(in) :: scores_biased(:)
    real(real32), intent(in) :: scores_raw(:)
    integer, intent(in) :: n_expert, n_expert_used
    real(real32), intent(in) :: scaling_factor
    integer, intent(out) :: selected_ids(:)
    real(real32), intent(out) :: selected_weights(:)

    real(real32) :: wsum
    integer :: k

    call topk(scores_biased, n_expert, n_expert_used, selected_ids)

    wsum = 0.0_real32
    do k = 1, n_expert_used
      selected_weights(k) = scores_raw(selected_ids(k))
      wsum = wsum + selected_weights(k)
    end do

    if (wsum > 1.0e-20_real32) then
      do k = 1, n_expert_used
        selected_weights(k) = selected_weights(k) / wsum * scaling_factor
      end do
    end if
  end subroutine

  subroutine matvec_f32(x, w, n_cols, n_rows, y)
    real(real32), intent(in) :: x(:)
    real(real32), intent(in) :: w(:)
    integer, intent(in) :: n_cols, n_rows
    real(real32), intent(out) :: y(:)
    integer :: r, c
    integer(int64) :: base
    real(real32) :: acc

    do r = 1, n_rows
      acc = 0.0_real32
      base = int(r - 1, int64) * int(n_cols, int64)
      do c = 1, n_cols
        acc = acc + w(base + c) * x(c)
      end do
      y(r) = acc
    end do
  end subroutine

  subroutine topk(values, n, k, indices)
    real(real32), intent(in) :: values(:)
    integer, intent(in) :: n, k
    integer, intent(out) :: indices(:)
    integer :: i, j, best_idx
    real(real32) :: best_val
    logical :: taken(n)

    taken = .false.
    do i = 1, k
      best_val = -huge(1.0_real32)
      best_idx = 1
      do j = 1, n
        if (.not. taken(j) .and. values(j) > best_val) then
          best_val = values(j)
          best_idx = j
        end if
      end do
      indices(i) = best_idx
      taken(best_idx) = .true.
    end do
  end subroutine

  ! Primary worker for expert E (0-based worker index)
  pure function moe_expert_owner(eid, n_primary) result(w)
    integer, intent(in) :: eid, n_primary
    integer :: w
    w = eid / n_primary
  end function

  ! Check if worker W (0-based) has expert E as a replica.
  ! If yes, return local_id (>= n_primary). If no, return -1.
  pure function moe_replica_local_id(eid, w, n_primary, n_replicas, n_workers) result(lid)
    integer, intent(in) :: eid, w, n_primary, n_replicas, n_workers
    integer :: lid
    integer :: p, idx, delta

    lid = -1
    if (eid < 0 .or. w < 0 .or. n_primary <= 0 .or. n_replicas <= 0) return
    if (n_workers /= 8) return
    if (w >= n_workers) return

    p = eid / n_primary
    idx = mod(eid, n_primary)
    if (p < 0 .or. p >= n_workers) return
    if (p == w) return
    if (idx >= n_replicas) return
    delta = mod(p - w - 1 + n_workers, n_workers)
    if (mod(idx, n_workers - 1) /= delta) return
    lid = n_primary + idx
  end function

  pure function moe_expert_local_id(cfg, n_workers, eid, w) result(lid)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: n_workers, eid, w
    integer :: lid
    integer :: p, idx

    lid = -1
    if (n_workers < 1 .or. w < 0 .or. w >= n_workers) return
    if (cfg%n_primary <= 0 .or. cfg%n_replicas < 0) return
    if (cfg%n_total /= cfg%n_primary + cfg%n_replicas) return
    if (eid < 0 .or. eid >= cfg%n_primary * n_workers) return

    p = eid / cfg%n_primary
    idx = mod(eid, cfg%n_primary)
    if (p == w) then
      lid = idx
    else
      lid = moe_replica_local_id(eid, w, cfg%n_primary, cfg%n_replicas, n_workers)
    end if
  end function

  pure function moe_local_global_expert_id(cfg, n_workers, w, local_id) result(eid)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: n_workers, w, local_id
    integer :: eid
    integer :: r, delta, foreign_w

    eid = -1
    if (n_workers < 1 .or. w < 0 .or. w >= n_workers) return
    if (cfg%n_primary <= 0 .or. cfg%n_replicas < 0) return
    if (cfg%n_total /= cfg%n_primary + cfg%n_replicas) return
    if (local_id < 0 .or. local_id >= cfg%n_total) return

    if (local_id < cfg%n_primary) then
      eid = w * cfg%n_primary + local_id
      return
    end if

    if (cfg%n_replicas <= 0 .or. n_workers /= 8) return

    r = local_id - cfg%n_primary
    if (r >= cfg%n_replicas) return
    delta = mod(r, n_workers - 1)
    foreign_w = mod(w + 1 + delta, n_workers)
    eid = foreign_w * cfg%n_primary + r
  end function

  subroutine partition_fail(msg, ok)
    character(len=*), intent(in) :: msg
    logical, intent(out), optional :: ok

    if (present(ok)) then
      ok = .false.
      return
    end if

    write(*, '(a,a)') 'FAIL: moe_partition_routes: ', trim(msg)
    error stop
  end subroutine

  subroutine moe_partition_routes(cfg, selected_ids, selected_weights, n_used, &
                                   n_expert, n_workers, &
                                   worker_nsel, worker_local_ids, worker_wts, ok)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: selected_ids(:)
    real(real32), intent(in) :: selected_weights(:)
    integer, intent(in) :: n_used, n_expert, n_workers
    integer, intent(out) :: worker_nsel(:)
    integer, intent(out) :: worker_local_ids(:,:)
    real(real32), intent(out) :: worker_wts(:,:)
    logical, intent(out), optional :: ok

    integer, parameter :: MAX_USED = 16, MAX_CANDS = 16
    integer :: all_cw(MAX_CANDS, MAX_USED), all_cl(MAX_CANDS, MAX_USED)
    integer :: all_nc(MAX_USED)
    integer :: order(MAX_USED)
    integer :: assign_idx(MAX_USED)
    integer :: best_assign(MAX_USED)
    integer :: wload(MAX_CANDS)
    integer :: best_max, k, ns, eid, orig_k
    logical :: cand_overflow

    worker_nsel = 0
    worker_local_ids = 0
    worker_wts = 0.0_real32
    if (present(ok)) ok = .false.

    if (n_workers < 1) then
      call partition_fail('n_workers must be positive', ok)
      return
    end if
    if (n_workers > MAX_CANDS) then
      call partition_fail('n_workers exceeds fixed candidate capacity', ok)
      return
    end if
    if (n_workers > size(worker_nsel)) then
      call partition_fail('worker_nsel is too small for n_workers', ok)
      return
    end if
    if (n_workers > size(worker_local_ids, 2) .or. n_workers > size(worker_wts, 2)) then
      call partition_fail('worker output arrays are too narrow for n_workers', ok)
      return
    end if
    if (n_used < 0) then
      call partition_fail('n_used must be non-negative', ok)
      return
    end if
    if (n_used > MAX_USED) then
      call partition_fail('n_used exceeds fixed route capacity', ok)
      return
    end if
    if (n_used > size(selected_ids) .or. n_used > size(selected_weights)) then
      call partition_fail('selected route arrays are too small for n_used', ok)
      return
    end if
    if (n_used > size(worker_local_ids, 1) .or. n_used > size(worker_wts, 1)) then
      call partition_fail('worker output arrays are too short for n_used', ok)
      return
    end if
    if (cfg%n_primary <= 0) then
      call partition_fail('cfg%n_primary must be positive', ok)
      return
    end if
    if (cfg%n_replicas < 0) then
      call partition_fail('cfg%n_replicas must be non-negative', ok)
      return
    end if
    if (cfg%n_total /= cfg%n_primary + cfg%n_replicas) then
      call partition_fail('cfg%n_total must equal primary plus replicas', ok)
      return
    end if
    if (n_expert <= 0) then
      call partition_fail('n_expert must be positive', ok)
      return
    end if
    if (cfg%n_primary * n_workers /= n_expert) then
      call partition_fail('n_expert must equal cfg%n_primary * n_workers', ok)
      return
    end if
    if (cfg%n_replicas > 0 .and. n_workers /= 8) then
      call partition_fail('replica placement currently supports exactly 8 workers', ok)
      return
    end if

    if (n_used == 0) then
      if (present(ok)) ok = .true.
      return
    end if

    ! Build candidate lists for each expert
    do k = 1, n_used
      if (selected_ids(k) < 1 .or. selected_ids(k) > n_expert) then
        call partition_fail('selected expert id is out of range', ok)
        return
      end if
      eid = selected_ids(k) - 1  ! 0-based
      call get_expert_candidates(cfg, eid, n_workers, &
           all_nc(k), all_cw(1, k), all_cl(1, k), cand_overflow)
      if (cand_overflow .or. all_nc(k) > MAX_CANDS) then
        call partition_fail('candidate list exceeds fixed capacity', ok)
        return
      end if
      if (all_nc(k) < 1) then
        call partition_fail('selected expert has no candidate worker', ok)
        return
      end if
      order(k) = k
    end do

    ! Sort by number of candidates (ascending) — most constrained first
    call sort_by_ncands(order, all_nc, n_used)

    ! Backtrack to find assignment minimizing max worker load
    wload = 0
    assign_idx = 0
    best_assign = 1
    best_max = n_used
    call solve(1, 0)

    ! Fill output arrays from best assignment
    do k = 1, n_used
      orig_k = order(k)
      ns = worker_nsel(all_cw(best_assign(k), orig_k)) + 1
      worker_nsel(all_cw(best_assign(k), orig_k)) = ns
      worker_local_ids(ns, all_cw(best_assign(k), orig_k)) = &
           all_cl(best_assign(k), orig_k)
      worker_wts(ns, all_cw(best_assign(k), orig_k)) = selected_weights(orig_k)
    end do

    if (present(ok)) ok = .true.

  contains

    recursive subroutine solve(depth, cur_max)
      integer, intent(in) :: depth, cur_max
      integer :: i, w, new_max, orig

      if (depth > n_used) then
        if (cur_max < best_max) then
          best_max = cur_max
          best_assign(1:n_used) = assign_idx(1:n_used)
        end if
        return
      end if

      orig = order(depth)
      do i = 1, all_nc(orig)
        w = all_cw(i, orig)
        wload(w) = wload(w) + 1
        new_max = max(cur_max, wload(w))
        if (new_max < best_max) then
          assign_idx(depth) = i
          call solve(depth + 1, new_max)
        end if
        wload(w) = wload(w) - 1
      end do
    end subroutine

  end subroutine

  subroutine get_expert_candidates(cfg, eid, n_workers, &
       n_cands, cand_w, cand_lid, overflow)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: eid, n_workers
    integer, intent(out) :: n_cands, cand_w(16), cand_lid(16)
    logical, intent(out), optional :: overflow

    integer :: w, p, idx, lid

    n_cands = 0
    if (present(overflow)) overflow = .false.
    p = eid / cfg%n_primary
    idx = mod(eid, cfg%n_primary)

    do w = 0, n_workers - 1
      if (w == p) then
        ! Primary
        if (n_cands >= size(cand_w)) then
          if (present(overflow)) overflow = .true.
          cycle
        end if
        n_cands = n_cands + 1
        cand_w(n_cands) = w + 1  ! 1-based PE
        cand_lid(n_cands) = idx
      else
        ! Check replica
        lid = moe_expert_local_id(cfg, n_workers, eid, w)
        if (lid >= 0) then
          if (n_cands >= size(cand_w)) then
            if (present(overflow)) overflow = .true.
            cycle
          end if
          n_cands = n_cands + 1
          cand_w(n_cands) = w + 1
          cand_lid(n_cands) = lid
        end if
      end if
    end do
  end subroutine

  subroutine sort_by_ncands(order, ncands, n)
    integer, intent(inout) :: order(:)
    integer, intent(in) :: ncands(:)
    integer, intent(in) :: n
    integer :: i, j, tmp
    do i = 1, n - 1
      do j = i + 1, n
        if (ncands(order(j)) < ncands(order(i))) then
          tmp = order(i); order(i) = order(j); order(j) = tmp
        end if
      end do
    end do
  end subroutine

  function moe_config_hash(cfg, n_workers, w_id) result(h)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: n_workers, w_id
    integer(int64) :: h
    integer :: vals(5), i
    vals = [n_workers, w_id, cfg%n_primary, cfg%n_replicas, cfg%n_total]
    h = int(Z'CBF29CE484222325', int64)
    do i = 1, 5
      h = ieor(h, int(vals(i), int64))
      h = h * int(Z'100000001B3', int64)
    end do
  end function

  subroutine rmsnorm(x, w, n, eps, y)
    real(real32), intent(in) :: x(:), w(:)
    integer, intent(in) :: n
    real(real32), intent(in) :: eps
    real(real32), intent(out) :: y(:)
    real(real32) :: ss
    integer :: i

    ss = 0.0_real32
    do i = 1, n
      ss = ss + x(i) * x(i)
    end do
    ss = 1.0_real32 / sqrt(ss / real(n, real32) + eps)
    do i = 1, n
      y(i) = x(i) * w(i) * ss
    end do
  end subroutine

end module moe
