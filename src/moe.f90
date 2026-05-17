module moe
  use iso_fortran_env, only: int32, int64, real32
  implicit none
  private

  type, public :: moe_config_t
    integer :: n_primary = 48     ! 384 / 8 workers
    integer :: n_replicas = 35    ! extra experts per worker (from foreign workers)
    integer :: n_total = 83       ! n_primary + n_replicas
  end type

  public :: moe_router
  public :: moe_router_select
  public :: moe_partition_routes
  public :: moe_config_hash
  public :: moe_expert_owner
  public :: moe_replica_local_id
  public :: rmsnorm

contains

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
  pure function moe_replica_local_id(eid, w, n_primary, n_replicas) result(lid)
    integer, intent(in) :: eid, w, n_primary, n_replicas
    integer :: lid
    integer :: p, idx, delta, r

    p = eid / n_primary
    idx = mod(eid, n_primary)
    lid = -1
    if (p == w) return  ! it's primary, not a replica
    delta = mod(p - w - 1 + 8, 8)  ! 0..6 (which slot in the round-robin)
    r = idx * 7 + delta
    if (r < n_replicas) lid = n_primary + r
  end function

  subroutine moe_partition_routes(cfg, selected_ids, selected_weights, n_used, &
                                   n_expert, n_workers, &
                                   worker_nsel, worker_local_ids, worker_wts)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: selected_ids(:)
    real(real32), intent(in) :: selected_weights(:)
    integer, intent(in) :: n_used, n_expert, n_workers
    integer, intent(out) :: worker_nsel(:)
    integer, intent(out) :: worker_local_ids(:,:)
    real(real32), intent(out) :: worker_wts(:,:)

    integer, parameter :: MAX_USED = 16, MAX_CANDS = 16
    integer :: all_cw(MAX_CANDS, MAX_USED), all_cl(MAX_CANDS, MAX_USED)
    integer :: all_nc(MAX_USED)
    integer :: order(MAX_USED)
    integer :: assign_idx(MAX_USED)
    integer :: best_assign(MAX_USED)
    integer :: wload(MAX_USED)
    integer :: best_max, k, ns, eid, orig_k

    worker_nsel = 0
    worker_local_ids = 0
    worker_wts = 0.0_real32

    if (n_used == 0) return

    ! Build candidate lists for each expert
    do k = 1, n_used
      eid = selected_ids(k) - 1  ! 0-based
      call get_expert_candidates(cfg, eid, n_workers, &
           all_nc(k), all_cw(1, k), all_cl(1, k))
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
       n_cands, cand_w, cand_lid)
    type(moe_config_t), intent(in) :: cfg
    integer, intent(in) :: eid, n_workers
    integer, intent(out) :: n_cands, cand_w(16), cand_lid(16)

    integer :: w, p, idx, lid

    n_cands = 0
    p = eid / cfg%n_primary
    idx = mod(eid, cfg%n_primary)

    do w = 0, n_workers - 1
      if (w == p) then
        ! Primary
        n_cands = n_cands + 1
        cand_w(n_cands) = w + 1  ! 1-based PE
        cand_lid(n_cands) = idx
      else
        ! Check replica
        lid = moe_replica_local_id(eid, w, cfg%n_primary, cfg%n_replicas)
        if (lid >= 0) then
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
