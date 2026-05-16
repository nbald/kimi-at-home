module moe
  use iso_fortran_env, only: int32, int64, real32
  implicit none
  private

  public :: moe_router
  public :: moe_router_select
  public :: moe_partition_routes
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

  ! Load-balanced dispatch with intra-node + cross-node replication.
  ! 83 experts/worker = 63 local (30 intra-node overlap) + 20 cross-node.
  ! Uses a pre-built ownership table: owns(expert, worker) = local_id or -1.
  ! Greedy least-loaded assignment across all candidate workers.
  subroutine moe_partition_routes(selected_ids, selected_weights, n_used, &
                                   n_expert, n_workers, &
                                   worker_nsel, worker_local_ids, worker_wts)
    integer, intent(in) :: selected_ids(:)
    real(real32), intent(in) :: selected_weights(:)
    integer, intent(in) :: n_used, n_expert, n_workers
    integer, intent(out) :: worker_nsel(:)
    integer, intent(out) :: worker_local_ids(:,:)
    real(real32), intent(out) :: worker_wts(:,:)

    integer :: k, eid, w, ns, best_w, best_lid
    integer :: n_cands, cand_w(8), cand_lid(8)
    integer :: min_load

    worker_nsel = 0
    worker_local_ids = 0
    worker_wts = 0.0_real32

    do k = 1, n_used
      eid = selected_ids(k) - 1  ! 0-based expert id

      ! Find all candidate workers for this expert
      call get_expert_candidates(eid, n_expert, n_workers, &
           n_cands, cand_w, cand_lid)

      ! Pick least-loaded candidate
      min_load = huge(0)
      best_w = cand_w(1)
      best_lid = cand_lid(1)
      do w = 1, n_cands
        if (worker_nsel(cand_w(w)) < min_load) then
          min_load = worker_nsel(cand_w(w))
          best_w = cand_w(w)
          best_lid = cand_lid(w)
        end if
      end do

      ns = worker_nsel(best_w) + 1
      worker_nsel(best_w) = ns
      worker_local_ids(ns, best_w) = best_lid
      worker_wts(ns, best_w) = selected_weights(k)
    end do
  end subroutine

  ! Get candidate workers + local IDs for a given expert.
  ! Layout: 63 local/worker (30 intra-node overlap) + 20 cross-node.
  ! Node k owns experts [k*96..(k+1)*96-1].
  ! Worker 2k: node-locals [0..62], worker 2k+1: node-locals [33..95].
  ! Cross-node: each worker also has 20 popular experts from other nodes.
  ! Cross-node mapping: worker w gets experts from nodes (w/2+1..3) mod 4,
  !   5 experts per foreign node, starting from the node's lowest IDs.
  subroutine get_expert_candidates(eid, n_expert, n_workers, &
       n_cands, cand_w, cand_lid)
    integer, intent(in) :: eid, n_expert, n_workers
    integer, intent(out) :: n_cands, cand_w(8), cand_lid(8)

    integer, parameter :: EPN = 96, LOCAL_PER_W = 63
    integer, parameter :: OVL_START = 33  ! worker 1 starts at local 33
    integer, parameter :: CROSS_PER_W = 20, CROSS_PER_NODE = 5
    integer :: node, local, w0, w1, foreign_node, fw, fl, cn
    integer :: cross_start, cross_local_base

    n_cands = 0
    node = eid / EPN
    local = mod(eid, EPN)
    w0 = node * 2 + 1   ! 1-based worker (socket 0)
    w1 = node * 2 + 2   ! 1-based worker (socket 1)

    ! Intra-node candidates
    if (local < LOCAL_PER_W) then
      n_cands = n_cands + 1
      cand_w(n_cands) = w0
      cand_lid(n_cands) = local
    end if
    if (local >= OVL_START) then
      n_cands = n_cands + 1
      cand_w(n_cands) = w1
      cand_lid(n_cands) = local - OVL_START
    end if

    ! Cross-node candidates: is this expert in any foreign worker's cross set?
    ! Worker fw has CROSS_PER_NODE experts from each of 3 foreign nodes.
    ! From foreign node fn, it takes experts [fn*EPN .. fn*EPN + CROSS_PER_NODE - 1].
    if (local < CROSS_PER_NODE) then
      ! This expert is in the "popular" set (first 5 of its node)
      ! Which foreign workers have it? All workers on other nodes.
      do foreign_node = 0, 3
        if (foreign_node == node) cycle
        ! Workers on foreign_node: 2*fn+1, 2*fn+2
        fw = foreign_node * 2 + 1
        ! local_id in foreign worker = LOCAL_PER_W + (node_rank * CROSS_PER_NODE) + local
        ! node_rank = position of 'node' in foreign worker's list of foreign nodes
        cn = cross_node_rank(node, foreign_node)
        cross_local_base = LOCAL_PER_W + cn * CROSS_PER_NODE
        if (fw <= n_workers) then
          n_cands = n_cands + 1
          cand_w(n_cands) = fw
          cand_lid(n_cands) = cross_local_base + local
        end if
        if (fw + 1 <= n_workers) then
          n_cands = n_cands + 1
          cand_w(n_cands) = fw + 1
          cand_lid(n_cands) = cross_local_base + local
        end if
      end do
    end if
  end subroutine

  ! Rank of source_node in dest_node's list of foreign nodes (0,1,2)
  function cross_node_rank(source_node, dest_node) result(rank)
    integer, intent(in) :: source_node, dest_node
    integer :: rank, n
    rank = 0
    do n = 0, 3
      if (n == dest_node) cycle
      if (n == source_node) return
      rank = rank + 1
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
