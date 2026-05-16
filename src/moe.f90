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

  ! Load-balanced dispatch: 83 experts/worker with intra-node overlap.
  ! Node k owns experts [k*96..(k+1)*96-1]. Worker 2k has locals 0-82,
  ! worker 2k+1 has locals 13-95. Overlap: locals 13-82 on both workers.
  ! Greedy: assign each expert to the least-loaded candidate worker.
  subroutine moe_partition_routes(selected_ids, selected_weights, n_used, &
                                   n_expert, n_workers, &
                                   worker_nsel, worker_local_ids, worker_wts)
    integer, intent(in) :: selected_ids(:)
    real(real32), intent(in) :: selected_weights(:)
    integer, intent(in) :: n_used, n_expert, n_workers
    integer, intent(out) :: worker_nsel(:)
    integer, intent(out) :: worker_local_ids(:,:)
    real(real32), intent(out) :: worker_wts(:,:)

    integer, parameter :: EXPERTS_PER_NODE = 96, EXPERTS_PER_WORKER = 83
    integer, parameter :: OVERLAP_START = 13  ! local offset where overlap begins
    integer :: k, eid, node, local, w0, w1, w, lid, ns

    worker_nsel = 0
    worker_local_ids = 0
    worker_wts = 0.0_real32

    do k = 1, n_used
      eid = selected_ids(k) - 1  ! 0-based expert id
      node = eid / EXPERTS_PER_NODE
      local = mod(eid, EXPERTS_PER_NODE)
      w0 = node * 2 + 1   ! worker on socket 0 (1-based)
      w1 = node * 2 + 2   ! worker on socket 1 (1-based)

      ! Determine candidate workers and local IDs
      if (local < OVERLAP_START) then
        ! Exclusive to worker 0: locals 0-12
        w = w0
        lid = local
      else if (local >= EXPERTS_PER_WORKER) then
        ! Exclusive to worker 1: locals 83-95
        w = w1
        lid = local - OVERLAP_START
      else
        ! Overlap zone (locals 13-82): pick least-loaded worker
        if (worker_nsel(w0) <= worker_nsel(w1)) then
          w = w0
          lid = local
        else
          w = w1
          lid = local - OVERLAP_START
        end if
      end if

      if (w > n_workers) w = n_workers
      ns = worker_nsel(w) + 1
      worker_nsel(w) = ns
      worker_local_ids(ns, w) = lid
      worker_wts(ns, w) = selected_weights(k)
    end do
  end subroutine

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
