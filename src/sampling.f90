module sampling
  use iso_fortran_env, only: real32
  implicit none
  private

  type, public :: sampling_params_t
    real(real32) :: temperature = 0.0
    real(real32) :: top_p = 1.0
    integer :: top_k = 0
    integer :: seed = -1
    logical :: initialized = .false.
  end type

  public :: sampling_init, sample_token

contains

  subroutine sampling_init(sp, temperature, top_p, top_k, seed)
    type(sampling_params_t), intent(inout) :: sp
    real(real32), intent(in) :: temperature, top_p
    integer, intent(in) :: top_k, seed

    sp%temperature = temperature
    sp%top_p = top_p
    sp%top_k = top_k
    sp%seed = seed
    sp%initialized = .true.
    if (seed >= 0) then
      call seed_rng(seed)
    else
      call seed_rng_random()
    end if
  end subroutine

  function sample_token(sp, top_ids, top_vals, n_top) result(token_id)
    type(sampling_params_t), intent(in) :: sp
    integer, intent(in) :: top_ids(:), n_top
    real(real32), intent(in) :: top_vals(:)
    integer :: token_id

    real(real32) :: logits(n_top), probs(n_top)
    real(real32) :: max_val, total, cumsum, r
    integer :: i, k_eff

    if (n_top <= 0) error stop 'sample_token: n_top must be positive'

    if (sp%temperature <= 0.0) then
      token_id = top_ids(1)
      return
    end if

    k_eff = n_top
    if (sp%top_k > 0) k_eff = min(sp%top_k, n_top)

    logits(1:k_eff) = top_vals(1:k_eff) / sp%temperature

    max_val = logits(1)
    do i = 2, k_eff
      if (logits(i) > max_val) max_val = logits(i)
    end do

    total = 0.0
    do i = 1, k_eff
      probs(i) = exp(logits(i) - max_val)
      total = total + probs(i)
    end do
    do i = 1, k_eff
      probs(i) = probs(i) / total
    end do

    if (sp%top_p < 1.0 .and. sp%top_p > 0.0) then
      cumsum = 0.0
      do i = 1, k_eff
        cumsum = cumsum + probs(i)
        if (cumsum >= sp%top_p) then
          k_eff = i
          exit
        end if
      end do
      total = 0.0
      do i = 1, k_eff
        total = total + probs(i)
      end do
      do i = 1, k_eff
        probs(i) = probs(i) / total
      end do
    end if

    call random_number(r)
    cumsum = 0.0
    token_id = top_ids(k_eff)
    do i = 1, k_eff
      cumsum = cumsum + probs(i)
      if (cumsum >= r) then
        token_id = top_ids(i)
        return
      end if
    end do
  end function

  subroutine seed_rng(seed)
    integer, intent(in) :: seed
    integer :: n
    integer, allocatable :: seeds(:)

    call random_seed(size=n)
    allocate(seeds(n))
    seeds = seed
    call random_seed(put=seeds)
  end subroutine

  subroutine seed_rng_random()
    call random_seed()
  end subroutine

end module sampling
