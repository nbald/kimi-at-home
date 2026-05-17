module dispatch
  use iso_c_binding
  use iso_fortran_env, only: int32, real32
  use shmem
  use moe, only: moe_config_t, moe_partition_routes
  implicit none
  private

  integer, parameter :: MAX_WORKERS = 16
  integer, public, parameter :: SHMEM_CMP_GE = 5
  integer, public, parameter :: CACHE_HEADER_SIZE = 64
  integer, public, parameter :: CACHE_MAGIC = int(Z'454D494B')

  type, public :: dispatch_t
    integer(c_int), contiguous, pointer :: req_flag(:), req_nsel(:)
    integer(c_int), contiguous, pointer :: req_ids(:), req_layer(:)
    real(c_float), contiguous, pointer :: req_act(:), req_wts(:)
    integer(c_int), contiguous, pointer :: resp_flags(:)
    real(c_float), contiguous, pointer :: resp_out(:)
    type(c_ptr) :: flag_cp, act_cp, nsel_cp, ids_cp, wts_cp
    type(c_ptr) :: layer_cp, rflag_cp, rout_cp
    type(c_ptr) :: rflag_w_cps(MAX_WORKERS)
    integer :: n_workers = 0
    integer :: n_embd = 0
    integer :: n_used = 0
    integer :: global_layer = 0
    logical :: ready = .false.
  end type

  public :: dispatch_init, dispatch_free
  public :: dispatch_send, dispatch_wait, dispatch_shutdown
  public :: c_ptr_add

contains

  subroutine dispatch_init(d, n_workers, n_embd, n_used)
    type(dispatch_t), intent(inout) :: d
    integer, intent(in) :: n_workers, n_embd, n_used
    integer(c_size_t) :: act_n, out_n
    integer :: w

    d%n_workers = n_workers
    d%n_embd = n_embd
    d%n_used = n_used
    d%global_layer = 0
    act_n = int(n_embd, c_size_t)
    out_n = int(n_embd, c_size_t)

    d%flag_cp  = shmem_malloc(4_c_size_t)
    d%act_cp   = shmem_malloc(act_n * 4_c_size_t)
    d%nsel_cp  = shmem_malloc(4_c_size_t)
    d%ids_cp   = shmem_malloc(int(n_used, c_size_t) * 4_c_size_t)
    d%wts_cp   = shmem_malloc(int(n_used, c_size_t) * 4_c_size_t)
    d%layer_cp = shmem_malloc(4_c_size_t)
    d%rflag_cp = shmem_malloc(int(MAX_WORKERS, c_size_t) * 4_c_size_t)
    d%rout_cp  = shmem_malloc(out_n * int(MAX_WORKERS, c_size_t) * 4_c_size_t)

    call c_f_pointer(d%flag_cp,  d%req_flag, [1])
    call c_f_pointer(d%act_cp,   d%req_act, [n_embd])
    call c_f_pointer(d%nsel_cp,  d%req_nsel, [1])
    call c_f_pointer(d%ids_cp,   d%req_ids, [n_used])
    call c_f_pointer(d%wts_cp,   d%req_wts, [n_used])
    call c_f_pointer(d%layer_cp, d%req_layer, [1])
    call c_f_pointer(d%rflag_cp, d%resp_flags, [MAX_WORKERS])
    call c_f_pointer(d%rout_cp,  d%resp_out, [n_embd * MAX_WORKERS])

    d%req_flag(1) = 0
    d%req_nsel(1) = 0
    d%req_layer(1) = 0
    d%resp_flags = 0

    do w = 1, n_workers
      d%rflag_w_cps(w) = c_ptr_add(d%rflag_cp, int(w - 1, c_size_t) * 4_c_size_t)
    end do
    d%ready = .true.
  end subroutine

  subroutine dispatch_free(d)
    type(dispatch_t), intent(inout) :: d
    if (.not. d%ready) return
    call shmem_free(d%flag_cp)
    call shmem_free(d%act_cp)
    call shmem_free(d%nsel_cp)
    call shmem_free(d%ids_cp)
    call shmem_free(d%wts_cp)
    call shmem_free(d%layer_cp)
    call shmem_free(d%rflag_cp)
    call shmem_free(d%rout_cp)
    d%ready = .false.
  end subroutine

  subroutine dispatch_send(d, h_norm, w_nsel, w_lids, w_wts, layer_id)
    type(dispatch_t), intent(inout) :: d
    real(real32), intent(in) :: h_norm(:)
    integer, intent(in) :: w_nsel(:), w_lids(:,:), layer_id
    real(real32), intent(in) :: w_wts(:,:)
    integer(c_int) :: fbuf(1)
    integer :: ww

    d%global_layer = d%global_layer + 1
    do ww = 1, d%n_workers
      if (w_nsel(ww) > 0) then
        call shmem_float_put_nbi(d%req_act, h_norm, &
             int(d%n_embd, c_size_t), int(ww, c_int))
        fbuf(1) = w_nsel(ww)
        call shmem_int_put_nbi(d%req_nsel, fbuf, 1_c_size_t, int(ww, c_int))
        call shmem_int_put_nbi(d%req_ids, w_lids(1, ww), &
             int(d%n_used, c_size_t), int(ww, c_int))
        call shmem_float_put_nbi(d%req_wts, w_wts(1, ww), &
             int(d%n_used, c_size_t), int(ww, c_int))
      else
        fbuf(1) = 0
        call shmem_int_put_nbi(d%req_nsel, fbuf, 1_c_size_t, int(ww, c_int))
      end if
      fbuf(1) = layer_id
      call shmem_int_put_nbi(d%req_layer, fbuf, 1_c_size_t, int(ww, c_int))
    end do
    call shmem_quiet()
    fbuf(1) = d%global_layer
    do ww = 1, d%n_workers
      call shmem_int_put_nbi(d%req_flag, fbuf, 1_c_size_t, int(ww, c_int))
    end do
    call shmem_quiet()
  end subroutine

  subroutine dispatch_wait(d)
    type(dispatch_t), intent(in) :: d
    integer :: ww
    integer(c_int32_t), pointer :: rflag_w(:)
    do ww = 1, d%n_workers
      call c_f_pointer(d%rflag_w_cps(ww), rflag_w, [1])
      call shmem_int32_wait_until(rflag_w(1), SHMEM_CMP_GE, &
           int(d%global_layer, c_int32_t))
    end do
    call shmem_quiet()
  end subroutine

  subroutine dispatch_shutdown(d)
    type(dispatch_t), intent(inout) :: d
    integer(c_int) :: fbuf(1)
    integer :: ww

    d%global_layer = d%global_layer + 1
    fbuf(1) = -1
    do ww = 1, d%n_workers
      call shmem_int_put_nbi(d%req_layer, fbuf, 1_c_size_t, int(ww, c_int))
    end do
    call shmem_quiet()
    fbuf(1) = d%global_layer
    do ww = 1, d%n_workers
      call shmem_int_put_nbi(d%req_flag, fbuf, 1_c_size_t, int(ww, c_int))
    end do
    call shmem_quiet()
  end subroutine

  function c_ptr_add(base, offset_bytes) result(p)
    type(c_ptr), intent(in) :: base
    integer(c_size_t), intent(in) :: offset_bytes
    type(c_ptr) :: p
    integer(c_intptr_t) :: addr
    addr = transfer(base, addr) + int(offset_bytes, c_intptr_t)
    p = transfer(addr, p)
  end function

end module dispatch
