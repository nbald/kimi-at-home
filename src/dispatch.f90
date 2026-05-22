module dispatch
  use iso_c_binding
  use iso_fortran_env, only: error_unit, int32, int64, real32, real64
  use shmem
  use moe, only: moe_config_t, moe_partition_routes
  implicit none
  private

  integer, parameter :: MAX_WORKERS = 16
  integer, public, parameter :: SHMEM_CMP_GT = 2
  integer, public, parameter :: SHMEM_CMP_GE = 5
  integer, public, parameter :: CACHE_HEADER_SIZE = 64
  integer, public, parameter :: CACHE_MAGIC = int(Z'454D494B')
  integer, public, parameter :: DISPATCH_WAIT_DEFAULT_TIMEOUT_MS = 30000

  type, public :: dispatch_t
    integer(c_int), contiguous, pointer :: req_flag(:) => null(), req_nsel(:) => null()
    integer(c_int), contiguous, pointer :: req_ids(:) => null(), req_layer(:) => null()
    real(c_float), contiguous, pointer :: req_act(:) => null(), req_wts(:) => null()
    integer(c_int), contiguous, pointer :: resp_flags(:) => null()
    real(c_float), contiguous, pointer :: resp_out(:) => null()
    ! Batch fields (C tokens per dispatch)
    integer(c_int), contiguous, pointer :: req_ntok(:) => null()
    integer(c_int), contiguous, pointer :: req_tok_nsel(:) => null()
    integer(c_int), contiguous, pointer :: req_tok_ids(:) => null()
    real(c_float), contiguous, pointer :: req_tok_wts(:) => null()
    type(c_ptr) :: flag_cp = c_null_ptr, act_cp = c_null_ptr
    type(c_ptr) :: nsel_cp = c_null_ptr, ids_cp = c_null_ptr
    type(c_ptr) :: wts_cp = c_null_ptr, layer_cp = c_null_ptr
    type(c_ptr) :: rflag_cp = c_null_ptr, rout_cp = c_null_ptr
    type(c_ptr) :: ntok_cp = c_null_ptr
    type(c_ptr) :: tok_nsel_cp = c_null_ptr, tok_ids_cp = c_null_ptr
    type(c_ptr) :: tok_wts_cp = c_null_ptr
    type(c_ptr) :: rflag_w_cps(MAX_WORKERS) = c_null_ptr
    integer :: n_workers = 0
    integer :: n_embd = 0
    integer :: n_used = 0
    integer :: max_batch = 1
    integer :: global_layer = 0
    integer :: n_active = 0
    integer :: active_workers(MAX_WORKERS) = 0
    logical :: ready = .false.
  end type

  public :: dispatch_init, dispatch_free
  public :: dispatch_send, dispatch_send_batch
  public :: dispatch_wait, dispatch_shutdown
  public :: c_ptr_add

contains

  subroutine dispatch_init(d, n_workers, n_embd, n_used, max_batch)
    type(dispatch_t), intent(inout) :: d
    integer, intent(in) :: n_workers, n_embd, n_used
    integer, intent(in), optional :: max_batch
    integer(c_size_t) :: act_n, out_n, heap_bytes
    integer :: w, mb

    call validate_dispatch_config(n_workers, n_embd, n_used)
    if (d%ready) call dispatch_free(d)

    mb = 1
    if (present(max_batch)) mb = max(1, max_batch)

    d%n_workers = n_workers
    d%n_embd = n_embd
    d%n_used = n_used
    d%max_batch = mb
    d%global_layer = 0
    d%n_active = 0
    d%active_workers = 0
    act_n = int(n_embd, c_size_t) * int(mb, c_size_t)
    out_n = int(n_embd, c_size_t) * int(mb, c_size_t)
    heap_bytes = dispatch_heap_bytes(n_embd, n_used, mb, n_workers)

    call checked_shmem_malloc(d, d%flag_cp,  'req_flag',   4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%act_cp,   'req_act',    act_n * 4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%nsel_cp,  'req_nsel',   4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%ids_cp,   'req_ids',    int(n_used, c_size_t) * 4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%wts_cp,   'req_wts',    int(n_used, c_size_t) * 4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%layer_cp, 'req_layer',  4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%rflag_cp, 'resp_flags', int(MAX_WORKERS, c_size_t) * 4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%rout_cp,  'resp_out',   out_n * int(n_workers, c_size_t) * 4_c_size_t, heap_bytes)

    ! Batch buffers: ntok + per-token routing
    call checked_shmem_malloc(d, d%ntok_cp,     'req_ntok',     4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%tok_nsel_cp, 'req_tok_nsel', int(mb, c_size_t) * 4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%tok_ids_cp,  'req_tok_ids',  int(n_used, c_size_t) * int(mb, c_size_t) * 4_c_size_t, heap_bytes)
    call checked_shmem_malloc(d, d%tok_wts_cp,  'req_tok_wts',  int(n_used, c_size_t) * int(mb, c_size_t) * 4_c_size_t, heap_bytes)

    call c_f_pointer(d%flag_cp,  d%req_flag, [1])
    call c_f_pointer(d%act_cp,   d%req_act, [n_embd * mb])
    call c_f_pointer(d%nsel_cp,  d%req_nsel, [1])
    call c_f_pointer(d%ids_cp,   d%req_ids, [n_used])
    call c_f_pointer(d%wts_cp,   d%req_wts, [n_used])
    call c_f_pointer(d%layer_cp, d%req_layer, [1])
    call c_f_pointer(d%rflag_cp, d%resp_flags, [MAX_WORKERS])
    call c_f_pointer(d%rout_cp,  d%resp_out, [n_embd * mb * n_workers])
    call c_f_pointer(d%ntok_cp,     d%req_ntok, [1])
    call c_f_pointer(d%tok_nsel_cp, d%req_tok_nsel, [mb])
    call c_f_pointer(d%tok_ids_cp,  d%req_tok_ids, [n_used * mb])
    call c_f_pointer(d%tok_wts_cp,  d%req_tok_wts, [n_used * mb])

    d%req_flag(1) = 0
    d%req_nsel(1) = 0
    d%req_ntok(1) = 0
    d%req_layer(1) = 0
    d%resp_flags = 0

    do w = 1, n_workers
      d%rflag_w_cps(w) = c_ptr_add(d%rflag_cp, int(w - 1, c_size_t) * 4_c_size_t)
    end do
    d%ready = .true.
  end subroutine

  subroutine dispatch_free(d)
    type(dispatch_t), intent(inout) :: d
    call free_shmem_ptr(d%flag_cp)
    call free_shmem_ptr(d%act_cp)
    call free_shmem_ptr(d%nsel_cp)
    call free_shmem_ptr(d%ids_cp)
    call free_shmem_ptr(d%wts_cp)
    call free_shmem_ptr(d%layer_cp)
    call free_shmem_ptr(d%rflag_cp)
    call free_shmem_ptr(d%rout_cp)
    call free_shmem_ptr(d%ntok_cp)
    call free_shmem_ptr(d%tok_nsel_cp)
    call free_shmem_ptr(d%tok_ids_cp)
    call free_shmem_ptr(d%tok_wts_cp)
    nullify(d%req_flag, d%req_nsel, d%req_ids, d%req_layer)
    nullify(d%req_ntok, d%req_tok_nsel, d%req_tok_ids, d%req_tok_wts)
    nullify(d%req_act, d%req_wts, d%resp_flags, d%resp_out)
    d%rflag_w_cps = c_null_ptr
    d%n_active = 0
    d%active_workers = 0
    d%ready = .false.
  end subroutine

  subroutine validate_dispatch_config(n_workers, n_embd, n_used)
    integer, intent(in) :: n_workers, n_embd, n_used

    if (n_workers < 1 .or. n_workers > MAX_WORKERS) then
      if (shmem_my_pe() == 0) then
        write(error_unit, '(a,i0,a,i0,a)') &
             'dispatch_init: n_workers=', n_workers, &
             ' is outside the supported range 1..', MAX_WORKERS, &
             ' (response arrays are fixed-size).'
      end if
      error stop 'dispatch_init invalid n_workers'
    end if

    if (n_embd < 1) then
      if (shmem_my_pe() == 0) then
        write(error_unit, '(a,i0,a)') &
             'dispatch_init: n_embd=', n_embd, ' must be positive.'
      end if
      error stop 'dispatch_init invalid n_embd'
    end if

    if (n_used < 1) then
      if (shmem_my_pe() == 0) then
        write(error_unit, '(a,i0,a)') &
             'dispatch_init: n_used=', n_used, ' must be positive.'
      end if
      error stop 'dispatch_init invalid n_used'
    end if

    if (int(n_embd, c_size_t) * int(MAX_WORKERS, c_size_t) > int(huge(0), c_size_t)) then
      if (shmem_my_pe() == 0) then
        write(error_unit, '(a,i0,a,i0,a)') &
             'dispatch_init: n_embd=', n_embd, &
             ' is too large for resp_out shape with MAX_WORKERS=', MAX_WORKERS, '.'
      end if
      error stop 'dispatch_init n_embd overflow'
    end if
  end subroutine

  integer(c_size_t) function dispatch_heap_bytes(n_embd, n_used, mb, nw) result(nbytes)
    integer, intent(in) :: n_embd, n_used, mb
    integer, intent(in), optional :: nw
    integer(c_size_t) :: mb_sz, nw_sz
    mb_sz = int(mb, c_size_t)
    nw_sz = int(MAX_WORKERS, c_size_t)
    if (present(nw)) nw_sz = int(nw, c_size_t)
    nbytes = 0_c_size_t
    nbytes = nbytes + 4_c_size_t                                    ! req_flag
    nbytes = nbytes + int(n_embd, c_size_t) * mb_sz * 4_c_size_t   ! req_act (C tokens)
    nbytes = nbytes + 4_c_size_t                                    ! req_nsel
    nbytes = nbytes + int(n_used, c_size_t) * 4_c_size_t           ! req_ids
    nbytes = nbytes + int(n_used, c_size_t) * 4_c_size_t           ! req_wts
    nbytes = nbytes + 4_c_size_t                                    ! req_layer
    nbytes = nbytes + int(MAX_WORKERS, c_size_t) * 4_c_size_t      ! resp_flags
    nbytes = nbytes + int(n_embd, c_size_t) * mb_sz * nw_sz * 4_c_size_t  ! resp_out
    nbytes = nbytes + 4_c_size_t                                    ! req_ntok
    nbytes = nbytes + mb_sz * 4_c_size_t                            ! req_tok_nsel
    nbytes = nbytes + int(n_used, c_size_t) * mb_sz * 4_c_size_t   ! req_tok_ids
    nbytes = nbytes + int(n_used, c_size_t) * mb_sz * 4_c_size_t   ! req_tok_wts
  end function

  subroutine checked_shmem_malloc(d, ptr, label, nbytes, heap_bytes)
    type(dispatch_t), intent(inout) :: d
    type(c_ptr), intent(out) :: ptr
    character(len=*), intent(in) :: label
    integer(c_size_t), intent(in) :: nbytes, heap_bytes

    ptr = shmem_malloc(nbytes)
    if (.not. c_associated(ptr)) then
      write(error_unit, '(a,i0,a,a,a,i0,a)') &
           'PE ', shmem_my_pe(), ': dispatch_init: shmem_malloc failed for ', &
           trim(label), ' (requested ', nbytes, ' bytes).'
      write(error_unit, '(a,i0,a)') &
           'dispatch_init: total symmetric heap requested by dispatch per PE is ', &
           heap_bytes, ' bytes; increase the OpenSHMEM symmetric heap/backing memory if this is near the configured limit.'
      call dispatch_free(d)
      error stop 'dispatch_init shmem_malloc failed'
    end if
  end subroutine

  subroutine free_shmem_ptr(ptr)
    type(c_ptr), intent(inout) :: ptr
    if (c_associated(ptr)) then
      call shmem_free(ptr)
      ptr = c_null_ptr
    end if
  end subroutine

  subroutine dispatch_send(d, h_norm, w_nsel, w_lids, w_wts, layer_id, &
       h_act_q8, act_bytes)
    type(dispatch_t), intent(inout) :: d
    real(real32), intent(in) :: h_norm(:)
    integer, intent(in) :: w_nsel(:), w_lids(:,:), layer_id
    real(real32), intent(in) :: w_wts(:,:)
    integer(1), intent(in), optional :: h_act_q8(*)
    integer(c_size_t), intent(in), optional :: act_bytes
    integer(c_int) :: fbuf(1), nsel_buf(1), layer_buf(1), ntok_buf(1)
    integer :: ww
    logical :: q8_mode

    d%global_layer = d%global_layer + 1
    d%n_active = 0
    d%active_workers = 0
    q8_mode = present(h_act_q8)
    if (q8_mode .neqv. present(act_bytes)) then
      error stop 'dispatch_send: q8 activation arguments must be provided together'
    end if
    if (q8_mode) then
      ntok_buf(1) = -1
    else
      ntok_buf(1) = 1
    end if
    do ww = 1, d%n_workers
      if (w_nsel(ww) > 0) then
        d%n_active = d%n_active + 1
        d%active_workers(d%n_active) = ww
        if (q8_mode) then
          call shmem_putmem_nbi(d%req_act, h_act_q8, act_bytes, int(ww, c_int))
        else
          call shmem_float_put_nbi(d%req_act, h_norm, &
               int(d%n_embd, c_size_t), int(ww, c_int))
        end if
        nsel_buf(1) = w_nsel(ww)
        call shmem_int_put(d%req_nsel, nsel_buf, 1_c_size_t, int(ww, c_int))
        call shmem_int_put_nbi(d%req_ids, w_lids(1:d%n_used, ww), &
             int(d%n_used, c_size_t), int(ww, c_int))
        call shmem_float_put_nbi(d%req_wts, w_wts(1:d%n_used, ww), &
             int(d%n_used, c_size_t), int(ww, c_int))
        layer_buf(1) = layer_id
        call shmem_int_put(d%req_layer, layer_buf, 1_c_size_t, int(ww, c_int))
        ! Reset ntok to 1 so workers use single-token path (not stale batch ntok)
        call shmem_int_put_nbi(d%req_ntok, ntok_buf, 1_c_size_t, int(ww, c_int))
      else if (shmem_my_pe() == 0) then
        call clear_inactive_response_slot(d, ww)
      end if
    end do
    call shmem_quiet()
    fbuf(1) = d%global_layer
    do ww = 1, d%n_active
      call shmem_int_put_nbi(d%req_flag, fbuf, 1_c_size_t, &
           int(d%active_workers(ww), c_int))
    end do
    call shmem_quiet()
  end subroutine

  subroutine dispatch_send_batch(d, h_act_q8, act_bytes, ntok, &
       pw_nsel, pw_ids, pw_wts, layer_id)
    type(dispatch_t), intent(inout) :: d
    integer(1), intent(in) :: h_act_q8(*)
    integer(c_size_t), intent(in) :: act_bytes
    integer, intent(in) :: ntok, layer_id
    integer, intent(in) :: pw_nsel(:,:)
    integer, intent(in) :: pw_ids(:,:)
    real(real32), intent(in) :: pw_wts(:,:)
    ! Persistent buffers for NBI puts (stack temporaries corrupt with nbi)
    integer(c_int), save :: fbuf(1), ntok_buf(1), layer_buf(1)
    integer :: ww
    integer(c_size_t) :: act_sz, nsel_sz, ids_sz

    nsel_sz = int(ntok, c_size_t)
    ids_sz = int(d%n_used, c_size_t) * int(ntok, c_size_t)

    d%global_layer = d%global_layer + 1
    d%n_active = d%n_workers
    do ww = 1, d%n_workers
      d%active_workers(ww) = ww
    end do

    ! All puts are non-blocking. One shmem_quiet before flag bump.
    ntok_buf(1) = ntok
    layer_buf(1) = layer_id
    do ww = 1, d%n_workers
      call shmem_putmem_nbi(d%req_act, h_act_q8, act_bytes, int(ww, c_int))
      call shmem_int_put_nbi(d%req_ntok, ntok_buf, 1_c_size_t, int(ww, c_int))
      call shmem_int_put_nbi(d%req_tok_nsel, pw_nsel(1,ww), nsel_sz, int(ww, c_int))
      call shmem_int_put_nbi(d%req_tok_ids, pw_ids(1,ww), ids_sz, int(ww, c_int))
      call shmem_float_put_nbi(d%req_tok_wts, pw_wts(1,ww), ids_sz, int(ww, c_int))
      call shmem_int_put_nbi(d%req_layer, layer_buf, 1_c_size_t, int(ww, c_int))
    end do
    call shmem_quiet()
    fbuf(1) = d%global_layer
    do ww = 1, d%n_active
      call shmem_int_put_nbi(d%req_flag, fbuf, 1_c_size_t, &
           int(d%active_workers(ww), c_int))
    end do
    call shmem_quiet()
  end subroutine

  subroutine clear_inactive_response_slot(d, worker_id)
    type(dispatch_t), intent(inout) :: d
    integer, intent(in) :: worker_id
    integer :: first, last

    first = (worker_id - 1) * d%n_embd + 1
    last = first + d%n_embd - 1
    d%resp_out(first:last) = 0.0_c_float
  end subroutine

  subroutine dispatch_wait(d, timeout_ms, ok)
    type(dispatch_t), intent(in) :: d
    integer, intent(in), optional :: timeout_ms
    logical, intent(out), optional :: ok
    integer :: ii, ww, limit_ms
    integer(int64) :: spin_count
    integer(c_int32_t), pointer :: rflag_w(:)
    integer(c_int32_t) :: target
    integer(c_int) :: ready
    integer(int64) :: start_count, count_rate
    real(real64) :: elapsed_ms

    if (present(ok)) ok = .true.
    limit_ms = DISPATCH_WAIT_DEFAULT_TIMEOUT_MS
    if (present(timeout_ms)) limit_ms = timeout_ms
    if (limit_ms <= 0) then
      call report_invalid_timeout(limit_ms)
      if (present(ok)) then
        ok = .false.
        return
      end if
      error stop 'dispatch_wait invalid timeout'
    end if

    call system_clock(start_count, count_rate)
    target = int(d%global_layer, c_int32_t)
    do ii = 1, d%n_active
      ww = d%active_workers(ii)
      call c_f_pointer(d%rflag_w_cps(ww), rflag_w, [1])
      spin_count = 0
      do
        ready = shmem_int32_test(rflag_w(1), SHMEM_CMP_GE, target)
        if (ready /= 0) exit
        spin_count = spin_count + 1
        if (mod(spin_count, 1024_int64) /= 0_int64) cycle
        if (dispatch_wait_expired(start_count, count_rate, limit_ms, elapsed_ms)) then
          call report_dispatch_timeout(d, ww, rflag_w(1), target, elapsed_ms, limit_ms)
          if (present(ok)) then
            ok = .false.
            return
          end if
          error stop 'dispatch_wait timeout'
        end if
      end do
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

  logical function dispatch_wait_expired(start_count, count_rate, timeout_ms, elapsed_ms) result(expired)
    integer(int64), intent(in) :: start_count, count_rate
    integer, intent(in) :: timeout_ms
    real(real64), intent(out) :: elapsed_ms
    integer(int64) :: now_count

    if (count_rate <= 0_int64) then
      elapsed_ms = 0.0_real64
      expired = .false.
      return
    end if

    call system_clock(now_count)
    elapsed_ms = 1000.0_real64 * real(now_count - start_count, real64) / &
         real(count_rate, real64)
    expired = elapsed_ms >= real(timeout_ms, real64)
  end function

  subroutine report_invalid_timeout(timeout_ms)
    integer, intent(in) :: timeout_ms
    if (shmem_my_pe() == 0) then
      write(error_unit, '(a,i0,a)') &
           'dispatch_wait: timeout_ms=', timeout_ms, ' must be positive.'
    end if
  end subroutine

  subroutine report_dispatch_timeout(d, worker_id, observed, target, elapsed_ms, timeout_ms)
    type(dispatch_t), intent(in) :: d
    integer, intent(in) :: worker_id, timeout_ms
    integer(c_int32_t), intent(in) :: observed, target
    real(real64), intent(in) :: elapsed_ms
    integer :: ww

    write(error_unit, '(a,i0,a,f0.1,a,i0,a)') &
         'dispatch_wait: timeout waiting for worker PE ', worker_id, &
         ' after ', elapsed_ms, ' ms (limit ', timeout_ms, ' ms).'
    write(error_unit, '(a,i0,a,i0,a,i0,a,i0)') &
         'dispatch_wait: expected response flag >= ', target, &
         ', observed ', observed, ', global_layer ', d%global_layer, &
         ', n_workers ', d%n_workers
    write(error_unit, '(a)', advance='no') 'dispatch_wait: response flags:'
    do ww = 1, d%n_workers
      write(error_unit, '(1x,i0)', advance='no') d%resp_flags(ww)
    end do
    write(error_unit, *)
    write(error_unit, '(a)') &
         'dispatch_wait: worker may have crashed or stopped before publishing its response flag.'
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
