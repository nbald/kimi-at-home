module buddy
  use iso_fortran_env, only: int32, real32
  use moe, only: moe_config_t, moe_partition_routes, moe_expert_local_id
  implicit none
  private

  integer(int32), parameter :: BUDDY_MAGIC = int(Z'42444D45', int32)
  integer, parameter :: BUDDY_N_BUDDIES = 16

  type, public :: buddy_table_t
    integer, allocatable :: ids(:,:,:)  ! (n_buddies, n_expert, n_moe_layers)
    integer :: n_expert = 0
    integer :: n_buddies = 0
    integer :: n_moe_layers = 0
    logical :: loaded = .false.
  end type

  type, public :: buddy_stats_t
    integer :: n_contention = 0
    integer :: n_resolved = 0
    integer :: n_subs = 0
    real(real32) :: sum_score_ratio = 0.0
  end type

  public :: buddy_table_load, buddy_table_free
  public :: buddy_substitute
  public :: buddy_stats_reset, buddy_stats_print

contains

  subroutine buddy_table_load(path, bt, ok, reason)
    character(len=*), intent(in) :: path
    type(buddy_table_t), intent(out) :: bt
    logical, intent(out) :: ok
    character(len=*), intent(out) :: reason

    integer :: u, ios, i, j, k
    integer(int32) :: hdr(8)
    integer(int32) :: val

    ok = .false.
    reason = ''

    open(newunit=u, file=path, status='old', access='stream', &
         form='unformatted', iostat=ios)
    if (ios /= 0) then
      reason = 'cannot open file: '//trim(path)
      return
    end if

    read(u, iostat=ios) hdr
    if (ios /= 0) then
      reason = 'cannot read header'
      close(u); return
    end if

    if (hdr(1) /= BUDDY_MAGIC) then
      reason = 'bad magic'
      close(u); return
    end if

    bt%n_expert = hdr(2)
    bt%n_buddies = hdr(3)
    bt%n_moe_layers = hdr(4)

    if (bt%n_expert <= 0 .or. bt%n_buddies <= 0 .or. bt%n_moe_layers <= 0) then
      reason = 'invalid dimensions in header'
      close(u); return
    end if

    allocate(bt%ids(bt%n_buddies, bt%n_expert, bt%n_moe_layers))

    do k = 1, bt%n_moe_layers
      do j = 1, bt%n_expert
        do i = 1, bt%n_buddies
          read(u, iostat=ios) val
          if (ios /= 0) then
            reason = 'truncated data'
            deallocate(bt%ids)
            close(u); return
          end if
          bt%ids(i, j, k) = val + 1  ! 0-based file → 1-based Fortran
        end do
      end do
    end do

    close(u)
    bt%loaded = .true.
    ok = .true.
  end subroutine

  subroutine buddy_table_free(bt)
    type(buddy_table_t), intent(inout) :: bt
    if (allocated(bt%ids)) deallocate(bt%ids)
    bt%loaded = .false.
    bt%n_expert = 0
    bt%n_buddies = 0
    bt%n_moe_layers = 0
  end subroutine

  subroutine buddy_substitute(bt, cfg, sel_ids, sel_wts, n_used, &
       n_expert, n_workers, rho, layer, &
       w_nsel, w_lids, w_wts, stats, router_scores)
    type(buddy_table_t), intent(in) :: bt
    type(moe_config_t), intent(in) :: cfg
    integer, intent(inout) :: sel_ids(:)
    real(real32), intent(inout) :: sel_wts(:)
    integer, intent(in) :: n_used, n_expert, n_workers, rho, layer
    integer, intent(out) :: w_nsel(:)
    integer, intent(out) :: w_lids(:,:)
    real(real32), intent(out) :: w_wts(:,:)
    type(buddy_stats_t), intent(inout) :: stats
    real(real32), intent(in), optional :: router_scores(:)

    integer :: max_load, bw, k, b, iw, attempt, s
    integer :: victim_k, victim_eid, buddy_eid, lid
    real(real32) :: victim_wt
    integer :: n_on_bw, slot, vlid, pw
    logical :: ok_partition, already_selected

    call moe_partition_routes(cfg, sel_ids, sel_wts, n_used, &
         n_expert, n_workers, w_nsel, w_lids, w_wts, ok_partition)
    if (.not. ok_partition) return

    max_load = maxval(w_nsel(1:n_workers))
    if (max_load <= 1) return

    stats%n_contention = stats%n_contention + 1

    do attempt = 1, rho
      max_load = maxval(w_nsel(1:n_workers))
      if (max_load <= 1) exit

      bw = maxloc(w_nsel(1:n_workers), dim=1) - 1

      victim_k = 0
      victim_wt = huge(1.0_real32)
      do k = 1, n_used
        lid = moe_expert_local_id(cfg, n_workers, sel_ids(k) - 1, bw)
        if (lid < 0) cycle
        ! Verify this expert is actually assigned to bw
        n_on_bw = w_nsel(bw + 1)
        do slot = 1, n_on_bw
          if (w_lids(slot, bw + 1) == lid) then
            if (sel_wts(k) < victim_wt) then
              victim_k = k
              victim_wt = sel_wts(k)
              victim_eid = sel_ids(k)
            end if
            exit
          end if
        end do
      end do
      if (victim_k == 0) exit

      ! Scan buddies for one available on an idle worker
      buddy_eid = 0
      lid = -1
      iw = -1
      if (layer < 1 .or. layer > bt%n_moe_layers) exit
      if (victim_eid < 1 .or. victim_eid > bt%n_expert) exit

      do b = 1, bt%n_buddies
        buddy_eid = bt%ids(b, victim_eid, layer)
        if (buddy_eid < 1 .or. buddy_eid > n_expert) cycle
        ! Skip if this buddy is already in the selected set
        already_selected = .false.
        do k = 1, n_used
          if (sel_ids(k) == buddy_eid) then
            already_selected = .true.; exit
          end if
        end do
        if (already_selected) cycle
        ! Try primary worker first (avoids consuming a replica slot
        ! that another buddy may need as its only option).
        pw = (buddy_eid - 1) / cfg%n_primary   ! 0-based primary worker
        if (w_nsel(pw + 1) == 0) then
          lid = moe_expert_local_id(cfg, n_workers, buddy_eid - 1, pw)
          if (lid >= 0) then
            iw = pw
            goto 100
          end if
        end if
        ! Fall back: scan all idle workers for a replica placement.
        do k = 1, n_workers
          iw = k - 1  ! 0-based worker
          if (iw == pw) cycle  ! already tried
          if (w_nsel(k) /= 0) cycle  ! not idle
          lid = moe_expert_local_id(cfg, n_workers, buddy_eid - 1, iw)
          if (lid >= 0) goto 100  ! found
        end do
      end do
      exit  ! no buddy found on any idle worker

 100  continue
      ! Direct array manipulation: move expert from bottleneck to idle
      ! Remove victim from bottleneck worker
      n_on_bw = w_nsel(bw + 1)
      vlid = moe_expert_local_id(cfg, n_workers, victim_eid - 1, bw)
      do slot = 1, n_on_bw
        if (w_lids(slot, bw + 1) /= vlid) cycle
        do s = slot, n_on_bw - 1
          w_lids(s, bw + 1) = w_lids(s + 1, bw + 1)
          w_wts(s, bw + 1) = w_wts(s + 1, bw + 1)
        end do
        w_nsel(bw + 1) = n_on_bw - 1
        exit
      end do

      ! Add buddy to idle worker
      w_nsel(iw + 1) = w_nsel(iw + 1) + 1
      w_lids(w_nsel(iw + 1), iw + 1) = lid
      w_wts(w_nsel(iw + 1), iw + 1) = victim_wt

      ! Update sel_ids for logging
      sel_ids(victim_k) = buddy_eid

      stats%n_subs = stats%n_subs + 1
      if (present(router_scores)) then
        if (victim_eid >= 1 .and. victim_eid <= size(router_scores) .and. &
            buddy_eid >= 1 .and. buddy_eid <= size(router_scores) .and. &
            router_scores(victim_eid) > 0.0) then
          stats%sum_score_ratio = stats%sum_score_ratio + &
               router_scores(buddy_eid) / router_scores(victim_eid)
        end if
      end if
    end do

    max_load = maxval(w_nsel(1:n_workers))
    if (max_load <= 1) stats%n_resolved = stats%n_resolved + 1
  end subroutine

  subroutine buddy_stats_reset(s)
    type(buddy_stats_t), intent(out) :: s
    s%n_contention = 0
    s%n_resolved = 0
    s%n_subs = 0
    s%sum_score_ratio = 0.0
  end subroutine

  subroutine buddy_stats_print(s, n_layers)
    type(buddy_stats_t), intent(in) :: s
    integer, intent(in) :: n_layers
    real(real32) :: avg_rho, avg_score

    if (s%n_contention == 0) then
      write(*, '(a,i0,a)') '  buddy: 0/', n_layers, ' contention (perfect placement)'
      return
    end if
    avg_rho = real(s%n_subs, real32) / real(s%n_contention, real32)
    if (s%n_subs > 0) then
      avg_score = s%sum_score_ratio / real(s%n_subs, real32)
    else
      avg_score = 0.0
    end if
    write(*, '(a,i0,a,i0,a,i0,a,f4.1,a,f5.2)') &
         '  buddy: ', s%n_contention, '/', n_layers, &
         ' contention, ', s%n_resolved, ' resolved, avg_rho=', avg_rho, &
         ' score_ratio=', avg_score
  end subroutine

end module buddy
