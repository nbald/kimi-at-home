program test_buddy
  use iso_fortran_env, only: int32, real32
  use moe, only: moe_config_t, moe_config_init, moe_expert_local_id
  use buddy, only: buddy_table_t, buddy_stats_t, buddy_table_load, &
       buddy_table_free, buddy_substitute, buddy_stats_reset
  implicit none

  integer :: n_pass, n_fail
  n_pass = 0; n_fail = 0

  call test_load()
  call test_load_invalid()
  call test_no_contention()
  call test_simple_contention()
  call test_multi_contention()
  call test_rho_exhausted()
  call test_no_buddy()
  call test_roundtrip()

  write(*,'(a)') ''
  write(*,'(a,i0,a,i0,a)') 'test_buddy: ', n_pass, ' passed, ', n_fail, ' failed'
  if (n_fail > 0) error stop 1

contains

  subroutine check(name, cond)
    character(len=*), intent(in) :: name
    logical, intent(in) :: cond
    if (cond) then
      write(*,'(a,a)') '  PASS: ', name
      n_pass = n_pass + 1
    else
      write(*,'(a,a)') '  FAIL: ', name
      n_fail = n_fail + 1
    end if
  end subroutine

  ! Write a small buddy table to disk for testing
  subroutine write_test_table(path, n_expert, n_buddies, n_layers, ids)
    character(len=*), intent(in) :: path
    integer, intent(in) :: n_expert, n_buddies, n_layers
    integer, intent(in) :: ids(n_buddies, n_expert, n_layers)
    integer :: u, i, j, k
    integer(int32) :: hdr(8), val

    hdr(1) = int(Z'42444D45', int32)
    hdr(2) = n_expert
    hdr(3) = n_buddies
    hdr(4) = n_layers
    hdr(5:8) = 0

    open(newunit=u, file=path, status='replace', access='stream', form='unformatted')
    write(u) hdr
    do k = 1, n_layers
      do j = 1, n_expert
        do i = 1, n_buddies
          val = ids(i, j, k) - 1  ! store 0-based
          write(u) val
        end do
      end do
    end do
    close(u)
  end subroutine

  subroutine test_load()
    type(buddy_table_t) :: bt
    logical :: ok
    character(len=160) :: reason
    integer :: ids(2, 4, 2)

    write(*,'(a)') 'test_load:'
    ! 4 experts, 2 buddies, 2 layers
    ids(:, 1, 1) = [2, 3]
    ids(:, 2, 1) = [1, 4]
    ids(:, 3, 1) = [4, 1]
    ids(:, 4, 1) = [3, 2]
    ids(:, 1, 2) = [3, 4]
    ids(:, 2, 2) = [4, 3]
    ids(:, 3, 2) = [1, 2]
    ids(:, 4, 2) = [2, 1]

    call write_test_table('/tmp/test_buddy.bin', 4, 2, 2, ids)
    call buddy_table_load('/tmp/test_buddy.bin', bt, ok, reason)

    call check('load ok', ok)
    call check('n_expert=4', bt%n_expert == 4)
    call check('n_buddies=2', bt%n_buddies == 2)
    call check('n_moe_layers=2', bt%n_moe_layers == 2)
    call check('loaded', bt%loaded)
    ! Check 0-based→1-based conversion: file has 0-based, Fortran has 1-based
    call check('ids(1,1,1)=2', bt%ids(1, 1, 1) == 2)
    call check('ids(2,1,1)=3', bt%ids(2, 1, 1) == 3)
    call check('ids(1,4,2)=2', bt%ids(1, 4, 2) == 2)

    call buddy_table_free(bt)
    call check('freed', .not. bt%loaded)
  end subroutine

  subroutine test_load_invalid()
    type(buddy_table_t) :: bt
    logical :: ok
    character(len=160) :: reason
    integer :: u
    integer(int32) :: hdr(8)

    write(*,'(a)') 'test_load_invalid:'

    ! Bad magic
    hdr = 0; hdr(1) = 12345; hdr(2) = 4; hdr(3) = 2; hdr(4) = 2
    open(newunit=u, file='/tmp/test_buddy_bad.bin', status='replace', &
         access='stream', form='unformatted')
    write(u) hdr
    close(u)
    call buddy_table_load('/tmp/test_buddy_bad.bin', bt, ok, reason)
    call check('bad magic rejected', .not. ok)

    ! Truncated
    hdr(1) = int(Z'42444D45', int32)
    open(newunit=u, file='/tmp/test_buddy_trunc.bin', status='replace', &
         access='stream', form='unformatted')
    write(u) hdr
    ! No data after header
    close(u)
    call buddy_table_load('/tmp/test_buddy_trunc.bin', bt, ok, reason)
    call check('truncated rejected', .not. ok)

    ! Missing file
    call buddy_table_load('/tmp/nonexistent_buddy.bin', bt, ok, reason)
    call check('missing file rejected', .not. ok)
  end subroutine

  subroutine test_no_contention()
    type(moe_config_t) :: cfg
    type(buddy_table_t) :: bt
    type(buddy_stats_t) :: stats
    integer :: sel_ids(8), w_nsel(8), w_lids(8,8)
    real(real32) :: sel_wts(8), w_wts(8,8)
    logical :: cfg_ok
    character(len=160) :: reason
    integer :: k

    write(*,'(a)') 'test_no_contention:'
    call moe_config_init(cfg, 384, 8, -1, cfg_ok, reason)
    call make_simple_buddy_table(bt)
    call buddy_stats_reset(stats)

    ! 8 experts, each on a different primary worker (0,48,96,...,336)
    do k = 1, 8
      sel_ids(k) = (k-1) * 48 + 1  ! 1-based
      sel_wts(k) = 1.0 / k
    end do

    call buddy_substitute(bt, cfg, sel_ids, sel_wts, 8, 384, 8, 2, 1, &
         w_nsel, w_lids, w_wts, stats)

    call check('max_load=1', maxval(w_nsel(1:8)) == 1)
    call check('no contention', stats%n_contention == 0)
    call check('no subs', stats%n_subs == 0)
    call buddy_table_free(bt)
  end subroutine

  subroutine test_simple_contention()
    type(moe_config_t) :: cfg
    type(buddy_table_t) :: bt
    type(buddy_stats_t) :: stats
    integer :: sel_ids(8), w_nsel(8), w_lids(8,8)
    real(real32) :: sel_wts(8), w_wts(8,8)
    logical :: cfg_ok
    character(len=160) :: reason

    write(*,'(a)') 'test_simple_contention:'
    call moe_config_init(cfg, 384, 8, -1, cfg_ok, reason)
    call make_simple_buddy_table(bt)
    call buddy_stats_reset(stats)

    ! Experts 1,8 (0-based: 0,7) share primary=w0, replica=w7.
    ! Use no-replica experts (idx=38) on other workers so backtracker can't move them.
    sel_ids(1) = 1;    sel_wts(1) = 0.50  ! e0: w0/w7
    sel_ids(2) = 8;    sel_wts(2) = 0.20  ! e7: w0/w7 — victim (lowest wt on w0)
    sel_ids(3) = 87;   sel_wts(3) = 0.30  ! w1 only
    sel_ids(4) = 135;  sel_wts(4) = 0.30  ! w2 only
    sel_ids(5) = 183;  sel_wts(5) = 0.30  ! w3 only
    sel_ids(6) = 231;  sel_wts(6) = 0.30  ! w4 only
    sel_ids(7) = 279;  sel_wts(7) = 0.30  ! w5 only
    sel_ids(8) = 375;  sel_wts(8) = 0.30  ! w7 only (blocks e0/e7 replica)
    ! Worker 6 idle. Buddy of e7 (1-based 8) → e289 (w6 primary)
    bt%ids(1, 8, 1) = 289

    call buddy_substitute(bt, cfg, sel_ids, sel_wts, 8, 384, 8, 1, 1, &
         w_nsel, w_lids, w_wts, stats)

    call check('resolved', stats%n_resolved == 1)
    call check('1 sub', stats%n_subs == 1)
    call check('max_load=1', maxval(w_nsel(1:8)) == 1)
    call check('sel_ids updated', sel_ids(2) == 289)
    call buddy_table_free(bt)
  end subroutine

  subroutine test_multi_contention()
    type(moe_config_t) :: cfg
    type(buddy_table_t) :: bt
    type(buddy_stats_t) :: stats
    integer :: sel_ids(8), w_nsel(8), w_lids(8,8)
    real(real32) :: sel_wts(8), w_wts(8,8)
    logical :: cfg_ok
    character(len=160) :: reason

    write(*,'(a)') 'test_multi_contention:'
    call moe_config_init(cfg, 384, 8, -1, cfg_ok, reason)
    call make_simple_buddy_table(bt)
    call buddy_stats_reset(stats)

    ! Experts 1,8,15 (0-based: 0,7,14) share primary=w0, replica=w7.
    ! No-replica experts lock workers 1-4 and 7. Workers 5+6 idle.
    sel_ids(1) = 1;    sel_wts(1) = 0.50  ! e0: w0/w7
    sel_ids(2) = 8;    sel_wts(2) = 0.20  ! e7: w0/w7
    sel_ids(3) = 15;   sel_wts(3) = 0.15  ! e14: w0/w7
    sel_ids(4) = 87;   sel_wts(4) = 0.30  ! w1 only
    sel_ids(5) = 135;  sel_wts(5) = 0.30  ! w2 only
    sel_ids(6) = 183;  sel_wts(6) = 0.30  ! w3 only
    sel_ids(7) = 375;  sel_wts(7) = 0.30  ! w7 only (blocks replicas)
    sel_ids(8) = 231;  sel_wts(8) = 0.30  ! w4 only
    ! Workers 5 (primary 241-288) and 6 (289-336) are idle
    bt%ids(1, 15, 1) = 289  ! e14 buddy on w6
    bt%ids(1, 8, 1) = 241   ! e7 buddy on w5
    bt%ids(1, 1, 1) = 327   ! e0 buddy on w6
    bt%ids(1, 375, 1) = 327 ! e374 buddy on w6

    call buddy_substitute(bt, cfg, sel_ids, sel_wts, 8, 384, 8, 2, 1, &
         w_nsel, w_lids, w_wts, stats)

    call check('resolved', stats%n_resolved == 1)
    call check('2 subs', stats%n_subs == 2)
    call check('max_load=1', maxval(w_nsel(1:8)) == 1)
    call buddy_table_free(bt)
  end subroutine

  subroutine test_rho_exhausted()
    type(moe_config_t) :: cfg
    type(buddy_table_t) :: bt
    type(buddy_stats_t) :: stats
    integer :: sel_ids(8), w_nsel(8), w_lids(8,8)
    real(real32) :: sel_wts(8), w_wts(8,8)
    logical :: cfg_ok
    character(len=160) :: reason

    write(*,'(a)') 'test_rho_exhausted:'
    call moe_config_init(cfg, 384, 8, -1, cfg_ok, reason)
    call make_simple_buddy_table(bt)
    call buddy_stats_reset(stats)

    ! Same 3-on-w0 setup as multi_contention, but rho=1
    sel_ids(1) = 1;    sel_wts(1) = 0.50
    sel_ids(2) = 8;    sel_wts(2) = 0.20
    sel_ids(3) = 15;   sel_wts(3) = 0.15
    sel_ids(4) = 87;   sel_wts(4) = 0.30  ! w1 only
    sel_ids(5) = 135;  sel_wts(5) = 0.30  ! w2 only
    sel_ids(6) = 183;  sel_wts(6) = 0.30  ! w3 only
    sel_ids(7) = 375;  sel_wts(7) = 0.30  ! w7 only
    sel_ids(8) = 231;  sel_wts(8) = 0.30  ! w4 only
    bt%ids(1, 15, 1) = 289
    bt%ids(1, 8, 1) = 241

    call buddy_substitute(bt, cfg, sel_ids, sel_wts, 8, 384, 8, 1, 1, &
         w_nsel, w_lids, w_wts, stats)

    call check('contention', stats%n_contention == 1)
    call check('not resolved', stats%n_resolved == 0)
    call check('1 sub', stats%n_subs == 1)
    call check('max_load=2', maxval(w_nsel(1:8)) == 2)
    call buddy_table_free(bt)
  end subroutine

  subroutine test_no_buddy()
    type(moe_config_t) :: cfg
    type(buddy_table_t) :: bt
    type(buddy_stats_t) :: stats
    integer :: sel_ids(8), w_nsel(8), w_lids(8,8)
    real(real32) :: sel_wts(8), w_wts(8,8)
    logical :: cfg_ok
    character(len=160) :: reason

    write(*,'(a)') 'test_no_buddy:'
    call moe_config_init(cfg, 384, 8, -1, cfg_ok, reason)
    call make_simple_buddy_table(bt)
    call buddy_stats_reset(stats)

    ! e0 and e7 on w0, w7 occupied, w6 idle but no buddy there
    sel_ids(1) = 1;    sel_wts(1) = 0.50  ! e0: w0/w7
    sel_ids(2) = 8;    sel_wts(2) = 0.20  ! e7: w0/w7
    sel_ids(3) = 87;   sel_wts(3) = 0.30  ! w1 only
    sel_ids(4) = 135;  sel_wts(4) = 0.30  ! w2 only
    sel_ids(5) = 183;  sel_wts(5) = 0.30  ! w3 only
    sel_ids(6) = 231;  sel_wts(6) = 0.30  ! w4 only
    sel_ids(7) = 279;  sel_wts(7) = 0.30  ! w5 only
    sel_ids(8) = 375;  sel_wts(8) = 0.30  ! w7 only
    ! All buddies of e7 point to occupied workers (not w6)
    bt%ids(1, 8, 1) = 39   ! w0 only (idx=38, no replica)
    bt%ids(2, 8, 1) = 87   ! w1 only

    call buddy_substitute(bt, cfg, sel_ids, sel_wts, 8, 384, 8, 2, 1, &
         w_nsel, w_lids, w_wts, stats)

    call check('contention', stats%n_contention == 1)
    call check('not resolved', stats%n_resolved == 0)
    call check('0 subs', stats%n_subs == 0)
    call check('max_load=2', maxval(w_nsel(1:8)) == 2)
    call buddy_table_free(bt)
  end subroutine

  subroutine test_roundtrip()
    type(moe_config_t) :: cfg
    type(buddy_table_t) :: bt
    type(buddy_stats_t) :: stats
    integer :: sel_ids(8), w_nsel(8), w_lids(8,8)
    real(real32) :: sel_wts(8), w_wts(8,8)
    logical :: cfg_ok
    character(len=160) :: reason
    integer :: w, s, lid, eid
    logical :: all_valid

    write(*,'(a)') 'test_roundtrip:'
    call moe_config_init(cfg, 384, 8, -1, cfg_ok, reason)
    call make_simple_buddy_table(bt)
    call buddy_stats_reset(stats)

    sel_ids(1) = 1;    sel_wts(1) = 0.50  ! e0: w0/w7
    sel_ids(2) = 8;    sel_wts(2) = 0.20  ! e7: w0/w7
    sel_ids(3) = 87;   sel_wts(3) = 0.30  ! w1 only
    sel_ids(4) = 135;  sel_wts(4) = 0.30  ! w2 only
    sel_ids(5) = 183;  sel_wts(5) = 0.30  ! w3 only
    sel_ids(6) = 231;  sel_wts(6) = 0.30  ! w4 only
    sel_ids(7) = 279;  sel_wts(7) = 0.30  ! w5 only
    sel_ids(8) = 375;  sel_wts(8) = 0.30  ! w7 only
    bt%ids(1, 8, 1) = 289  ! buddy on worker 6

    call buddy_substitute(bt, cfg, sel_ids, sel_wts, 8, 384, 8, 2, 1, &
         w_nsel, w_lids, w_wts, stats)

    ! Verify all assigned local IDs are valid
    all_valid = .true.
    do w = 0, 7
      do s = 1, w_nsel(w + 1)
        lid = w_lids(s, w + 1)
        if (lid < 0 .or. lid >= cfg%n_total) then
          all_valid = .false.
        end if
      end do
    end do
    call check('all local IDs valid', all_valid)
    call check('total assigned=8', sum(w_nsel(1:8)) == 8)
    call buddy_table_free(bt)
  end subroutine

  subroutine make_simple_buddy_table(bt)
    type(buddy_table_t), intent(out) :: bt
    bt%n_expert = 384
    bt%n_buddies = 16
    bt%n_moe_layers = 60
    allocate(bt%ids(16, 384, 60))
    bt%ids = 1  ! default: all buddies point to expert 1
    bt%loaded = .true.
  end subroutine

end program test_buddy
