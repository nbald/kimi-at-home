program gen_buddy_table
  use iso_fortran_env, only: int32, real32, int64
  implicit none

  integer, parameter :: N_EXPERT = 384
  integer, parameter :: N_BUDDIES = 16
  integer, parameter :: TOP_K = 8
  integer(int32), parameter :: BUDDY_MAGIC = int(Z'42444D45', int32)

  character(len=512) :: csv_path, out_path
  integer :: n_moe_layers, n_rows
  integer :: u_csv, u_out, ios, il, i, j, b
  character(len=65536) :: line
  integer :: layer, pos_start
  real(real32) :: scores(N_EXPERT)
  integer :: top8(TOP_K)

  ! Per-layer co-activation matrices (all layers in memory)
  integer(int32), allocatable :: coact(:,:,:)  ! (N_EXPERT, N_EXPERT, n_moe_layers)
  integer(int32) :: layer_rows(60)
  real(real32) :: cond(N_EXPERT)
  integer :: ranked(N_EXPERT)
  integer(int32) :: hdr(8)
  character(len=65536) :: parse_buf

  if (command_argument_count() < 2) then
    write(*,'(a)') 'Usage: gen_buddy_table <routes.csv> <output.bin> [n_moe_layers]'
    write(*,'(a)') '  routes.csv: profiling CSV with 384 scores per row'
    write(*,'(a)') '  output.bin: binary buddy table'
    write(*,'(a)') '  n_moe_layers: default 60'
    stop 1
  end if
  call get_command_argument(1, csv_path)
  call get_command_argument(2, out_path)
  n_moe_layers = 60
  if (command_argument_count() >= 3) then
    block
      character(len=32) :: tmp
      call get_command_argument(3, tmp)
      read(tmp, *) n_moe_layers
    end block
  end if

  write(*,'(a,a)') 'Input:  ', trim(csv_path)
  write(*,'(a,a)') 'Output: ', trim(out_path)
  write(*,'(a,i0,a,i0,a,i0)') 'Config: ', N_EXPERT, ' experts, ', &
       N_BUDDIES, ' buddies, ', n_moe_layers, ' layers'
  flush(6)

  ! Allocate co-activation matrices for all layers
  allocate(coact(N_EXPERT, N_EXPERT, n_moe_layers))
  coact = 0
  layer_rows = 0

  ! Single pass over CSV
  write(*,'(a)') 'Pass 1: reading CSV and building co-activation matrices...'; flush(6)
  open(newunit=u_csv, file=trim(csv_path), status='old', action='read', iostat=ios)
  if (ios /= 0) then
    write(*,'(a)') 'ERROR: cannot open CSV'; stop 1
  end if
  read(u_csv, '(a)', iostat=ios) line  ! skip header

  n_rows = 0
  do
    read(u_csv, '(a)', iostat=ios) line
    if (ios /= 0) exit
    call parse_csv_row(line, layer, scores, parse_buf)
    if (layer < 1 .or. layer > n_moe_layers) cycle

    call find_top8(scores, top8)
    n_rows = n_rows + 1
    layer_rows(layer) = layer_rows(layer) + 1

    do i = 1, TOP_K
      do j = i + 1, TOP_K
        coact(top8(i), top8(j), layer) = coact(top8(i), top8(j), layer) + 1
        coact(top8(j), top8(i), layer) = coact(top8(j), top8(i), layer) + 1
      end do
    end do

    if (mod(n_rows, 1000000) == 0) then
      write(*,'(a,i0,a)') '  ', n_rows, ' rows...'
      flush(6)
    end if
  end do
  close(u_csv)
  write(*,'(a,i0,a)') '  total: ', n_rows, ' rows'; flush(6)

  ! Write buddy table
  write(*,'(a)') 'Pass 2: computing buddy tables...'; flush(6)
  open(newunit=u_out, file=trim(out_path), status='replace', &
       access='stream', form='unformatted')
  hdr(1) = BUDDY_MAGIC
  hdr(2) = N_EXPERT
  hdr(3) = N_BUDDIES
  hdr(4) = n_moe_layers
  hdr(5:8) = 0
  write(u_out) hdr

  do il = 1, n_moe_layers
    do i = 1, N_EXPERT
      do j = 1, N_EXPERT
        if (j == i) then
          cond(j) = 0.0
        else
          cond(j) = real(coact(j, i, il) + 1, real32)
        end if
      end do
      cond = cond / sum(cond)
      call argsort_desc(cond, N_EXPERT, ranked)
      do b = 1, N_BUDDIES
        write(u_out) int(ranked(b) - 1, int32)
      end do
    end do
    if (mod(il, 10) == 0 .or. il == 1 .or. il == n_moe_layers) then
      write(*,'(a,i0,a,i0,a,i0,a)') '  layer ', il, '/', n_moe_layers, &
           ' (', layer_rows(il), ' rows)'
      flush(6)
    end if
  end do

  close(u_out)
  deallocate(coact)
  block
    integer(int64) :: fsize
    inquire(file=trim(out_path), size=fsize)
    write(*,'(a,i0,a)') 'Done. Output: ', fsize, ' bytes'
  end block

contains

  subroutine parse_csv_row(line, layer, scores, buf)
    character(len=*), intent(in) :: line
    integer, intent(out) :: layer
    real(real32), intent(out) :: scores(N_EXPERT)
    character(len=*), intent(inout) :: buf

    integer :: p, c, line_len, ios, blen

    line_len = len_trim(line)
    p = index(line, ',')
    if (p == 0) then; layer = -1; return; end if
    c = index(line(p+1:), ',')
    if (c == 0) then; layer = -1; return; end if
    p = p + c
    c = index(line(p+1:), ',')
    if (c == 0) then; layer = -1; return; end if
    read(line(p+1:p+c-1), *, iostat=ios) layer
    if (ios /= 0) then; layer = -1; return; end if
    p = p + c
    blen = line_len - p
    buf(1:blen) = line(p+1:line_len)
    do ios = 1, blen
      if (buf(ios:ios) == ',') buf(ios:ios) = ' '
    end do
    read(buf(1:blen), *, iostat=ios) scores
  end subroutine

  subroutine find_top8(scores, top8)
    real(real32), intent(in) :: scores(N_EXPERT)
    integer, intent(out) :: top8(TOP_K)
    real(real32) :: vals(TOP_K)
    integer :: i, k, min_k
    real(real32) :: min_val

    vals = -huge(1.0_real32)
    top8 = 1
    do i = 1, N_EXPERT
      min_k = 1; min_val = vals(1)
      do k = 2, TOP_K
        if (vals(k) < min_val) then
          min_val = vals(k); min_k = k
        end if
      end do
      if (scores(i) > min_val) then
        vals(min_k) = scores(i)
        top8(min_k) = i
      end if
    end do
  end subroutine

  subroutine argsort_desc(arr, n, idx)
    real(real32), intent(in) :: arr(n)
    integer, intent(in) :: n
    integer, intent(out) :: idx(n)
    integer :: i, j, tmp
    real(real32) :: val_i, val_j

    do i = 1, n
      idx(i) = i
    end do
    ! Insertion sort (n=384, fast enough)
    do i = 2, n
      tmp = idx(i)
      val_i = arr(tmp)
      j = i - 1
      do while (j >= 1)
        val_j = arr(idx(j))
        if (val_j >= val_i) exit
        idx(j + 1) = idx(j)
        j = j - 1
      end do
      idx(j + 1) = tmp
    end do
  end subroutine

end program gen_buddy_table
