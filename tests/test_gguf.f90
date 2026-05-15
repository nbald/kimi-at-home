program test_gguf
  use gguf
  implicit none

  type(gguf_file_t) :: gf
  character(len=512) :: path
  integer(8) :: i
  integer :: idx
  character(len=:), allocatable :: arch, mname, prefix

  if (command_argument_count() < 1) then
    write(*, '(a)') 'Usage: test_gguf <path-to-gguf>'
    stop 1
  end if
  call get_command_argument(1, path)

  gf = gguf_load(trim(path))
  if (.not. gf%valid) then
    write(*, '(a)') 'FAIL: cannot open/parse file'
    stop 1
  end if

  write(*, '(a)')      '=== GGUF Header ==='
  write(*, '(a,i0)')   'Version:      ', gf%version
  write(*, '(a,i0)')   'Tensors:      ', gf%n_tensors
  write(*, '(a,i0)')   'Metadata KVs: ', gf%n_kv
  write(*, '(a,i0,a)') 'File size:    ', gf%file_size / (1024*1024), ' MiB'
  write(*, *)

  idx = gguf_find_key(gf, 'general.architecture')
  if (idx > 0) then
    arch = gf%kvs(idx)%val_str
    write(*, '(a,a)') 'Architecture: ', arch
    prefix = arch // '.'
  else
    write(*, '(a)') 'Architecture: (not found, assuming deepseek2)'
    prefix = 'deepseek2.'
  end if

  idx = gguf_find_key(gf, 'general.name')
  if (idx > 0) then
    mname = gf%kvs(idx)%val_str
    write(*, '(a,a)') 'Name:         ', mname
  end if

  write(*, *)
  write(*, '(a)') '=== Model Parameters ==='
  call show_u32(gf, prefix, 'embedding_length')
  call show_u32(gf, prefix, 'block_count')
  call show_u32(gf, prefix, 'expert_count')
  call show_u32(gf, prefix, 'expert_used_count')
  call show_u32(gf, prefix, 'expert_shared_count')
  call show_u32(gf, prefix, 'leading_dense_block_count')
  call show_u32(gf, prefix, 'attention.head_count')
  call show_u32(gf, prefix, 'attention.head_count_kv')
  call show_u32(gf, prefix, 'attention.kv_lora_rank')
  call show_u32(gf, prefix, 'attention.q_lora_rank')
  call show_u32(gf, prefix, 'attention.key_length')
  call show_u32(gf, prefix, 'attention.value_length')
  call show_u32(gf, prefix, 'vocab_size')
  call show_u32(gf, prefix, 'feed_forward_length')
  call show_f32(gf, prefix, 'rope.freq_base')

  write(*, *)
  write(*, '(a)') '=== Tensors (first 30) ==='
  do i = 1, min(gf%n_tensors, 30_8)
    call show_tensor(gf, i)
  end do
  if (gf%n_tensors > 30) &
    write(*, '(a,i0,a)') '... (', gf%n_tensors - 30, ' more)'

  call gguf_unload(gf)
  write(*, *)
  write(*, '(a)') 'PASS'

contains

  subroutine show_u32(gf, pfx, key)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: pfx, key
    integer :: idx
    character(len=:), allocatable :: full
    full = pfx // key
    idx = gguf_find_key(gf, full)
    if (idx > 0) &
      write(*, '(2x,a,a,i0)') full, ' = ', gf%kvs(idx)%val_u32
  end subroutine

  subroutine show_f32(gf, pfx, key)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: pfx, key
    integer :: idx
    character(len=:), allocatable :: full
    full = pfx // key
    idx = gguf_find_key(gf, full)
    if (idx > 0) &
      write(*, '(2x,a,a,es12.5)') full, ' = ', gf%kvs(idx)%val_f32
  end subroutine

  subroutine show_tensor(gf, i)
    type(gguf_file_t), intent(in) :: gf
    integer(8), intent(in) :: i
    integer :: nd
    integer(4) :: tt
    integer(8) :: d(4)

    nd = gf%tensors(i)%n_dims
    tt = gf%tensors(i)%ttype
    d  = gf%tensors(i)%dims

    select case (nd)
    case (1)
      write(*, '(2x,i5,2x,a48,2x,a,i0,a,4x,a)') &
        int(i-1), gf%tensors(i)%name, '[', d(1), ']', tstr(tt)
    case (2)
      write(*, '(2x,i5,2x,a48,2x,a,i0,a,i0,a,4x,a)') &
        int(i-1), gf%tensors(i)%name, '[', d(1), ', ', d(2), ']', tstr(tt)
    case (3)
      write(*, '(2x,i5,2x,a48,2x,a,i0,a,i0,a,i0,a,4x,a)') &
        int(i-1), gf%tensors(i)%name, '[', d(1), ', ', d(2), ', ', d(3), ']', tstr(tt)
    case default
      write(*, '(2x,i5,2x,a48,2x,i0,a)') int(i-1), gf%tensors(i)%name, nd, 'D'
    end select
  end subroutine

  function tstr(t) result(s)
    integer(4), intent(in) :: t
    character(len=6) :: s
    select case (t)
    case (0);  s = 'F32   '
    case (1);  s = 'F16   '
    case (2);  s = 'Q4_0  '
    case (3);  s = 'Q4_1  '
    case (6);  s = 'Q5_0  '
    case (7);  s = 'Q5_1  '
    case (8);  s = 'Q8_0  '
    case (9);  s = 'Q8_1  '
    case (10); s = 'Q2_K  '
    case (11); s = 'Q3_K  '
    case (12); s = 'Q4_K  '
    case (13); s = 'Q5_K  '
    case (14); s = 'Q6_K  '
    case (15); s = 'Q8_K  '
    case (30); s = 'BF16  '
    case default; write(s, '(a,i0)') '?', t
    end select
  end function

end program test_gguf
