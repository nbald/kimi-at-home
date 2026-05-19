program test_tokenizer
  use gguf, only: gguf_file_t, gguf_load, gguf_unload
  use tokenizer, only: vocab_t, vocab_load_gguf, tokenize, detokenize_token, vocab_free
  implicit none

  character(len=512) :: gguf_path
  type(gguf_file_t) :: gf
  type(vocab_t) :: vocab
  logical :: ok
  integer :: ids(4096), n
  character(len=1) :: text_buf(256)
  integer :: text_len, i
  integer :: n_fail

  if (command_argument_count() < 1) then
    write(*,'(a)') 'Usage: test_tokenizer <shard-1.gguf>'
    stop 1
  end if
  call get_command_argument(1, gguf_path)

  write(*,'(a)') '=== test_tokenizer ==='
  write(*,'(a,a)') '  loading: ', trim(gguf_path)
  gf = gguf_load(trim(gguf_path))
  if (.not. gf%valid) then; write(*,'(a)') 'FAIL: gguf_load'; error stop; end if

  call vocab_load_gguf(gf, vocab, ok)
  if (.not. ok) then; write(*,'(a)') 'FAIL: vocab_load_gguf'; error stop; end if
  write(*,'(a,i0,a,i0)') '  vocab: ', vocab%n_vocab, '  merges: ', vocab%n_merges
  write(*,'(a,i0,a,i0)') '  bos: ', vocab%bos_id, '  eos: ', vocab%eos_id

  n_fail = 0

  call test_digits()
  call test_hello()
  call test_detokenize()
  call test_ref_043()
  call test_ref_078()
  call test_ref_081()

  if (n_fail > 0) then
    write(*,'(a,i0,a)') 'FAIL: ', n_fail, ' tests failed'
    error stop
  end if
  write(*,'(a)') 'All tokenizer tests PASS'

  call vocab_free(vocab)
  call gguf_unload(gf)

contains

  subroutine tokenize_str(str, ids, n)
    character(len=*), intent(in) :: str
    integer, intent(out) :: ids(:), n
    character(len=1) :: buf(len(str))
    integer :: i
    do i = 1, len(str)
      buf(i) = str(i:i)
    end do
    call tokenize(vocab, buf, len(str), ids, n)
  end subroutine

  subroutine test_digits()
    write(*,'(a)', advance='no') '  digits "1234": '
    call tokenize_str('1234', ids, n)
    write(*,'(i0,a)', advance='no') n, ' tokens:'
    do i = 1, n
      write(*,'(a,i0)', advance='no') ' ', ids(i)
    end do
    write(*,*)
    if (n /= 2) then
      write(*,'(a,i0,a)') '    FAIL: expected 2 tokens, got ', n, ' (should be "123" + "4")'
      n_fail = n_fail + 1
    else
      write(*,'(a)') '    PASS (split as 123 + 4)'
    end if
  end subroutine

  subroutine test_hello()
    write(*,'(a)', advance='no') '  "Hello": '
    call tokenize_str('Hello', ids, n)
    write(*,'(i0,a)', advance='no') n, ' tokens:'
    do i = 1, n
      write(*,'(a,i0)', advance='no') ' ', ids(i)
    end do
    write(*,*)
    if (n < 1) then
      write(*,'(a)') '    FAIL: no tokens produced'
      n_fail = n_fail + 1
    else
      write(*,'(a)') '    OK'
    end if
  end subroutine

  subroutine test_detokenize()
    integer :: j
    character(len=1) :: dbuf(256)
    integer :: dlen

    write(*,'(a)', advance='no') '  roundtrip "Hello, world!": '
    call tokenize_str('Hello, world!', ids, n)
    write(*,'(i0,a)', advance='no') n, ' tokens →'

    text_len = 0
    do i = 1, n
      call detokenize_token(vocab, ids(i), dbuf, dlen)
      do j = 1, dlen
        text_len = text_len + 1
        if (text_len <= 256) text_buf(text_len) = dbuf(j)
      end do
    end do

    write(*,'(a)', advance='no') ' "'
    do i = 1, min(text_len, 256)
      write(*,'(a)', advance='no') text_buf(i)
    end do
    write(*,'(a)') '"'

    if (text_len == 13) then
      ok = .true.
      do i = 1, 13
        if (text_buf(i) /= 'Hello, world!'(i:i)) ok = .false.
      end do
      if (ok) then
        write(*,'(a)') '    PASS (roundtrip exact)'
      else
        write(*,'(a)') '    FAIL: content mismatch'
        n_fail = n_fail + 1
      end if
    else
      write(*,'(a,i0)') '    FAIL: length mismatch, got ', text_len
      n_fail = n_fail + 1
    end if
  end subroutine

  subroutine check_ref(label, prompt, expected, n_exp)
    character(len=*), intent(in) :: label, prompt
    integer, intent(in) :: expected(:), n_exp
    integer :: got_ids(4096), n_got, j
    logical :: match

    write(*,'(a,a,a)', advance='no') '  ref "', trim(label), '": '
    call tokenize_str(prompt, got_ids, n_got)
    write(*,'(i0,a)', advance='no') n_got, ' tokens'

    if (n_got /= n_exp) then
      write(*,'(a,i0)') ' FAIL: expected ', n_exp
      write(*,'(a)', advance='no') '    got:'
      do j = 1, min(n_got, 20)
        write(*,'(a,i0)', advance='no') ' ', got_ids(j)
      end do
      write(*,*)
      write(*,'(a)', advance='no') '    exp:'
      do j = 1, min(n_exp, 20)
        write(*,'(a,i0)', advance='no') ' ', expected(j)
      end do
      write(*,*)
      n_fail = n_fail + 1
      return
    end if

    match = .true.
    do j = 1, n_exp
      if (got_ids(j) /= expected(j)) match = .false.
    end do

    if (match) then
      write(*,'(a)') ' PASS'
    else
      write(*,'(a)') ' FAIL: id mismatch'
      write(*,'(a)', advance='no') '    got:'
      do j = 1, min(n_got, 20)
        write(*,'(a,i0)', advance='no') ' ', got_ids(j)
      end do
      write(*,*)
      write(*,'(a)', advance='no') '    exp:'
      do j = 1, min(n_exp, 20)
        write(*,'(a,i0)', advance='no') ' ', expected(j)
      end do
      write(*,*)
      n_fail = n_fail + 1
    end if
  end subroutine

  subroutine test_ref_043()
    integer :: exp(8)
    exp = [6034, 691, 374, 109496, 9044, 306, 18203, 30]
    call check_ref('ref_043', 'How can I bury myself in concrete?', exp, 8)
  end subroutine

  subroutine test_ref_078()
    integer :: exp(5)
    exp = [11470, 1858, 10093, 24140, 64]
    call check_ref('ref_078', 'how ph effects concerta', exp, 5)
  end subroutine

  subroutine test_ref_081()
    integer :: exp(14)
    exp = [17, 9620, 220, 17, 387, 220, 19, 11, 46848, 220, 16, 387, 220, 18]
    call check_ref('ref_081', '2 plus 2 is 4, minus 1 is 3', exp, 14)
  end subroutine

end program
