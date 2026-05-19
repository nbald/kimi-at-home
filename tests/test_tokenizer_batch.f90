program test_tokenizer_batch
  use gguf, only: gguf_file_t, gguf_load, gguf_unload
  use tokenizer, only: vocab_t, vocab_load_gguf, tokenize, vocab_free
  use iso_c_binding
  implicit none

  character(len=512) :: gguf_path, dir_path, count_str
  type(gguf_file_t) :: gf
  type(vocab_t) :: vocab
  logical :: ok
  integer :: n_files, idx, u, ios, flen
  integer :: ids(8192), n_tok, i
  character(len=600) :: filepath
  character(len=1), allocatable :: text_buf(:)


  if (command_argument_count() < 3) then
    write(*,'(a)') 'Usage: test_tokenizer_batch <gguf> <prompt_dir> <count>'
    stop 1
  end if
  call get_command_argument(1, gguf_path)
  call get_command_argument(2, dir_path)
  call get_command_argument(3, count_str)
  read(count_str, *) n_files

  gf = gguf_load(trim(gguf_path))
  if (.not. gf%valid) then; write(*,'(a)') 'FAIL: gguf_load'; error stop; end if

  call vocab_load_gguf(gf, vocab, ok)
  if (.not. ok) then; write(*,'(a)') 'FAIL: vocab_load'; error stop; end if

  do idx = 0, n_files - 1
    write(filepath, '(a,a,i4.4,a)') trim(dir_path), '/', idx, '.txt'

    inquire(file=trim(filepath), size=flen)
    if (flen <= 0) then
      write(*,'(a,i0,a,i0)') 'TOKENS ', idx, ' ', 0
      cycle
    end if

    if (allocated(text_buf)) deallocate(text_buf)
    allocate(text_buf(flen))

    open(newunit=u, file=trim(filepath), status='old', access='stream', &
         form='unformatted', iostat=ios)
    if (ios /= 0) then
      write(*,'(a,i0,a,i0)') 'TOKENS ', idx, ' ', 0
      cycle
    end if
    read(u) text_buf(1:flen)
    close(u)

    call tokenize(vocab, text_buf, flen, ids, n_tok)

    write(*,'(a,i0,a,i0)', advance='no') 'TOKENS ', idx, ' ', n_tok
    do i = 1, n_tok
      write(*,'(a,i0)', advance='no') ' ', ids(i)
    end do
    write(*,*)
  end do

  call vocab_free(vocab)
  call gguf_unload(gf)

end program
