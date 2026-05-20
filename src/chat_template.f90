module chat_template
  implicit none
  private

  public :: build_chat_text

contains

  subroutine build_chat_text(roles, contents, n_messages, system_msg, output, output_len)
    character(len=*), intent(in) :: roles(:)
    character(len=*), intent(in) :: contents(:)
    integer, intent(in) :: n_messages
    character(len=*), intent(in) :: system_msg
    character(len=*), intent(out) :: output
    integer, intent(out) :: output_len

    ! K2.6 Moonshot template:
    !   <|im_system|>system<|im_middle|>{system}<|im_end|>
    !   <|im_user|>user<|im_middle|>{content}<|im_end|>
    !   <|im_assistant|>assistant<|im_middle|>{content}<|im_end|>

    integer :: i, p
    character(len=16) :: role
    logical :: system_done

    p = 1
    output = ''
    system_done = .false.

    if (len_trim(system_msg) > 0) then
      call append('<|im_system|>system<|im_middle|>')
      call append_str(system_msg)
      call append('<|im_end|>')
      call append_nl()
      system_done = .true.
    end if

    do i = 1, n_messages
      role = trim(roles(i))

      select case (role)
      case ('system')
        if (.not. system_done) then
          call append('<|im_system|>system<|im_middle|>')
          call append_str(contents(i))
          call append('<|im_end|>')
          call append_nl()
          system_done = .true.
        end if
      case ('user')
        call append('<|im_user|>user<|im_middle|>')
        call append_str(contents(i))
        call append('<|im_end|>')
        call append_nl()
      case ('assistant')
        call append('<|im_assistant|>assistant<|im_middle|>')
        call append_str(contents(i))
        if (i < n_messages) then
          call append('<|im_end|>')
          call append_nl()
        end if
      end select
    end do

    if (n_messages > 0) then
      role = trim(roles(n_messages))
      if (role /= 'assistant') then
        call append('<|im_assistant|>assistant<|im_middle|>')
        call append_nl()
      end if
    end if

    output_len = p - 1

  contains
    subroutine append(str)
      character(len=*), intent(in) :: str
      integer :: sl
      sl = len(str)
      if (sl == 0) return
      if (p + sl - 1 > len(output)) return
      output(p:p+sl-1) = str
      p = p + sl
    end subroutine

    subroutine append_str(str)
      character(len=*), intent(in) :: str
      integer :: sl
      sl = len_trim(str)
      if (sl == 0) return
      if (p + sl - 1 > len(output)) return
      output(p:p+sl-1) = str(1:sl)
      p = p + sl
    end subroutine

    subroutine append_nl()
      if (p > len(output)) return
      output(p:p) = char(10)
      p = p + 1
    end subroutine
  end subroutine

end module chat_template
