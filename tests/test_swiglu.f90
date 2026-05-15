program test_swiglu
  use iso_c_binding, only: c_f_pointer
  use iso_fortran_env, only: int8, int32, int64, real32, real64
  use gguf
  use quant, only: q4_0_row_bytes, Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE
  use worker
  implicit none

  character(len=512) :: path

  call test_synthetic_swiglu()

  if (command_argument_count() >= 1) then
    call get_command_argument(1, path)
    call test_real_k2_swiglu(trim(path))
  else
    write(*, '(a)') 'GGUF path not provided; skipped real SwiGLU check'
  end if

  write(*, '(a)') 'PASS'

contains

  subroutine test_synthetic_swiglu()
    integer, parameter :: n_embd = 128
    integer, parameter :: n_ff = 64
    integer :: gate_bytes, up_bytes, down_bytes
    integer(int8), allocatable, target :: gate_b(:), up_b(:), down_b(:)
    real(real32) :: x(n_embd), out_f32(n_embd), out_asm(n_embd)
    real(real32) :: maxdiff

    gate_bytes = q4_0_row_bytes(n_embd) * n_ff
    up_bytes = gate_bytes
    down_bytes = q4_0_row_bytes(n_ff) * n_embd

    allocate(gate_b(gate_bytes), up_b(up_bytes), down_b(down_bytes))
    call fill_q4(gate_b, 7)
    call fill_q4(up_b, 13)
    call fill_q4(down_b, 31)
    call fill_input(x, n_embd)

    call worker_swiglu_expert(gate_b, up_b, down_b, x, n_embd, n_ff, &
                              out_f32, WORKER_BACKEND_F32)
    call worker_swiglu_expert(gate_b, up_b, down_b, x, n_embd, n_ff, &
                              out_asm, WORKER_BACKEND_ASM)

    if (.not. any(out_f32 /= 0.0_real32)) then
      write(*, '(a)') 'FAIL: synthetic SwiGLU F32 output is all zero'
      error stop
    end if
    if (.not. any(out_asm /= 0.0_real32)) then
      write(*, '(a)') 'FAIL: synthetic SwiGLU ASM output is all zero'
      error stop
    end if

    maxdiff = maxval(abs(out_f32 - out_asm))
    write(*, '(a,es12.4)') '  synthetic SwiGLU max|f32-asm|: ', maxdiff
    if (maxdiff /= maxdiff .or. maxdiff > 1.0_real32) then
      write(*, '(a)') 'FAIL: f32 vs asm SwiGLU divergence too large (or NaN)'
      error stop
    end if

    write(*, '(a)') '  synthetic SwiGLU OK'
    deallocate(gate_b, up_b, down_b)
  end subroutine

  subroutine test_real_k2_swiglu(path)
    character(len=*), intent(in) :: path
    type(gguf_file_t) :: gf
    integer :: idx_gate, idx_up, idx_down
    integer :: n_embd, n_ff, expert_id
    integer(int64) :: gate_expert_bytes, up_expert_bytes, down_expert_bytes
    integer(int64) :: offset
    integer(int8), pointer :: gate_raw(:), up_raw(:), down_raw(:)
    real(real32), allocatable :: x(:), out_asm(:), out_f32(:)
    real(real32) :: maxdiff, out_norm
    integer(int64) :: t0, t1, trate
    real(real64) :: elapsed_ms

    gf = gguf_load(path)
    if (.not. gf%valid) error stop 'cannot open/parse GGUF'

    idx_gate = find_tensor(gf, 'blk.1.ffn_gate_exps.weight')
    idx_up   = find_tensor(gf, 'blk.1.ffn_up_exps.weight')
    idx_down = find_tensor(gf, 'blk.1.ffn_down_exps.weight')

    if (idx_gate == 0 .or. idx_up == 0 .or. idx_down == 0) then
      write(*, '(a)') 'Shard missing blk.1 expert tensors; skipped'
      call gguf_unload(gf)
      return
    end if

    n_embd = int(gf%tensors(idx_gate)%dims(1))
    n_ff   = int(gf%tensors(idx_gate)%dims(2))
    write(*, '(a,i0,a,i0)') '  K2.6 expert dims: n_embd=', n_embd, ' n_ff=', n_ff

    gate_expert_bytes = int(q4_0_row_bytes(n_embd), int64) * int(n_ff, int64)
    up_expert_bytes = gate_expert_bytes
    down_expert_bytes = int(q4_0_row_bytes(n_ff), int64) * int(n_embd, int64)

    expert_id = 1

    offset = int(expert_id, int64) * gate_expert_bytes
    call c_f_pointer(gguf_tensor_ptr(gf, int(idx_gate, int64)), gate_raw, &
                     [offset + gate_expert_bytes])
    gate_raw => gate_raw(offset+1 : offset+gate_expert_bytes)

    offset = int(expert_id, int64) * up_expert_bytes
    call c_f_pointer(gguf_tensor_ptr(gf, int(idx_up, int64)), up_raw, &
                     [offset + up_expert_bytes])
    up_raw => up_raw(offset+1 : offset+up_expert_bytes)

    offset = int(expert_id, int64) * down_expert_bytes
    call c_f_pointer(gguf_tensor_ptr(gf, int(idx_down, int64)), down_raw, &
                     [offset + down_expert_bytes])
    down_raw => down_raw(offset+1 : offset+down_expert_bytes)

    allocate(x(n_embd), out_asm(n_embd), out_f32(n_embd))
    call fill_input(x, n_embd)

    call worker_swiglu_expert(gate_raw, up_raw, down_raw, x, n_embd, n_ff, &
                              out_asm, WORKER_BACKEND_ASM)

    call system_clock(count_rate=trate)
    call system_clock(t0)
    call worker_swiglu_expert(gate_raw, up_raw, down_raw, x, n_embd, n_ff, &
                              out_asm, WORKER_BACKEND_ASM)
    call system_clock(t1)
    elapsed_ms = real(t1 - t0, real64) / real(trate, real64) * 1.0d3

    out_norm = sqrt(sum(out_asm**2))
    write(*, '(a,es12.4)') '  ASM output L2 norm: ', out_norm
    write(*, '(a,f9.3,a)') '  ASM SwiGLU time:    ', elapsed_ms, ' ms'

    if (out_norm < 1.0e-6_real32) then
      write(*, '(a)') 'FAIL: real K2.6 SwiGLU output is near-zero'
      error stop
    end if
    if (out_norm > 1.0e6_real32) then
      write(*, '(a)') 'FAIL: real K2.6 SwiGLU output is unbounded'
      error stop
    end if

    call worker_swiglu_expert(gate_raw, up_raw, down_raw, x, n_embd, n_ff, &
                              out_f32, WORKER_BACKEND_F32)
    maxdiff = maxval(abs(out_f32 - out_asm))
    write(*, '(a,es12.4)') '  K2.6 SwiGLU max|f32-asm|: ', maxdiff
    if (maxdiff > 5.0_real32) then
      write(*, '(a)') 'FAIL: f32 vs asm SwiGLU divergence on real data'
      error stop
    end if

    write(*, '(a)') '  real K2.6 SwiGLU OK'
    deallocate(x, out_asm, out_f32)
    call gguf_unload(gf)
  end subroutine

  function find_tensor(gf, name) result(idx)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: name
    integer :: idx
    integer(int64) :: i
    idx = 0
    do i = 1, gf%n_tensors
      if (gf%tensors(i)%name == name) then
        idx = int(i)
        return
      end if
    end do
  end function

  subroutine fill_q4(blocks, seed)
    integer(int8), intent(out) :: blocks(:)
    integer, intent(in) :: seed
    integer :: i, pos
    pos = 1
    do while (pos + Q4_0_BLOCK_BYTES - 1 <= size(blocks))
      blocks(pos)   = int(z'00', int8)
      blocks(pos+1) = int(z'20', int8)
      do i = 3, Q4_0_BLOCK_BYTES
        blocks(pos+i-1) = int(mod((pos+i)*seed + 13, 256) - 128, int8)
      end do
      pos = pos + Q4_0_BLOCK_BYTES
    end do
  end subroutine

  subroutine fill_input(x, n)
    real(real32), intent(out) :: x(:)
    integer, intent(in) :: n
    integer :: i
    do i = 1, n
      x(i) = real(mod(i * 17, 257) - 128, real32) / 128.0_real32
    end do
  end subroutine

end program test_swiglu
