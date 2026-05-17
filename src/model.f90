module model
  use iso_c_binding
  use iso_fortran_env, only: int32, int64, real32
  use gguf
  implicit none
  private

  integer, parameter, public :: MODEL_MAX_SHARDS = 16
  integer, parameter :: MAX_TENSORS = 1200

  type, public :: model_params_t
    integer :: n_embd = 0
    integer :: n_layer = 0
    integer :: n_expert = 0
    integer :: n_expert_used = 0
    integer :: n_expert_shared = 0
    integer :: n_ff_exp = 0
    integer :: n_ff_dense = 0
    integer :: dense_lead = 0
    integer :: vocab_size = 0
    integer :: kv_lora_rank = 0
    integer :: q_lora_rank = 0
    integer :: n_head = 0
    integer :: n_head_kv = 0
    integer :: key_length = 0
    integer :: value_length = 0
    real(real32) :: rope_theta = 0.0
    real(real32) :: routed_scaling_factor = 1.0
    integer :: expert_gating_func = 0
    integer :: expert_weights_norm = 0
    integer :: n_expert_groups = 1
    integer :: n_group_used = 1
  end type

  type, public :: tensor_entry_t
    character(len=128) :: name = ''
    integer :: name_len = 0
    integer :: shard = 0
    integer(int64) :: tidx = 0
    integer :: n_dims = 0
    integer(int64) :: dims(4) = 0
    integer :: ttype = 0
  end type

  type, public :: model_t
    type(gguf_file_t) :: shards(MODEL_MAX_SHARDS)
    integer :: n_shards = 0
    type(model_params_t) :: params
    type(tensor_entry_t), allocatable :: tensors(:)
    integer :: n_tensors = 0
    logical :: loaded = .false.
  end type

  public :: model_load, model_unload, model_find_tensor, model_tensor_ptr
  public :: model_tensor_dims, model_tensor_type
  public :: model_tensor_location

contains

  function model_load(path_shard1) result(m)
    character(len=*), intent(in) :: path_shard1
    type(model_t) :: m
    character(len=512) :: shard_path
    integer :: s, n_split, prefix_len
    integer(int64) :: i
    type(gguf_file_t) :: gf

    call parse_split_pattern(path_shard1, prefix_len, n_split)
    if (n_split <= 0 .or. n_split > MODEL_MAX_SHARDS) then
      write(*, '(a)') 'model_load: cannot parse split pattern from filename'
      return
    end if

    m%n_shards = n_split
    allocate(m%tensors(MAX_TENSORS))

    do s = 1, n_split
      call make_shard_path(path_shard1, prefix_len, s, n_split, shard_path)
      gf = gguf_load(trim(shard_path))
      if (.not. gf%valid) then
        write(*, '(a,i0,a,a)') 'model_load: failed to open shard ', s, ': ', trim(shard_path)
        call model_unload(m)
        return
      end if
      m%shards(s) = gf

      do i = 1, gf%n_tensors
        m%n_tensors = m%n_tensors + 1
        if (m%n_tensors > MAX_TENSORS) then
          write(*, '(a,i0)') 'model_load: too many tensors, max=', MAX_TENSORS
          call model_unload(m)
          return
        end if
        m%tensors(m%n_tensors)%name = gf%tensors(i)%name
        m%tensors(m%n_tensors)%name_len = len_trim(gf%tensors(i)%name)
        m%tensors(m%n_tensors)%shard = s
        m%tensors(m%n_tensors)%tidx = i
        m%tensors(m%n_tensors)%n_dims = gf%tensors(i)%n_dims
        m%tensors(m%n_tensors)%dims = gf%tensors(i)%dims
        m%tensors(m%n_tensors)%ttype = gf%tensors(i)%ttype
      end do
    end do

    call extract_params(m)
    m%loaded = .true.

    write(*, '(a,i0,a,i0,a)') 'model_load: ', m%n_shards, ' shards, ', &
      m%n_tensors, ' tensors'
    write(*, '(a,i0,a,i0,a,i0,a,i0)') '  n_embd=', m%params%n_embd, &
      ' n_layer=', m%params%n_layer, ' n_expert=', m%params%n_expert, &
      ' n_expert_used=', m%params%n_expert_used
  end function

  subroutine model_unload(m)
    type(model_t), intent(inout) :: m
    integer :: s
    do s = 1, m%n_shards
      if (m%shards(s)%valid) call gguf_unload(m%shards(s))
    end do
    if (allocated(m%tensors)) deallocate(m%tensors)
    m%n_shards = 0
    m%n_tensors = 0
    m%loaded = .false.
  end subroutine

  function model_find_tensor(m, name) result(idx)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer :: idx, i, nlen
    nlen = len_trim(name)
    idx = 0
    do i = 1, m%n_tensors
      if (m%tensors(i)%name_len == nlen) then
        if (m%tensors(i)%name(1:nlen) == name(1:nlen)) then
          idx = i
          return
        end if
      end if
    end do
  end function

  function model_tensor_ptr(m, name) result(p)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    type(c_ptr) :: p
    integer :: idx, s
    integer(int64) :: tidx
    p = c_null_ptr
    idx = model_find_tensor(m, name)
    if (idx == 0) return
    s = m%tensors(idx)%shard
    tidx = m%tensors(idx)%tidx
    p = gguf_tensor_ptr(m%shards(s), tidx)
  end function

  function model_tensor_dims(m, idx) result(dims)
    type(model_t), intent(in) :: m
    integer, intent(in) :: idx
    integer(int64) :: dims(4)
    dims = m%tensors(idx)%dims
  end function

  function model_tensor_type(m, idx) result(tt)
    type(model_t), intent(in) :: m
    integer, intent(in) :: idx
    integer :: tt
    tt = m%tensors(idx)%ttype
  end function

  subroutine model_tensor_location(m, name, shard_fd, file_offset)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer, intent(out) :: shard_fd
    integer(int64), intent(out) :: file_offset
    integer :: idx, s
    integer(int64) :: tidx
    shard_fd = -1; file_offset = 0
    idx = model_find_tensor(m, name)
    if (idx == 0) return
    s = m%tensors(idx)%shard
    tidx = m%tensors(idx)%tidx
    shard_fd = m%shards(s)%mm%fd
    file_offset = m%shards(s)%data_offset + m%shards(s)%tensors(tidx)%offset
  end subroutine

  ! --- internal: split path parsing ---

  subroutine parse_split_pattern(path, prefix_len, n_split)
    character(len=*), intent(in) :: path
    integer, intent(out) :: prefix_len, n_split
    integer :: plen, of_pos, dash_pos, i
    character(len=5) :: num_str

    prefix_len = 0
    n_split = 0
    plen = len_trim(path)

    if (plen < 22) return
    if (path(plen-4:plen) /= '.gguf') return

    of_pos = 0
    do i = plen - 5, 1, -1
      if (path(i:i+3) == '-of-') then
        of_pos = i
        exit
      end if
    end do
    if (of_pos == 0) return

    num_str = path(of_pos+4 : of_pos+8)
    read(num_str, '(i5)', err=99) n_split

    dash_pos = 0
    do i = of_pos - 1, 1, -1
      if (path(i:i) == '-') then
        dash_pos = i
        exit
      end if
    end do
    if (dash_pos == 0) return

    prefix_len = dash_pos
    return
99  n_split = 0
  end subroutine

  subroutine make_shard_path(template, prefix_len, shard_num, n_split, out_path)
    character(len=*), intent(in) :: template
    integer, intent(in) :: prefix_len, shard_num, n_split
    character(len=512), intent(out) :: out_path
    character(len=5) :: snum, stot

    write(snum, '(i5.5)') shard_num
    write(stot, '(i5.5)') n_split
    out_path = template(1:prefix_len) // snum // '-of-' // stot // '.gguf'
  end subroutine

  ! --- internal: extract model params from shard 1 metadata ---

  subroutine extract_params(m)
    type(model_t), intent(inout) :: m
    type(gguf_file_t) :: gf
    integer :: idx
    character(len=:), allocatable :: pfx

    gf = m%shards(1)

    idx = gguf_find_key(gf, 'general.architecture')
    if (idx > 0) then
      pfx = trim(gf%kvs(idx)%val_str) // '.'
    else
      pfx = 'deepseek2.'
    end if

    call get_u32(gf, pfx // 'embedding_length', m%params%n_embd)
    call get_u32(gf, pfx // 'block_count', m%params%n_layer)
    call get_u32(gf, pfx // 'expert_count', m%params%n_expert)
    call get_u32(gf, pfx // 'expert_used_count', m%params%n_expert_used)
    call get_u32(gf, pfx // 'expert_shared_count', m%params%n_expert_shared)
    call get_u32(gf, pfx // 'leading_dense_block_count', m%params%dense_lead)
    call get_u32(gf, pfx // 'vocab_size', m%params%vocab_size)
    call get_u32(gf, pfx // 'feed_forward_length', m%params%n_ff_dense)
    call get_u32(gf, pfx // 'attention.head_count', m%params%n_head)
    call get_u32(gf, pfx // 'attention.head_count_kv', m%params%n_head_kv)
    call get_u32(gf, pfx // 'attention.kv_lora_rank', m%params%kv_lora_rank)
    call get_u32(gf, pfx // 'attention.q_lora_rank', m%params%q_lora_rank)
    call get_u32(gf, pfx // 'attention.key_length', m%params%key_length)
    call get_u32(gf, pfx // 'attention.value_length', m%params%value_length)
    call get_f32(gf, pfx // 'rope.freq_base', m%params%rope_theta)
    call get_f32(gf, pfx // 'expert_weights_scale', m%params%routed_scaling_factor)
    call get_u32(gf, pfx // 'expert_gating_func', m%params%expert_gating_func)
    call get_u32(gf, pfx // 'expert_weights_norm', m%params%expert_weights_norm)
    call get_u32(gf, pfx // 'expert_group_count', m%params%n_expert_groups)
    call get_u32(gf, pfx // 'expert_group_used_count', m%params%n_group_used)

    call infer_n_ff_exp(m)
  end subroutine

  subroutine get_u32(gf, key, val)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: key
    integer, intent(inout) :: val
    integer :: idx
    idx = gguf_find_key(gf, key)
    if (idx > 0) val = gf%kvs(idx)%val_u32
  end subroutine

  subroutine get_f32(gf, key, val)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: key
    real(real32), intent(inout) :: val
    integer :: idx
    idx = gguf_find_key(gf, key)
    if (idx > 0) val = gf%kvs(idx)%val_f32
  end subroutine

  subroutine infer_n_ff_exp(m)
    type(model_t), intent(inout) :: m
    integer :: idx
    idx = model_find_tensor(m, 'blk.1.ffn_gate_exps.weight')
    if (idx > 0) then
      m%params%n_ff_exp = int(m%tensors(idx)%dims(2))
    end if
  end subroutine

end module model
