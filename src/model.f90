module model
  use iso_c_binding
  use iso_fortran_env, only: error_unit, int32, int64, real32
  use gguf
  implicit none
  private

  integer, parameter, public :: MODEL_MAX_SHARDS = 16
  integer, parameter, public :: GGUF_TYPE_F32 = 0
  integer, parameter, public :: GGUF_TYPE_Q8_0 = 8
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
    integer :: n_ctx_train = 0
    integer :: n_ctx_orig_yarn = 0
    character(len=16) :: rope_scaling_type = 'linear'
    real(real32) :: rope_theta = 0.0
    real(real32) :: rope_freq_base = 10000.0
    real(real32) :: rope_scaling_factor = 0.0
    real(real32) :: rope_freq_scale = 1.0
    real(real32) :: yarn_ext_factor = -1.0
    real(real32) :: yarn_attn_factor = 1.0
    real(real32) :: yarn_beta_fast = 32.0
    real(real32) :: yarn_beta_slow = 1.0
    real(real32) :: rope_yarn_log_mul = 0.0
    real(real32) :: rope_attn_factor = 1.0
    real(real32) :: rope_corr_dim_low = 0.0
    real(real32) :: rope_corr_dim_high = 0.0
    real(real32) :: rope_mscale = 1.0
    real(real32) :: rope_kq_mscale = 1.0
    real(real32) :: routed_scaling_factor = 1.0
    integer :: expert_gating_func = 0
    integer :: expert_weights_norm = 0
    integer :: n_expert_groups = 1
    integer :: n_group_used = 1
    integer(int64) :: gguf_hash = 0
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

  public :: model_load, model_load_params, model_unload, model_find_tensor, model_tensor_ptr
  public :: model_tensor_dims, model_tensor_type
  public :: model_tensor_location
  public :: model_tensor_n_dims
  public :: model_check_f32_vector, model_check_f32_matrix, model_check_q8_matrix
  public :: model_require_f32_vector, model_require_f32_matrix, model_require_q8_matrix

contains

  function model_load(path_shard1) result(m)
    character(len=*), intent(in) :: path_shard1
    type(model_t) :: m
    character(len=512) :: shard_path
    integer :: s, n_split, prefix_len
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

      if (.not. append_shard_tensors(m, s, gf)) then
        call model_unload(m)
        return
      end if
    end do

    call extract_params(m)
    if (m%params%n_ff_exp <= 0) then
      do s = 2, n_split
        call make_shard_path(path_shard1, prefix_len, s, n_split, shard_path)
        call infer_n_ff_exp_from_shard(trim(shard_path), m%params%n_ff_exp)
        if (m%params%n_ff_exp > 0) exit
      end do
    end if
    m%params%gguf_hash = model_identity_hash(m)
    m%loaded = .true.

    write(*, '(a,i0,a,i0,a)') 'model_load: ', m%n_shards, ' shards, ', &
      m%n_tensors, ' tensors'
    write(*, '(a,i0,a,i0,a,i0,a,i0)') '  n_embd=', m%params%n_embd, &
      ' n_layer=', m%params%n_layer, ' n_expert=', m%params%n_expert, &
      ' n_expert_used=', m%params%n_expert_used
  end function

  function model_load_params(path_shard1) result(params)
    character(len=*), intent(in) :: path_shard1
    type(model_params_t) :: params
    type(model_t) :: m
    type(gguf_file_t) :: gf
    character(len=512) :: shard_path
    integer :: s, n_split, prefix_len

    call parse_split_pattern(path_shard1, prefix_len, n_split)
    if (n_split <= 0 .or. n_split > MODEL_MAX_SHARDS) then
      write(*, '(a)') 'model_load_params: cannot parse split pattern from filename'
      return
    end if

    allocate(m%tensors(MAX_TENSORS))
    m%n_shards = 1
    gf = gguf_load(trim(path_shard1))
    if (.not. gf%valid) then
      write(*, '(a,a)') 'model_load_params: failed to open shard: ', trim(path_shard1)
      call model_unload(m)
      return
    end if
    m%shards(1) = gf
    if (.not. append_shard_tensors(m, 1, gf)) then
      call model_unload(m)
      return
    end if
    call extract_params(m)

    if (m%params%n_ff_exp <= 0) then
      do s = 2, n_split
        call make_shard_path(path_shard1, prefix_len, s, n_split, shard_path)
        call infer_n_ff_exp_from_shard(trim(shard_path), m%params%n_ff_exp)
        if (m%params%n_ff_exp > 0) exit
      end do
    end if

    params = m%params
    ! This lightweight path intentionally does not compute the full split
    ! identity hash, because doing so requires retaining every shard index.
    params%gguf_hash = 0_int64
    call model_unload(m)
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

  function model_tensor_n_dims(m, idx) result(n_dims)
    type(model_t), intent(in) :: m
    integer, intent(in) :: idx
    integer :: n_dims
    if (idx < 1 .or. idx > m%n_tensors) then
      n_dims = 0
    else
      n_dims = m%tensors(idx)%n_dims
    end if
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

  function model_check_f32_vector(m, name, n, reason, out_idx) result(ok)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer, intent(in) :: n
    character(len=*), intent(out), optional :: reason
    integer, intent(out), optional :: out_idx
    logical :: ok
    integer :: idx, nd
    integer(int64) :: dims(4)

    ok = .false.
    if (present(out_idx)) out_idx = 0
    idx = model_find_tensor(m, name)
    if (idx == 0) then
      call model_set_reason(reason, 'tensor not found: '//trim(name))
      return
    end if

    if (m%tensors(idx)%ttype /= GGUF_TYPE_F32) then
      call write_reason_type(reason, name, m%tensors(idx)%ttype, GGUF_TYPE_F32)
      return
    end if

    nd = m%tensors(idx)%n_dims
    dims = m%tensors(idx)%dims
    if (nd /= 1 .or. dims(1) /= int(n, int64)) then
      call write_reason_shape_vector(reason, name, dims, nd, int(n, int64))
      return
    end if

    if (present(out_idx)) out_idx = idx
    ok = .true.
  end function

  function model_check_q8_matrix(m, name, n_cols, n_rows, reason, out_idx) result(ok)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer, intent(in) :: n_cols, n_rows
    character(len=*), intent(out), optional :: reason
    integer, intent(out), optional :: out_idx
    logical :: ok
    integer :: idx, nd, i
    integer(int64) :: dims(4), rows

    ok = .false.
    if (present(out_idx)) out_idx = 0
    idx = model_find_tensor(m, name)
    if (idx == 0) then
      call model_set_reason(reason, 'tensor not found: '//trim(name))
      return
    end if

    if (m%tensors(idx)%ttype /= GGUF_TYPE_Q8_0) then
      call write_reason_type(reason, name, m%tensors(idx)%ttype, GGUF_TYPE_Q8_0)
      return
    end if

    nd = m%tensors(idx)%n_dims
    dims = m%tensors(idx)%dims
    if (nd < 2 .or. nd > 4 .or. dims(1) /= int(n_cols, int64)) then
      call write_reason_shape_matrix(reason, name, dims, nd, int(n_cols, int64), int(n_rows, int64))
      return
    end if

    rows = 1_int64
    do i = 2, nd
      rows = rows * dims(i)
    end do
    if (rows /= int(n_rows, int64)) then
      call write_reason_shape_matrix(reason, name, dims, nd, int(n_cols, int64), int(n_rows, int64))
      return
    end if

    if (present(out_idx)) out_idx = idx
    ok = .true.
  end function

  function model_check_f32_matrix(m, name, n_cols, n_rows, reason, out_idx) result(ok)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer, intent(in) :: n_cols, n_rows
    character(len=*), intent(out), optional :: reason
    integer, intent(out), optional :: out_idx
    logical :: ok
    integer :: idx, nd, i
    integer(int64) :: dims(4), rows

    ok = .false.
    if (present(out_idx)) out_idx = 0
    idx = model_find_tensor(m, name)
    if (idx == 0) then
      call model_set_reason(reason, 'tensor not found: '//trim(name))
      return
    end if

    if (m%tensors(idx)%ttype /= GGUF_TYPE_F32) then
      call write_reason_type(reason, name, m%tensors(idx)%ttype, GGUF_TYPE_F32)
      return
    end if

    nd = m%tensors(idx)%n_dims
    dims = m%tensors(idx)%dims
    if (nd < 2 .or. nd > 4 .or. dims(1) /= int(n_cols, int64)) then
      call write_reason_shape_matrix(reason, name, dims, nd, int(n_cols, int64), int(n_rows, int64))
      return
    end if

    rows = 1_int64
    do i = 2, nd
      rows = rows * dims(i)
    end do
    if (rows /= int(n_rows, int64)) then
      call write_reason_shape_matrix(reason, name, dims, nd, int(n_cols, int64), int(n_rows, int64))
      return
    end if

    if (present(out_idx)) out_idx = idx
    ok = .true.
  end function

  subroutine model_require_f32_vector(m, name, n, p)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer, intent(in) :: n
    type(c_ptr), intent(out) :: p
    character(len=256) :: reason

    p = c_null_ptr
    if (.not. model_check_f32_vector(m, name, n, reason)) then
      write(error_unit,'(a,a)') 'FATAL: ', trim(reason)
      error stop 1
    end if
    p = model_tensor_ptr(m, name)
    if (.not. c_associated(p)) then
      write(error_unit,'(a,a)') 'FATAL: tensor has no data pointer: ', trim(name)
      error stop 1
    end if
  end subroutine

  subroutine model_require_f32_matrix(m, name, n_cols, n_rows, p)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer, intent(in) :: n_cols, n_rows
    type(c_ptr), intent(out) :: p
    character(len=256) :: reason

    p = c_null_ptr
    if (.not. model_check_f32_matrix(m, name, n_cols, n_rows, reason)) then
      write(error_unit,'(a,a)') 'FATAL: ', trim(reason)
      error stop 1
    end if
    p = model_tensor_ptr(m, name)
    if (.not. c_associated(p)) then
      write(error_unit,'(a,a)') 'FATAL: tensor has no data pointer: ', trim(name)
      error stop 1
    end if
  end subroutine

  subroutine model_require_q8_matrix(m, name, n_cols, n_rows, p)
    type(model_t), intent(in) :: m
    character(len=*), intent(in) :: name
    integer, intent(in) :: n_cols, n_rows
    type(c_ptr), intent(out) :: p
    character(len=256) :: reason

    p = c_null_ptr
    if (.not. model_check_q8_matrix(m, name, n_cols, n_rows, reason)) then
      write(error_unit,'(a,a)') 'FATAL: ', trim(reason)
      error stop 1
    end if
    p = model_tensor_ptr(m, name)
    if (.not. c_associated(p)) then
      write(error_unit,'(a,a)') 'FATAL: tensor has no data pointer: ', trim(name)
      error stop 1
    end if
  end subroutine

  subroutine model_set_reason(reason, msg)
    character(len=*), intent(out), optional :: reason
    character(len=*), intent(in) :: msg
    if (present(reason)) reason = msg
  end subroutine

  subroutine write_reason_type(reason, name, got, expected)
    character(len=*), intent(out), optional :: reason
    character(len=*), intent(in) :: name
    integer, intent(in) :: got, expected
    if (present(reason)) then
      write(reason,'(a,a,a,i0,a,i0)') 'tensor ', trim(name), &
        ' has wrong type: got ', got, ' expected ', expected
    end if
  end subroutine

  subroutine write_reason_shape_vector(reason, name, dims, nd, n)
    character(len=*), intent(out), optional :: reason
    character(len=*), intent(in) :: name
    integer(int64), intent(in) :: dims(4), n
    integer, intent(in) :: nd
    if (present(reason)) then
      write(reason,'(a,a,a,i0,a,4(i0,1x),a,i0)') 'tensor ', trim(name), &
        ' has wrong shape: ndims=', nd, ' dims=', dims, ' expected vector ', n
    end if
  end subroutine

  subroutine write_reason_shape_matrix(reason, name, dims, nd, n_cols, n_rows)
    character(len=*), intent(out), optional :: reason
    character(len=*), intent(in) :: name
    integer(int64), intent(in) :: dims(4), n_cols, n_rows
    integer, intent(in) :: nd
    if (present(reason)) then
      write(reason,'(a,a,a,i0,a,4(i0,1x),a,i0,a,i0)') 'tensor ', trim(name), &
        ' has wrong shape: ndims=', nd, ' dims=', dims, &
        ' expected matrix cols=', n_cols, ' rows=', n_rows
    end if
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

  logical function append_shard_tensors(m, s, gf) result(ok)
    type(model_t), intent(inout) :: m
    integer, intent(in) :: s
    type(gguf_file_t), intent(in) :: gf
    integer(int64) :: i

    ok = .false.
    do i = 1, gf%n_tensors
      m%n_tensors = m%n_tensors + 1
      if (m%n_tensors > MAX_TENSORS) then
        write(*, '(a,i0)') 'model_load: too many tensors, max=', MAX_TENSORS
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
    ok = .true.
  end function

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
    call get_u32(gf, pfx // 'context_length', m%params%n_ctx_train)
    call get_f32(gf, pfx // 'rope.freq_base', m%params%rope_freq_base)
    call get_str(gf, pfx // 'rope.scaling.type', m%params%rope_scaling_type)
    call get_f32(gf, pfx // 'rope.scaling.factor', m%params%rope_scaling_factor)
    if (m%params%rope_scaling_factor == 0.0) &
      call get_f32(gf, pfx // 'rope.scale_linear', m%params%rope_scaling_factor)
    m%params%n_ctx_orig_yarn = m%params%n_ctx_train
    call get_u32(gf, pfx // 'rope.scaling.original_context_length', &
         m%params%n_ctx_orig_yarn)
    call get_f32(gf, pfx // 'rope.scaling.attn_factor', m%params%rope_attn_factor)
    call get_f32(gf, pfx // 'rope.scaling.yarn_ext_factor', m%params%yarn_ext_factor)
    call get_f32(gf, pfx // 'rope.scaling.yarn_attn_factor', m%params%yarn_attn_factor)
    call get_f32(gf, pfx // 'rope.scaling.yarn_beta_fast', m%params%yarn_beta_fast)
    call get_f32(gf, pfx // 'rope.scaling.yarn_beta_slow', m%params%yarn_beta_slow)
    call get_f32(gf, pfx // 'rope.scaling.yarn_log_multiplier', &
         m%params%rope_yarn_log_mul)
    call get_f32(gf, pfx // 'expert_weights_scale', m%params%routed_scaling_factor)
    call get_u32(gf, pfx // 'expert_gating_func', m%params%expert_gating_func)
    call get_u32(gf, pfx // 'expert_weights_norm', m%params%expert_weights_norm)
    call get_u32(gf, pfx // 'expert_group_count', m%params%n_expert_groups)
    call get_u32(gf, pfx // 'expert_group_used_count', m%params%n_group_used)

    call finalize_rope_params(m%params, pfx)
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

  subroutine get_str(gf, key, val)
    type(gguf_file_t), intent(in) :: gf
    character(len=*), intent(in) :: key
    character(len=*), intent(inout) :: val
    integer :: idx
    idx = gguf_find_key(gf, key)
    if (idx > 0) val = gf%kvs(idx)%val_str
  end subroutine

  subroutine finalize_rope_params(p, pfx)
    type(model_params_t), intent(inout) :: p
    character(len=*), intent(in) :: pfx
    real(real32) :: factor, attn_factor_org, low, high

    if (p%rope_freq_base == 0.0) p%rope_freq_base = 10000.0
    p%rope_theta = p%rope_freq_base

    if (p%rope_scaling_factor /= 0.0) then
      p%rope_freq_scale = 1.0 / p%rope_scaling_factor
    else
      p%rope_freq_scale = 1.0
    end if

    if (trim(p%rope_scaling_type) == 'none') p%rope_freq_scale = 1.0

    if (p%yarn_ext_factor < 0.0) then
      if (trim(p%rope_scaling_type) == 'yarn') then
        p%yarn_ext_factor = 1.0
      else
        p%yarn_ext_factor = 0.0
      end if
    end if

    if (trim(pfx) == 'deepseek2.' .and. p%rope_yarn_log_mul /= 0.0) then
      ! llama.cpp cancels the DeepSeek2 converter's fixed 0.1 multiplier.
      p%rope_yarn_log_mul = p%rope_yarn_log_mul / 0.1
    end if

    factor = 1.0 / p%rope_freq_scale
    if (p%yarn_ext_factor /= 0.0) then
      if (p%rope_yarn_log_mul /= 0.0) then
        if (trim(pfx) == 'deepseek2.' .and. p%rope_yarn_log_mul /= 1.0) then
          p%yarn_attn_factor = 1.0
        else
          p%yarn_attn_factor = rope_get_mscale(factor, 1.0_real32) / &
                               rope_get_mscale(factor, p%rope_yarn_log_mul)
        end if
      else
        p%yarn_attn_factor = rope_get_mscale(factor, 1.0_real32)
      end if
      p%yarn_attn_factor = p%yarn_attn_factor / rope_get_mscale(factor, 1.0_real32)
    end if
    p%yarn_attn_factor = p%yarn_attn_factor * p%rope_attn_factor

    p%rope_mscale = p%yarn_attn_factor * rope_get_mscale(factor, 1.0_real32)
    attn_factor_org = p%rope_mscale
    p%rope_kq_mscale = attn_factor_org * rope_get_mscale(factor, p%rope_yarn_log_mul)

    call rope_corr_dims(p%key_length - p%kv_lora_rank, p%n_ctx_orig_yarn, &
         p%rope_freq_base, p%yarn_beta_fast, p%yarn_beta_slow, low, high)
    p%rope_corr_dim_low = low
    p%rope_corr_dim_high = high
  end subroutine

  pure function rope_get_mscale(scale, mscale) result(v)
    real(real32), intent(in) :: scale, mscale
    real(real32) :: v
    if (scale <= 1.0) then
      v = 1.0
    else
      v = 1.0 + 0.1 * mscale * log(scale)
    end if
  end function

  subroutine rope_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, &
       low, high)
    integer, intent(in) :: n_dims, n_ctx_orig
    real(real32), intent(in) :: freq_base, beta_fast, beta_slow
    real(real32), intent(out) :: low, high
    real(real32), parameter :: PI = 3.14159265358979323846
    real(real32) :: start_dim, end_dim

    if (n_dims <= 0 .or. n_ctx_orig <= 0 .or. freq_base <= 1.0) then
      low = 0.0
      high = 0.0
      return
    end if

    start_dim = real(n_dims, real32) * &
         log(real(n_ctx_orig, real32) / (beta_fast * 2.0 * PI)) / &
         (2.0 * log(freq_base))
    end_dim = real(n_dims, real32) * &
         log(real(n_ctx_orig, real32) / (beta_slow * 2.0 * PI)) / &
         (2.0 * log(freq_base))

    low = max(0.0_real32, real(floor(start_dim), real32))
    high = min(real(n_dims - 1, real32), real(ceiling(end_dim), real32))
  end subroutine

  subroutine infer_n_ff_exp(m)
    type(model_t), intent(inout) :: m
    integer :: idx
    idx = model_find_tensor(m, 'blk.1.ffn_gate_exps.weight')
    if (idx > 0) then
      m%params%n_ff_exp = int(m%tensors(idx)%dims(2))
    end if
  end subroutine

  subroutine infer_n_ff_exp_from_shard(path, n_ff_exp)
    character(len=*), intent(in) :: path
    integer, intent(inout) :: n_ff_exp
    type(gguf_file_t) :: gf
    integer(int64) :: i

    gf = gguf_load(path)
    if (.not. gf%valid) return
    do i = 1, gf%n_tensors
      if (gf%tensors(i)%name == 'blk.1.ffn_gate_exps.weight') then
        if (gf%tensors(i)%n_dims >= 2) n_ff_exp = int(gf%tensors(i)%dims(2))
        exit
      end if
    end do
    call gguf_unload(gf)
  end subroutine

  function model_identity_hash(m) result(h)
    type(model_t), intent(in) :: m
    integer(int64) :: h
    integer :: s, i, j

    h = int(Z'CBF29CE484222325', int64)
    call hash_add_i64(h, 1_int64)
    call hash_add_i64(h, int(m%n_shards, int64))
    call hash_add_i64(h, int(m%n_tensors, int64))

    do s = 1, m%n_shards
      call hash_add_i64(h, int(m%shards(s)%version, int64))
      call hash_add_i64(h, m%shards(s)%n_tensors)
      call hash_add_i64(h, m%shards(s)%n_kv)
      call hash_add_i64(h, m%shards(s)%file_size)
      call hash_add_i64(h, m%shards(s)%data_offset)

      do i = 1, int(m%shards(s)%n_kv)
        call hash_add_str(h, m%shards(s)%kvs(i)%key)
        call hash_add_i64(h, int(m%shards(s)%kvs(i)%vtype, int64))
        select case (m%shards(s)%kvs(i)%vtype)
        case (0, 1, 2, 3, 4, 5, 7)
          call hash_add_i64(h, int(m%shards(s)%kvs(i)%val_u32, int64))
        case (6)
          call hash_add_real32(h, m%shards(s)%kvs(i)%val_f32)
        case (8)
          if (allocated(m%shards(s)%kvs(i)%val_str)) then
            call hash_add_str(h, m%shards(s)%kvs(i)%val_str)
          else
            call hash_add_str(h, '')
          end if
        case (9)
          call hash_add_i64(h, int(m%shards(s)%kvs(i)%arr_type, int64))
          call hash_add_i64(h, m%shards(s)%kvs(i)%arr_n)
        case (10, 11)
          call hash_add_i64(h, m%shards(s)%kvs(i)%val_u64)
        case (12)
          call hash_add_real64(h, m%shards(s)%kvs(i)%val_f64)
        case default
          call hash_add_i64(h, -1_int64)
        end select
      end do
    end do

    do i = 1, m%n_tensors
      call hash_add_str(h, m%tensors(i)%name)
      call hash_add_i64(h, int(m%tensors(i)%shard, int64))
      call hash_add_i64(h, m%tensors(i)%tidx)
      call hash_add_i64(h, int(m%tensors(i)%n_dims, int64))
      do j = 1, 4
        call hash_add_i64(h, m%tensors(i)%dims(j))
      end do
      call hash_add_i64(h, int(m%tensors(i)%ttype, int64))
      if (m%tensors(i)%shard > 0) then
        call hash_add_i64(h, m%shards(m%tensors(i)%shard)%tensors(m%tensors(i)%tidx)%offset)
      end if
    end do
  end function

  subroutine hash_add_i64(h, v)
    integer(int64), intent(inout) :: h
    integer(int64), intent(in) :: v
    h = ieor(h, v)
    h = h * int(Z'100000001B3', int64)
  end subroutine

  subroutine hash_add_str(h, s)
    integer(int64), intent(inout) :: h
    character(len=*), intent(in) :: s
    integer :: i

    call hash_add_i64(h, int(len_trim(s), int64))
    do i = 1, len_trim(s)
      call hash_add_i64(h, int(iachar(s(i:i)), int64))
    end do
  end subroutine

  subroutine hash_add_real32(h, v)
    integer(int64), intent(inout) :: h
    real(real32), intent(in) :: v
    integer(int32) :: bits

    bits = transfer(v, bits)
    call hash_add_i64(h, int(bits, int64))
  end subroutine

  subroutine hash_add_real64(h, v)
    integer(int64), intent(inout) :: h
    real(8), intent(in) :: v
    integer(int64) :: bits

    bits = transfer(v, bits)
    call hash_add_i64(h, bits)
  end subroutine

end module model
