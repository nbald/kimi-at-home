program test_model
  use iso_c_binding, only: c_associated, c_f_pointer, c_ptr
  use iso_fortran_env, only: int8, int64, real32
  use model
  implicit none

  character(len=512) :: path
  type(model_t) :: m
  type(model_params_t) :: meta_params

  if (command_argument_count() < 1) then
    write(*, '(a)') 'Usage: test_model <path-to-shard-1.gguf>'
    stop 1
  end if
  call get_command_argument(1, path)

  meta_params = model_load_params(trim(path))
  call check_light_params(meta_params)

  m = model_load(trim(path))
  if (.not. m%loaded) then
    write(*, '(a)') 'FAIL: model_load failed'
    error stop
  end if

  call check_params(m)
  call check_light_matches_full(meta_params, m%params)
  call check_tensor_lookup(m)
  call check_tensor_contracts(m)
  call check_tensor_data(m)

  call model_unload(m)
  if (m%loaded) then
    write(*, '(a)') 'FAIL: model still loaded after unload'
    error stop
  end if

  write(*, '(a)') 'PASS'

contains

  subroutine check_params(m)
    type(model_t), intent(in) :: m

    call assert_eq(m%params%n_embd, 7168, 'n_embd')
    call assert_eq(m%params%n_layer, 61, 'n_layer')
    call assert_eq(m%params%n_expert, 384, 'n_expert')
    call assert_eq(m%params%n_expert_used, 8, 'n_expert_used')
    call assert_eq(m%params%n_expert_shared, 1, 'n_expert_shared')
    call assert_eq(m%params%dense_lead, 1, 'dense_lead')
    call assert_eq(m%params%n_ff_exp, 2048, 'n_ff_exp')
    call assert_eq(m%params%n_ff_dense, 18432, 'n_ff_dense')
    call assert_eq(m%params%vocab_size, 163840, 'vocab_size')
    call assert_eq(m%params%kv_lora_rank, 512, 'kv_lora_rank')
    call assert_eq(m%params%q_lora_rank, 1536, 'q_lora_rank')
    call assert_eq(m%params%n_head, 64, 'n_head')
    call assert_eq(m%params%n_head_kv, 1, 'n_head_kv')
    call assert_eq(m%params%key_length, 576, 'key_length')
    call assert_eq(m%params%value_length, 512, 'value_length')
    if (m%params%gguf_hash == 0_int64) then
      write(*, '(a)') 'FAIL: gguf_hash was not populated'
      error stop
    end if

    if (abs(m%params%rope_theta - 50000.0) > 1.0) then
      write(*, '(a,es12.4)') 'FAIL: rope_theta = ', m%params%rope_theta
      error stop
    end if
    if (abs(m%params%rope_freq_base - 50000.0) > 1.0) then
      write(*, '(a,es12.4)') 'FAIL: rope_freq_base = ', m%params%rope_freq_base
      error stop
    end if
    if (abs(m%params%rope_freq_scale - 1.0/64.0) > 1.0e-6) then
      write(*, '(a,es12.4)') 'FAIL: rope_freq_scale = ', m%params%rope_freq_scale
      error stop
    end if
    call assert_eq(m%params%n_ctx_train, 262144, 'n_ctx_train')
    call assert_eq(m%params%n_ctx_orig_yarn, 4096, 'n_ctx_orig_yarn')
    if (trim(m%params%rope_scaling_type) /= 'yarn') then
      write(*, '(a,a)') 'FAIL: rope_scaling_type = ', trim(m%params%rope_scaling_type)
      error stop
    end if
    if (abs(m%params%yarn_ext_factor - 1.0) > 1.0e-6) then
      write(*, '(a,es12.4)') 'FAIL: yarn_ext_factor = ', m%params%yarn_ext_factor
      error stop
    end if
    if (abs(m%params%yarn_attn_factor - 0.70627) > 1.0e-4) then
      write(*, '(a,es12.4)') 'FAIL: yarn_attn_factor = ', m%params%yarn_attn_factor
      error stop
    end if
    if (abs(m%params%rope_yarn_log_mul - 1.0) > 1.0e-6) then
      write(*, '(a,es12.4)') 'FAIL: rope_yarn_log_mul = ', m%params%rope_yarn_log_mul
      error stop
    end if
    if (abs(m%params%rope_corr_dim_low - 8.0) > 1.0e-6 .or. &
        abs(m%params%rope_corr_dim_high - 20.0) > 1.0e-6) then
      write(*, '(a,2es12.4)') 'FAIL: rope_corr_dims = ', &
           m%params%rope_corr_dim_low, m%params%rope_corr_dim_high
      error stop
    end if
    if (abs(m%params%rope_mscale - 1.0) > 1.0e-4) then
      write(*, '(a,es12.4)') 'FAIL: rope_mscale = ', m%params%rope_mscale
      error stop
    end if
    if (abs(m%params%rope_kq_mscale - 1.4159) > 1.0e-3) then
      write(*, '(a,es12.4)') 'FAIL: rope_kq_mscale = ', m%params%rope_kq_mscale
      error stop
    end if

    write(*, '(a)') '  params OK'
  end subroutine

  subroutine check_light_params(p)
    type(model_params_t), intent(in) :: p

    call assert_eq(p%n_embd, 7168, 'light n_embd')
    call assert_eq(p%n_layer, 61, 'light n_layer')
    call assert_eq(p%n_expert, 384, 'light n_expert')
    call assert_eq(p%n_expert_used, 8, 'light n_expert_used')
    call assert_eq(p%n_ff_exp, 2048, 'light n_ff_exp')
    call assert_eq(p%vocab_size, 163840, 'light vocab_size')
    if (p%gguf_hash /= 0_int64) then
      write(*, '(a)') 'FAIL: lightweight params should not claim a full GGUF hash'
      error stop
    end if

    write(*, '(a)') '  lightweight params OK'
  end subroutine

  subroutine check_light_matches_full(light, full)
    type(model_params_t), intent(in) :: light, full

    call assert_eq(light%n_embd, full%n_embd, 'light/full n_embd')
    call assert_eq(light%n_layer, full%n_layer, 'light/full n_layer')
    call assert_eq(light%n_expert, full%n_expert, 'light/full n_expert')
    call assert_eq(light%n_expert_used, full%n_expert_used, 'light/full n_expert_used')
    call assert_eq(light%n_ff_exp, full%n_ff_exp, 'light/full n_ff_exp')
    call assert_eq(light%vocab_size, full%vocab_size, 'light/full vocab_size')
    call assert_eq(light%kv_lora_rank, full%kv_lora_rank, 'light/full kv_lora_rank')
    call assert_eq(light%key_length, full%key_length, 'light/full key_length')

    write(*, '(a)') '  lightweight/full params match'
  end subroutine

  subroutine check_tensor_lookup(m)
    type(model_t), intent(in) :: m
    integer :: idx
    integer(int64) :: dims(4)

    call assert_eq(m%n_shards, 14, 'n_shards')

    if (m%n_tensors < 1090 .or. m%n_tensors > 1200) then
      write(*, '(a,i0)') 'FAIL: unexpected n_tensors=', m%n_tensors
      error stop
    end if

    idx = model_find_tensor(m, 'token_embd.weight')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: token_embd.weight not found'
      error stop
    end if

    idx = model_find_tensor(m, 'output.weight')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: output.weight not found'
      error stop
    end if

    idx = model_find_tensor(m, 'blk.1.ffn_gate_exps.weight')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: blk.1.ffn_gate_exps.weight not found'
      error stop
    end if
    dims = model_tensor_dims(m, idx)
    call assert_eq(int(dims(1)), 7168, 'gate_exps dim1')
    call assert_eq(int(dims(2)), 2048, 'gate_exps dim2')
    call assert_eq(int(dims(3)), 384,  'gate_exps dim3')

    idx = model_find_tensor(m, 'blk.60.ffn_down_exps.weight')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: blk.60.ffn_down_exps.weight not found'
      error stop
    end if

    idx = model_find_tensor(m, 'blk.1.ffn_gate_inp.weight')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: blk.1.ffn_gate_inp.weight not found'
      error stop
    end if
    dims = model_tensor_dims(m, idx)
    call assert_eq(int(dims(1)), 7168, 'gate_inp dim1')
    call assert_eq(int(dims(2)), 384,  'gate_inp dim2')
    if (model_tensor_type(m, idx) /= 0) then
      write(*, '(a,i0)') 'FAIL: gate_inp should be F32, got type=', model_tensor_type(m, idx)
      error stop
    end if

    idx = model_find_tensor(m, 'blk.1.ffn_gate_shexp.weight')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: blk.1.ffn_gate_shexp.weight not found'
      error stop
    end if
    dims = model_tensor_dims(m, idx)
    call assert_eq(int(dims(1)), 7168, 'gate_shexp dim1')
    call assert_eq(int(dims(2)), 2048, 'gate_shexp dim2')

    idx = model_find_tensor(m, 'blk.1.ffn_down_shexp.weight')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: blk.1.ffn_down_shexp.weight not found'
      error stop
    end if
    dims = model_tensor_dims(m, idx)
    call assert_eq(int(dims(1)), 2048, 'down_shexp dim1')
    call assert_eq(int(dims(2)), 7168, 'down_shexp dim2')

    idx = model_find_tensor(m, 'blk.1.exp_probs_b.bias')
    if (idx == 0) then
      write(*, '(a)') 'FAIL: blk.1.exp_probs_b.bias not found'
      error stop
    end if
    dims = model_tensor_dims(m, idx)
    call assert_eq(int(dims(1)), 384, 'exp_probs_b dim1')

    idx = model_find_tensor(m, 'nonexistent.tensor')
    if (idx /= 0) then
      write(*, '(a)') 'FAIL: nonexistent tensor should return 0'
      error stop
    end if

    write(*, '(a,i0,a)') '  tensor lookup OK (', m%n_tensors, ' tensors indexed)'
  end subroutine

  subroutine check_tensor_contracts(m)
    type(model_t), intent(in) :: m
    character(len=256) :: reason
    integer :: idx

    if (.not. model_check_f32_vector(m, 'output_norm.weight', 7168, reason, idx)) then
      write(*, '(a,a)') 'FAIL: output_norm contract: ', trim(reason)
      error stop
    end if
    if (idx == 0) then
      write(*, '(a)') 'FAIL: output_norm contract did not return tensor index'
      error stop
    end if

    if (.not. model_check_q8_matrix(m, 'output.weight', 7168, 163840, reason)) then
      write(*, '(a,a)') 'FAIL: output.weight contract: ', trim(reason)
      error stop
    end if

    if (.not. model_check_q8_matrix(m, 'blk.1.attn_k_b.weight', 128, 512 * 64, reason)) then
      write(*, '(a,a)') 'FAIL: 3D attn_k_b contract: ', trim(reason)
      error stop
    end if

    if (.not. model_check_f32_matrix(m, 'blk.1.ffn_gate_inp.weight', 7168, 384, reason)) then
      write(*, '(a,a)') 'FAIL: gate_inp F32 matrix contract: ', trim(reason)
      error stop
    end if

    if (model_check_f32_vector(m, 'blk.1.ffn_gate_inp.weight', 7168 * 384, reason)) then
      write(*, '(a)') 'FAIL: matrix tensor accepted as F32 vector'
      error stop
    end if

    if (model_check_q8_matrix(m, 'output.weight', 7168, 163839, reason)) then
      write(*, '(a)') 'FAIL: output.weight accepted wrong row count'
      error stop
    end if

    if (model_check_f32_vector(m, 'nonexistent.tensor', 1, reason)) then
      write(*, '(a)') 'FAIL: missing tensor accepted by F32 contract'
      error stop
    end if

    write(*, '(a)') '  tensor contracts OK'
  end subroutine

  subroutine check_tensor_data(m)
    type(model_t), intent(in) :: m
    type(c_ptr) :: p
    real(real32), pointer :: fp(:)

    p = model_tensor_ptr(m, 'blk.1.ffn_gate_inp.weight')
    if (.not. c_associated(p)) then
      write(*, '(a)') 'FAIL: gate_inp tensor_ptr is null'
      error stop
    end if
    call c_f_pointer(p, fp, [7168 * 384])
    if (all(fp == 0.0_real32)) then
      write(*, '(a)') 'FAIL: gate_inp data is all zeros'
      error stop
    end if
    write(*, '(a,es12.4,a,es12.4)') '  gate_inp[1]=', fp(1), '  gate_inp[2]=', fp(2)

    p = model_tensor_ptr(m, 'blk.1.exp_probs_b.bias')
    if (.not. c_associated(p)) then
      write(*, '(a)') 'FAIL: exp_probs_b tensor_ptr is null'
      error stop
    end if
    call c_f_pointer(p, fp, [384])
    if (all(fp == 0.0_real32)) then
      write(*, '(a)') 'FAIL: exp_probs_b data is all zeros'
      error stop
    end if
    write(*, '(a,es12.4,a,es12.4)') '  exp_probs_b[1]=', fp(1), '  exp_probs_b[2]=', fp(2)

    p = model_tensor_ptr(m, 'nonexistent.tensor')
    if (c_associated(p)) then
      write(*, '(a)') 'FAIL: nonexistent tensor should return null ptr'
      error stop
    end if

    write(*, '(a)') '  tensor data access OK'
  end subroutine

  subroutine assert_eq(actual, expected, label)
    integer, intent(in) :: actual, expected
    character(len=*), intent(in) :: label
    if (actual /= expected) then
      write(*, '(a,a,a,i0,a,i0)') 'FAIL: ', label, ' = ', actual, ', expected ', expected
      error stop
    end if
  end subroutine

end program test_model
