program test_engine_cache
  use iso_fortran_env, only: int64
  use engine_cache, only: ENGINE_CACHE_HEADER_WORDS, ENGINE_CACHE_MAGIC, &
       ENGINE_CACHE_VERSION, engine_cache_hash, engine_cache_fill_header, &
       engine_cache_layout_from_params, engine_cache_validate_header, &
       engine_cache_layout_t
  use model, only: model_params_t
  implicit none

  type(model_params_t) :: params
  type(engine_cache_layout_t) :: layout, other
  integer(int64) :: words(ENGINE_CACHE_HEADER_WORDS)
  character(len=256) :: reason
  logical :: ok

  call kimi26_params(params)
  call engine_cache_layout_from_params(params, layout, ok, reason)
  call assert_true(ok, 'K2.6 layout should be valid: '//trim(reason))
  call assert_int(layout%n_moe_layers, 60, 'n_moe_layers')
  call assert_int(layout%kv_dim, 576, 'kv_dim')
  call assert_true(layout%payload_bytes > 0_int64, 'payload must be non-empty')
  call assert_true(layout%total_bytes > layout%payload_bytes, 'total includes header')

  call engine_cache_fill_header(layout, words, .true.)
  call assert_true(words(1) == ENGINE_CACHE_MAGIC, 'valid header writes magic')
  call assert_true(words(2) == ENGINE_CACHE_VERSION, 'valid header writes version')
  call assert_true(engine_cache_validate_header(words, layout%total_bytes, layout, reason), &
       'valid header should pass: '//trim(reason))

  words(1) = 0_int64
  call assert_false(engine_cache_validate_header(words, layout%total_bytes, layout, reason), &
       'bad magic must fail')
  call assert_contains(reason, 'magic', 'bad magic reason')

  call engine_cache_fill_header(layout, words, .true.)
  words(2) = ENGINE_CACHE_VERSION + 1_int64
  call assert_false(engine_cache_validate_header(words, layout%total_bytes, layout, reason), &
       'bad version must fail')
  call assert_contains(reason, 'version', 'bad version reason')

  call engine_cache_fill_header(layout, words, .true.)
  call assert_false(engine_cache_validate_header(words, layout%total_bytes - 8_int64, layout, reason), &
       'wrong file size must fail')
  call assert_contains(reason, 'size', 'bad size reason')

  call engine_cache_fill_header(layout, words, .true.)
  words(10) = 256_int64
  call assert_false(engine_cache_validate_header(words, layout%total_bytes, layout, reason), &
       'wrong expert count must fail')
  call assert_contains(reason, 'n_expert', 'bad n_expert reason')

  call engine_cache_fill_header(layout, words, .true.)
  params%n_expert_used = 6
  call engine_cache_layout_from_params(params, other, ok, reason)
  call assert_true(ok, 'alternate layout should still be internally valid')
  call assert_true(engine_cache_hash(other) /= engine_cache_hash(layout), &
       'layout hash must change with top-k/config')
  call assert_false(engine_cache_validate_header(words, other%total_bytes, other, reason), &
       'header from top-k=8 cache must fail for top-k=6 runtime')
  call assert_contains(reason, 'layout_hash', 'bad layout hash reason')

  call kimi26_params(params)
  call engine_cache_layout_from_params(params, layout, ok, reason)
  call engine_cache_fill_header(layout, words, .true.)
  params%gguf_hash = params%gguf_hash + 1_int64
  call engine_cache_layout_from_params(params, other, ok, reason)
  call assert_true(ok, 'model-hash alternate layout should be valid')
  call assert_true(engine_cache_hash(other) == engine_cache_hash(layout), &
       'layout hash should not change when only GGUF identity changes')
  call assert_false(engine_cache_validate_header(words, other%total_bytes, other, reason), &
       'header from one GGUF identity must fail for another')
  call assert_contains(reason, 'model_hash', 'bad model hash reason')

  call kimi26_params(params)
  call engine_cache_layout_from_params(params, layout, ok, reason)
  call engine_cache_fill_header(layout, words, .true.)
  params%vocab_size = params%vocab_size + 1
  call engine_cache_layout_from_params(params, other, ok, reason)
  call assert_true(ok, 'config-hash alternate layout should be valid')
  call assert_true(engine_cache_hash(other) == engine_cache_hash(layout), &
       'layout hash should not change when only non-layout config changes')
  call assert_true(other%config_hash /= layout%config_hash, &
       'config hash must change when non-layout model config changes')
  call assert_false(engine_cache_validate_header(words, other%total_bytes, other, reason), &
       'header from one model config must fail for another')
  call assert_contains(reason, 'config_hash', 'bad config hash reason')

  call kimi26_params(params)
  params%dense_lead = 2
  call engine_cache_layout_from_params(params, other, ok, reason)
  call assert_false(ok, 'unsupported dense_lead must fail')
  call assert_contains(reason, 'dense lead', 'dense_lead reason')

  write(*,'(a)') 'PASS test_engine_cache'

contains

  subroutine kimi26_params(p)
    type(model_params_t), intent(out) :: p
    p%n_embd = 7168
    p%n_layer = 61
    p%n_expert = 384
    p%n_expert_used = 8
    p%n_expert_shared = 1
    p%n_ff_exp = 2048
    p%n_ff_dense = 18432
    p%dense_lead = 1
    p%key_length = 576
    p%vocab_size = 163840
    p%kv_lora_rank = 512
    p%q_lora_rank = 1536
    p%n_head = 64
    p%n_head_kv = 1
    p%value_length = 512
    p%n_ctx_train = 262144
    p%n_ctx_orig_yarn = 4096
    p%rope_scaling_type = 'yarn'
    p%rope_theta = 50000.0
    p%rope_freq_base = 50000.0
    p%rope_scaling_factor = 64.0
    p%rope_freq_scale = 1.0 / 64.0
    p%yarn_ext_factor = 1.0
    p%yarn_attn_factor = 0.70627
    p%yarn_beta_fast = 32.0
    p%yarn_beta_slow = 1.0
    p%rope_yarn_log_mul = 1.0
    p%rope_attn_factor = 1.0
    p%rope_corr_dim_low = 8.0
    p%rope_corr_dim_high = 20.0
    p%rope_mscale = 1.4159
    p%rope_kq_mscale = 1.4159
    p%routed_scaling_factor = 2.446
    p%expert_gating_func = 1
    p%expert_weights_norm = 1
    p%n_expert_groups = 8
    p%n_group_used = 4
    p%gguf_hash = 123456789_int64
  end subroutine

  subroutine assert_true(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      write(*,'(a,a)') 'FAIL: ', trim(msg)
      error stop 1
    end if
  end subroutine

  subroutine assert_false(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    call assert_true(.not. cond, msg)
  end subroutine

  subroutine assert_int(got, expected, name)
    integer, intent(in) :: got, expected
    character(len=*), intent(in) :: name
    if (got /= expected) then
      write(*,'(a,a,a,i0,a,i0)') 'FAIL: ', trim(name), ' got ', got, &
           ' expected ', expected
      error stop 1
    end if
  end subroutine

  subroutine assert_contains(text, needle, name)
    character(len=*), intent(in) :: text, needle, name
    if (index(text, needle) == 0) then
      write(*,'(a,a,a,a,a,a)') 'FAIL: ', trim(name), ' reason "', &
           trim(text), '" does not contain "', trim(needle), '"'
      error stop 1
    end if
  end subroutine

end program test_engine_cache
