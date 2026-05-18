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
