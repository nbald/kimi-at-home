module engine_cache
  use iso_fortran_env, only: int32, int64, real32
  use model, only: model_params_t
  use quant, only: Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES
  implicit none
  private

  integer(int64), public, parameter :: ENGINE_CACHE_MAGIC = int(Z'454D494B', int64)
  integer(int64), public, parameter :: ENGINE_CACHE_VERSION = 3_int64
  integer, public, parameter :: ENGINE_CACHE_HEADER_SIZE = 256
  integer, public, parameter :: ENGINE_CACHE_HEADER_WORDS = ENGINE_CACHE_HEADER_SIZE / 8

  integer, parameter :: H_MAGIC = 1
  integer, parameter :: H_VERSION = 2
  integer, parameter :: H_HEADER_SIZE = 3
  integer, parameter :: H_TOTAL_BYTES = 4
  integer, parameter :: H_PAYLOAD_BYTES = 5
  integer, parameter :: H_LAYOUT_HASH = 6
  integer, parameter :: H_N_EMBD = 7
  integer, parameter :: H_N_FF_EXP = 8
  integer, parameter :: H_N_FF_DENSE = 9
  integer, parameter :: H_N_EXPERT = 10
  integer, parameter :: H_N_EXPERT_USED = 11
  integer, parameter :: H_N_EXPERT_SHARED = 12
  integer, parameter :: H_N_LAYERS = 13
  integer, parameter :: H_N_MOE_LAYERS = 14
  integer, parameter :: H_DENSE_LEAD = 15
  integer, parameter :: H_KV_DIM = 16
  integer, parameter :: H_Q8_BLOCK_SIZE = 17
  integer, parameter :: H_Q8_BLOCK_BYTES = 18
  integer, parameter :: H_SHEXP_GU_BYTES = 19
  integer, parameter :: H_SHEXP_D_BYTES = 20
  integer, parameter :: H_DENSE_GU_BYTES = 21
  integer, parameter :: H_DENSE_D_BYTES = 22
  integer, parameter :: H_NORM_BYTES = 23
  integer, parameter :: H_GATE_BYTES = 24
  integer, parameter :: H_PROBS_BYTES = 25
  integer, parameter :: H_MODEL_HASH = 26
  integer, parameter :: H_CONFIG_HASH = 27

  type, public :: engine_cache_layout_t
    integer :: n_embd = 0
    integer :: n_ff_exp = 0
    integer :: n_ff_dense = 0
    integer :: n_expert = 0
    integer :: n_expert_used = 0
    integer :: n_expert_shared = 0
    integer :: n_layers = 0
    integer :: n_moe_layers = 0
    integer :: dense_lead = 0
    integer :: kv_dim = 0
    integer :: nb_embd = 0
    integer :: nb_ff = 0
    integer :: nb_ff_dense = 0
    integer(int64) :: shexp_gu_bytes = 0
    integer(int64) :: shexp_d_bytes = 0
    integer(int64) :: dense_gu_bytes = 0
    integer(int64) :: dense_d_bytes = 0
    integer(int64) :: norm_bytes = 0
    integer(int64) :: gate_bytes = 0
    integer(int64) :: probs_bytes = 0
    integer(int64) :: payload_bytes = 0
    integer(int64) :: total_bytes = 0
    integer(int64) :: model_hash = 0
    integer(int64) :: config_hash = 0
  end type

  public :: engine_cache_layout_from_params
  public :: engine_cache_hash
  public :: engine_cache_config_hash
  public :: engine_cache_fill_header
  public :: engine_cache_validate_header

contains

  subroutine engine_cache_layout_from_params(params, layout, ok, reason)
    type(model_params_t), intent(in) :: params
    type(engine_cache_layout_t), intent(out) :: layout
    logical, intent(out) :: ok
    character(len=*), intent(out) :: reason

    layout%n_embd = params%n_embd
    layout%n_ff_exp = params%n_ff_exp
    layout%n_ff_dense = params%n_ff_dense
    layout%n_expert = params%n_expert
    layout%n_expert_used = params%n_expert_used
    layout%n_expert_shared = params%n_expert_shared
    layout%n_layers = params%n_layer
    layout%dense_lead = params%dense_lead
    layout%n_moe_layers = params%n_layer - params%dense_lead
    layout%kv_dim = params%key_length
    layout%model_hash = params%gguf_hash

    ok = engine_cache_layout_is_valid(layout, reason)
    if (.not. ok) return

    layout%nb_embd = layout%n_embd / Q8_0_BLOCK_SIZE
    layout%nb_ff = layout%n_ff_exp / Q8_0_BLOCK_SIZE
    layout%nb_ff_dense = layout%n_ff_dense / Q8_0_BLOCK_SIZE

    layout%shexp_gu_bytes = int(layout%nb_embd, int64) * &
         int(Q8_0_BLOCK_BYTES, int64) * int(layout%n_ff_exp, int64)
    layout%shexp_d_bytes = int(layout%nb_ff, int64) * &
         int(Q8_0_BLOCK_BYTES, int64) * int(layout%n_embd, int64)
    layout%dense_gu_bytes = int(layout%nb_embd, int64) * &
         int(Q8_0_BLOCK_BYTES, int64) * int(layout%n_ff_dense, int64)
    layout%dense_d_bytes = int(layout%nb_ff_dense, int64) * &
         int(Q8_0_BLOCK_BYTES, int64) * int(layout%n_embd, int64)
    layout%norm_bytes = int(layout%n_embd, int64) * 4_int64 * &
         int(layout%n_layers, int64)
    layout%gate_bytes = int(layout%n_embd, int64) * int(layout%n_expert, int64) * &
         4_int64 * int(layout%n_moe_layers, int64)
    layout%probs_bytes = int(layout%n_expert, int64) * 4_int64 * &
         int(layout%n_moe_layers, int64)

    layout%payload_bytes = &
         layout%shexp_gu_bytes * int(layout%n_moe_layers, int64) + &
         layout%shexp_gu_bytes * int(layout%n_moe_layers, int64) + &
         layout%shexp_d_bytes * int(layout%n_moe_layers, int64) + &
         layout%dense_gu_bytes + layout%dense_gu_bytes + layout%dense_d_bytes + &
         layout%norm_bytes + layout%gate_bytes + layout%probs_bytes
    layout%total_bytes = int(ENGINE_CACHE_HEADER_SIZE, int64) + layout%payload_bytes
    layout%config_hash = engine_cache_config_hash(params, layout)

    reason = 'ok'
  end subroutine

  logical function engine_cache_layout_is_valid(layout, reason) result(ok)
    type(engine_cache_layout_t), intent(in) :: layout
    character(len=*), intent(out) :: reason

    ok = .false.
    if (layout%n_embd <= 0) then
      reason = 'n_embd must be positive'
    else if (mod(layout%n_embd, Q8_0_BLOCK_SIZE) /= 0) then
      reason = 'n_embd is not divisible by Q8_0 block size'
    else if (layout%n_ff_exp <= 0) then
      reason = 'n_ff_exp must be positive'
    else if (mod(layout%n_ff_exp, Q8_0_BLOCK_SIZE) /= 0) then
      reason = 'n_ff_exp is not divisible by Q8_0 block size'
    else if (layout%n_ff_dense <= 0) then
      reason = 'n_ff_dense must be positive'
    else if (mod(layout%n_ff_dense, Q8_0_BLOCK_SIZE) /= 0) then
      reason = 'n_ff_dense is not divisible by Q8_0 block size'
    else if (layout%n_expert <= 0) then
      reason = 'n_expert must be positive'
    else if (layout%n_expert_used <= 0 .or. layout%n_expert_used > layout%n_expert) then
      reason = 'n_expert_used outside valid range'
    else if (layout%n_expert_shared /= 1) then
      reason = 'engine cache currently requires exactly one shared expert'
    else if (layout%n_layers <= 0) then
      reason = 'n_layers must be positive'
    else if (layout%dense_lead /= 1) then
      reason = 'engine cache currently requires exactly one dense lead layer'
    else if (layout%n_moe_layers /= layout%n_layers - layout%dense_lead) then
      reason = 'n_moe_layers does not match n_layers - dense_lead'
    else if (layout%n_moe_layers <= 0) then
      reason = 'n_moe_layers must be positive'
    else if (layout%kv_dim <= 0) then
      reason = 'kv_dim must be positive'
    else if (layout%model_hash == 0_int64) then
      reason = 'model_hash must be set'
    else
      ok = .true.
      reason = 'ok'
    end if
  end function

  function engine_cache_hash(layout) result(h)
    type(engine_cache_layout_t), intent(in) :: layout
    integer(int64) :: h

    h = int(Z'CBF29CE484222325', int64)
    call fnv_add(h, int(ENGINE_CACHE_VERSION, int64))
    call fnv_add(h, int(ENGINE_CACHE_HEADER_SIZE, int64))
    call fnv_add(h, int(Q8_0_BLOCK_SIZE, int64))
    call fnv_add(h, int(Q8_0_BLOCK_BYTES, int64))
    call fnv_add(h, int(layout%n_embd, int64))
    call fnv_add(h, int(layout%n_ff_exp, int64))
    call fnv_add(h, int(layout%n_ff_dense, int64))
    call fnv_add(h, int(layout%n_expert, int64))
    call fnv_add(h, int(layout%n_expert_used, int64))
    call fnv_add(h, int(layout%n_expert_shared, int64))
    call fnv_add(h, int(layout%n_layers, int64))
    call fnv_add(h, int(layout%n_moe_layers, int64))
    call fnv_add(h, int(layout%dense_lead, int64))
    call fnv_add(h, int(layout%kv_dim, int64))
    call fnv_add(h, layout%shexp_gu_bytes)
    call fnv_add(h, layout%shexp_d_bytes)
    call fnv_add(h, layout%dense_gu_bytes)
    call fnv_add(h, layout%dense_d_bytes)
    call fnv_add(h, layout%norm_bytes)
    call fnv_add(h, layout%gate_bytes)
    call fnv_add(h, layout%probs_bytes)
    call fnv_add(h, layout%payload_bytes)
    call fnv_add(h, layout%total_bytes)
  end function

  function engine_cache_config_hash(params, layout) result(h)
    type(model_params_t), intent(in) :: params
    type(engine_cache_layout_t), intent(in) :: layout
    integer(int64) :: h

    h = int(Z'CBF29CE484222325', int64)
    call fnv_add(h, 1_int64)
    call fnv_add(h, params%gguf_hash)
    call fnv_add(h, engine_cache_hash(layout))

    call fnv_add(h, int(params%n_embd, int64))
    call fnv_add(h, int(params%n_layer, int64))
    call fnv_add(h, int(params%n_expert, int64))
    call fnv_add(h, int(params%n_expert_used, int64))
    call fnv_add(h, int(params%n_expert_shared, int64))
    call fnv_add(h, int(params%n_ff_exp, int64))
    call fnv_add(h, int(params%n_ff_dense, int64))
    call fnv_add(h, int(params%dense_lead, int64))
    call fnv_add(h, int(params%vocab_size, int64))
    call fnv_add(h, int(params%kv_lora_rank, int64))
    call fnv_add(h, int(params%q_lora_rank, int64))
    call fnv_add(h, int(params%n_head, int64))
    call fnv_add(h, int(params%n_head_kv, int64))
    call fnv_add(h, int(params%key_length, int64))
    call fnv_add(h, int(params%value_length, int64))
    call fnv_add(h, int(params%n_ctx_train, int64))
    call fnv_add(h, int(params%n_ctx_orig_yarn, int64))
    call fnv_add_str(h, params%rope_scaling_type)
    call fnv_add_real32(h, params%rope_theta)
    call fnv_add_real32(h, params%rope_freq_base)
    call fnv_add_real32(h, params%rope_scaling_factor)
    call fnv_add_real32(h, params%rope_freq_scale)
    call fnv_add_real32(h, params%yarn_ext_factor)
    call fnv_add_real32(h, params%yarn_attn_factor)
    call fnv_add_real32(h, params%yarn_beta_fast)
    call fnv_add_real32(h, params%yarn_beta_slow)
    call fnv_add_real32(h, params%rope_yarn_log_mul)
    call fnv_add_real32(h, params%rope_attn_factor)
    call fnv_add_real32(h, params%rope_corr_dim_low)
    call fnv_add_real32(h, params%rope_corr_dim_high)
    call fnv_add_real32(h, params%rope_mscale)
    call fnv_add_real32(h, params%rope_kq_mscale)
    call fnv_add_real32(h, params%routed_scaling_factor)
    call fnv_add(h, int(params%expert_gating_func, int64))
    call fnv_add(h, int(params%expert_weights_norm, int64))
    call fnv_add(h, int(params%n_expert_groups, int64))
    call fnv_add(h, int(params%n_group_used, int64))
  end function

  subroutine engine_cache_fill_header(layout, words, valid)
    type(engine_cache_layout_t), intent(in) :: layout
    integer(int64), intent(out) :: words(:)
    logical, intent(in) :: valid

    if (size(words) < ENGINE_CACHE_HEADER_WORDS) error stop 'engine cache header array too small'
    words(1:ENGINE_CACHE_HEADER_WORDS) = 0_int64
    if (valid) words(H_MAGIC) = ENGINE_CACHE_MAGIC
    words(H_VERSION) = ENGINE_CACHE_VERSION
    words(H_HEADER_SIZE) = int(ENGINE_CACHE_HEADER_SIZE, int64)
    words(H_TOTAL_BYTES) = layout%total_bytes
    words(H_PAYLOAD_BYTES) = layout%payload_bytes
    words(H_LAYOUT_HASH) = engine_cache_hash(layout)
    words(H_N_EMBD) = int(layout%n_embd, int64)
    words(H_N_FF_EXP) = int(layout%n_ff_exp, int64)
    words(H_N_FF_DENSE) = int(layout%n_ff_dense, int64)
    words(H_N_EXPERT) = int(layout%n_expert, int64)
    words(H_N_EXPERT_USED) = int(layout%n_expert_used, int64)
    words(H_N_EXPERT_SHARED) = int(layout%n_expert_shared, int64)
    words(H_N_LAYERS) = int(layout%n_layers, int64)
    words(H_N_MOE_LAYERS) = int(layout%n_moe_layers, int64)
    words(H_DENSE_LEAD) = int(layout%dense_lead, int64)
    words(H_KV_DIM) = int(layout%kv_dim, int64)
    words(H_Q8_BLOCK_SIZE) = int(Q8_0_BLOCK_SIZE, int64)
    words(H_Q8_BLOCK_BYTES) = int(Q8_0_BLOCK_BYTES, int64)
    words(H_SHEXP_GU_BYTES) = layout%shexp_gu_bytes
    words(H_SHEXP_D_BYTES) = layout%shexp_d_bytes
    words(H_DENSE_GU_BYTES) = layout%dense_gu_bytes
    words(H_DENSE_D_BYTES) = layout%dense_d_bytes
    words(H_NORM_BYTES) = layout%norm_bytes
    words(H_GATE_BYTES) = layout%gate_bytes
    words(H_PROBS_BYTES) = layout%probs_bytes
    words(H_MODEL_HASH) = layout%model_hash
    words(H_CONFIG_HASH) = layout%config_hash
  end subroutine

  logical function engine_cache_validate_header(words, file_bytes, expected, reason) result(ok)
    integer(int64), intent(in) :: words(:)
    integer(int64), intent(in) :: file_bytes
    type(engine_cache_layout_t), intent(in) :: expected
    character(len=*), intent(out) :: reason

    ok = .false.
    if (size(words) < ENGINE_CACHE_HEADER_WORDS) then
      reason = 'header is shorter than ENGINE_CACHE_HEADER_SIZE'
      return
    end if
    if (.not. engine_cache_layout_is_valid(expected, reason)) return
    if (file_bytes /= expected%total_bytes) then
      write(reason, '(a,i0,a,i0)') 'cache file size mismatch: got ', file_bytes, &
           ' expected ', expected%total_bytes
      return
    end if
    if (words(H_MAGIC) /= ENGINE_CACHE_MAGIC) then
      write(reason, '(a,i0)') 'bad engine cache magic: ', words(H_MAGIC)
      return
    end if
    if (words(H_VERSION) /= ENGINE_CACHE_VERSION) then
      write(reason, '(a,i0,a,i0)') 'bad engine cache version: got ', &
           words(H_VERSION), ' expected ', ENGINE_CACHE_VERSION
      return
    end if
    if (.not. check_word(words(H_HEADER_SIZE), int(ENGINE_CACHE_HEADER_SIZE, int64), &
                         'header_size', reason)) return
    if (.not. check_word(words(H_TOTAL_BYTES), expected%total_bytes, &
                         'total_bytes', reason)) return
    if (.not. check_word(words(H_PAYLOAD_BYTES), expected%payload_bytes, &
                         'payload_bytes', reason)) return
    if (.not. check_word(words(H_LAYOUT_HASH), engine_cache_hash(expected), &
                         'layout_hash', reason)) return
    if (.not. check_word(words(H_N_EMBD), int(expected%n_embd, int64), &
                         'n_embd', reason)) return
    if (.not. check_word(words(H_N_FF_EXP), int(expected%n_ff_exp, int64), &
                         'n_ff_exp', reason)) return
    if (.not. check_word(words(H_N_FF_DENSE), int(expected%n_ff_dense, int64), &
                         'n_ff_dense', reason)) return
    if (.not. check_word(words(H_N_EXPERT), int(expected%n_expert, int64), &
                         'n_expert', reason)) return
    if (.not. check_word(words(H_N_EXPERT_USED), int(expected%n_expert_used, int64), &
                         'n_expert_used', reason)) return
    if (.not. check_word(words(H_N_EXPERT_SHARED), int(expected%n_expert_shared, int64), &
                         'n_expert_shared', reason)) return
    if (.not. check_word(words(H_N_LAYERS), int(expected%n_layers, int64), &
                         'n_layers', reason)) return
    if (.not. check_word(words(H_N_MOE_LAYERS), int(expected%n_moe_layers, int64), &
                         'n_moe_layers', reason)) return
    if (.not. check_word(words(H_DENSE_LEAD), int(expected%dense_lead, int64), &
                         'dense_lead', reason)) return
    if (.not. check_word(words(H_KV_DIM), int(expected%kv_dim, int64), &
                         'kv_dim', reason)) return
    if (.not. check_word(words(H_Q8_BLOCK_SIZE), int(Q8_0_BLOCK_SIZE, int64), &
                         'q8_block_size', reason)) return
    if (.not. check_word(words(H_Q8_BLOCK_BYTES), int(Q8_0_BLOCK_BYTES, int64), &
                         'q8_block_bytes', reason)) return
    if (.not. check_word(words(H_SHEXP_GU_BYTES), expected%shexp_gu_bytes, &
                         'shexp_gu_bytes', reason)) return
    if (.not. check_word(words(H_SHEXP_D_BYTES), expected%shexp_d_bytes, &
                         'shexp_d_bytes', reason)) return
    if (.not. check_word(words(H_DENSE_GU_BYTES), expected%dense_gu_bytes, &
                         'dense_gu_bytes', reason)) return
    if (.not. check_word(words(H_DENSE_D_BYTES), expected%dense_d_bytes, &
                         'dense_d_bytes', reason)) return
    if (.not. check_word(words(H_NORM_BYTES), expected%norm_bytes, &
                         'norm_bytes', reason)) return
    if (.not. check_word(words(H_GATE_BYTES), expected%gate_bytes, &
                         'gate_bytes', reason)) return
    if (.not. check_word(words(H_PROBS_BYTES), expected%probs_bytes, &
                         'probs_bytes', reason)) return
    if (.not. check_word(words(H_MODEL_HASH), expected%model_hash, &
                         'model_hash', reason)) return
    if (.not. check_word(words(H_CONFIG_HASH), expected%config_hash, &
                         'config_hash', reason)) return

    reason = 'ok'
    ok = .true.
  end function

  subroutine fnv_add(h, v)
    integer(int64), intent(inout) :: h
    integer(int64), intent(in) :: v
    h = ieor(h, v)
    h = h * int(Z'100000001B3', int64)
  end subroutine

  subroutine fnv_add_str(h, s)
    integer(int64), intent(inout) :: h
    character(len=*), intent(in) :: s
    integer :: i

    call fnv_add(h, int(len_trim(s), int64))
    do i = 1, len_trim(s)
      call fnv_add(h, int(iachar(s(i:i)), int64))
    end do
  end subroutine

  subroutine fnv_add_real32(h, v)
    integer(int64), intent(inout) :: h
    real(real32), intent(in) :: v
    integer(int32) :: bits

    bits = transfer(v, bits)
    call fnv_add(h, int(bits, int64))
  end subroutine

  logical function check_word(got, expected, name, reason) result(ok)
    integer(int64), intent(in) :: got, expected
    character(len=*), intent(in) :: name
    character(len=*), intent(out) :: reason

    ok = (got == expected)
    if (.not. ok) then
      write(reason, '(a,a,a,i0,a,i0)') 'header ', trim(name), &
           ' mismatch: got ', got, ' expected ', expected
    end if
  end function

end module engine_cache
