module tokenizer
  use iso_fortran_env, only: int8, int32, int64, real32
  use iso_c_binding, only: c_int32_t
  implicit none
  private

  integer, parameter :: HT_EMPTY = -1

  type :: str_ht_t
    integer(int64), allocatable :: hashes(:)
    integer, allocatable :: vals(:)
    integer, allocatable :: key_off(:), key_len(:)
    character(len=1), allocatable :: key_buf(:)
    integer :: cap = 0, used = 0, buf_used = 0, buf_cap = 0
  end type

  type, public :: vocab_t
    integer :: n_vocab = 0
    integer :: n_merges = 0
    integer :: bos_id = -1
    integer :: eos_id = -1
    character(len=1), allocatable :: tok_buf(:)
    integer, allocatable :: tok_off(:), tok_len(:)
    integer, allocatable :: tok_type(:)
    type(str_ht_t) :: token_to_id
    type(str_ht_t) :: merge_rank
    integer, allocatable :: special_ids(:)
    integer :: n_special = 0
    logical :: loaded = .false.
  end type

  public :: vocab_load_gguf, tokenize, detokenize_token, vocab_free

contains

  ! ---- FNV-1a hash ----
  function fnv1a(buf, off, length) result(h)
    character(len=1), intent(in) :: buf(:)
    integer, intent(in) :: off, length
    integer(int64) :: h
    integer :: i
    h = 1469598103934665603_int64
    do i = off, off + length - 1
      h = ieor(h, int(iand(iachar(buf(i)), 255), int64))
      h = h * 1099511628211_int64
    end do
  end function

  ! ---- Hash table ----
  subroutine ht_init(ht, expected, buf_size)
    type(str_ht_t), intent(inout) :: ht
    integer, intent(in) :: expected, buf_size
    integer :: cap
    cap = 16
    do while (cap < expected * 2)
      cap = cap * 2
    end do
    ht%cap = cap
    allocate(ht%hashes(cap), ht%vals(cap), ht%key_off(cap), ht%key_len(cap))
    ht%vals = HT_EMPTY
    ht%hashes = 0
    ht%used = 0
    ht%buf_cap = buf_size
    allocate(ht%key_buf(buf_size))
    ht%buf_used = 0
  end subroutine

  subroutine ht_put(ht, buf, off, length, val)
    type(str_ht_t), intent(inout) :: ht
    character(len=1), intent(in) :: buf(:)
    integer, intent(in) :: off, length, val
    integer(int64) :: h
    integer :: idx, mask

    h = fnv1a(buf, off, length)
    mask = ht%cap - 1
    idx = int(iand(h, int(mask, int64))) + 1
    do
      if (ht%vals(idx) == HT_EMPTY) then
        ht%hashes(idx) = h
        ht%vals(idx) = val
        ht%key_off(idx) = ht%buf_used + 1
        ht%key_len(idx) = length
        ht%key_buf(ht%buf_used + 1 : ht%buf_used + length) = buf(off : off + length - 1)
        ht%buf_used = ht%buf_used + length
        ht%used = ht%used + 1
        return
      end if
      if (ht%hashes(idx) == h .and. ht%key_len(idx) == length) then
        if (all(ht%key_buf(ht%key_off(idx) : ht%key_off(idx) + length - 1) == &
               buf(off : off + length - 1))) then
          ht%vals(idx) = val
          return
        end if
      end if
      idx = iand(idx, mask) + 1
    end do
  end subroutine

  function ht_get(ht, buf, off, length) result(val)
    type(str_ht_t), intent(in) :: ht
    character(len=1), intent(in) :: buf(:)
    integer, intent(in) :: off, length
    integer :: val
    integer(int64) :: h
    integer :: idx, mask

    val = HT_EMPTY
    if (ht%cap == 0) return
    h = fnv1a(buf, off, length)
    mask = ht%cap - 1
    idx = int(iand(h, int(mask, int64))) + 1
    do
      if (ht%vals(idx) == HT_EMPTY) return
      if (ht%hashes(idx) == h .and. ht%key_len(idx) == length) then
        if (all(ht%key_buf(ht%key_off(idx) : ht%key_off(idx) + length - 1) == &
               buf(off : off + length - 1))) then
          val = ht%vals(idx)
          return
        end if
      end if
      idx = iand(idx, mask) + 1
    end do
  end function

  ! ---- GPT-2 byte encoding ----
  function gpt2_byte_to_cp(b) result(cp)
    integer, intent(in) :: b
    integer :: cp, x, n
    if ((b >= 33 .and. b <= 126) .or. (b >= 161 .and. b <= 172) .or. b >= 174) then
      cp = b; return
    end if
    n = 0
    do x = 0, 255
      if ((x >= 33 .and. x <= 126) .or. (x >= 161 .and. x <= 172) .or. x >= 174) cycle
      if (x == b) then; cp = 256 + n; return; end if
      n = n + 1
    end do
    cp = b
  end function

  subroutine utf8_encode_cp(cp, buf, pos)
    integer, intent(in) :: cp
    character(len=1), intent(inout) :: buf(:)
    integer, intent(inout) :: pos
    if (cp <= 127) then
      pos = pos + 1; buf(pos) = achar(cp)
    else if (cp <= 2047) then
      pos = pos + 1; buf(pos) = achar(ior(192, ishft(cp, -6)))
      pos = pos + 1; buf(pos) = achar(ior(128, iand(cp, 63)))
    else if (cp <= 65535) then
      pos = pos + 1; buf(pos) = achar(ior(224, ishft(cp, -12)))
      pos = pos + 1; buf(pos) = achar(ior(128, iand(ishft(cp, -6), 63)))
      pos = pos + 1; buf(pos) = achar(ior(128, iand(cp, 63)))
    else
      pos = pos + 1; buf(pos) = achar(ior(240, ishft(cp, -18)))
      pos = pos + 1; buf(pos) = achar(ior(128, iand(ishft(cp, -12), 63)))
      pos = pos + 1; buf(pos) = achar(ior(128, iand(ishft(cp, -6), 63)))
      pos = pos + 1; buf(pos) = achar(ior(128, iand(cp, 63)))
    end if
  end subroutine

  subroutine byte_encode(raw, raw_len, enc, enc_len)
    character(len=1), intent(in) :: raw(:)
    integer, intent(in) :: raw_len
    character(len=1), allocatable, intent(out) :: enc(:)
    integer, intent(out) :: enc_len
    integer :: i, pos
    allocate(enc(raw_len * 4))
    pos = 0
    do i = 1, raw_len
      call utf8_encode_cp(gpt2_byte_to_cp(iachar(raw(i))), enc, pos)
    end do
    enc_len = pos
  end subroutine

  ! ---- UTF-8 helpers ----
  function utf8_char_len(c) result(n)
    integer, intent(in) :: c
    integer :: n
    if (c < 128) then; n = 1
    else if (iand(c, 224) == 192) then; n = 2
    else if (iand(c, 240) == 224) then; n = 3
    else if (iand(c, 248) == 240) then; n = 4
    else; n = 1
    end if
  end function

  function utf8_decode_cp(buf, pos, blen) result(cp)
    character(len=1), intent(in) :: buf(:)
    integer, intent(in) :: pos, blen
    integer :: cp, c0, n
    c0 = iachar(buf(pos))
    n = utf8_char_len(c0)
    if (pos + n - 1 > blen) then; cp = c0; return; end if
    if (n == 1) then; cp = c0
    else if (n == 2) then
      cp = ior(ishft(iand(c0, 31), 6), iand(iachar(buf(pos+1)), 63))
    else if (n == 3) then
      cp = ior(ior(ishft(iand(c0, 15), 12), ishft(iand(iachar(buf(pos+1)), 63), 6)), &
               iand(iachar(buf(pos+2)), 63))
    else
      cp = ior(ior(ior(ishft(iand(c0, 7), 18), ishft(iand(iachar(buf(pos+1)), 63), 12)), &
               ishft(iand(iachar(buf(pos+2)), 63), 6)), iand(iachar(buf(pos+3)), 63))
    end if
  end function

  function is_han(cp) result(yes)
    integer, intent(in) :: cp
    logical :: yes
    yes = (cp >= 19968 .and. cp <= 40869)
  end function

  function is_ascii_alpha(c) result(yes)
    integer, intent(in) :: c
    logical :: yes
    yes = (c >= 65 .and. c <= 90) .or. (c >= 97 .and. c <= 122)
  end function

  function is_ascii_digit(c) result(yes)
    integer, intent(in) :: c
    logical :: yes
    yes = c >= 48 .and. c <= 57
  end function

  function is_unicode_number(cp) result(yes)
    use unicode_data, only: is_unicode_number_full
    integer, intent(in) :: cp
    logical :: yes
    yes = is_unicode_number_full(cp)
  end function

  function is_ascii_space(c) result(yes)
    integer, intent(in) :: c
    logical :: yes
    yes = c == 32 .or. c == 9 .or. c == 10 .or. c == 13 .or. c == 11 .or. c == 12
  end function

  function is_newline(c) result(yes)
    integer, intent(in) :: c
    logical :: yes
    yes = c == 10 .or. c == 13
  end function

  function is_letter_like(buf, pos, blen) result(yes)
    use unicode_data, only: is_unicode_letter_full
    character(len=1), intent(in) :: buf(:)
    integer, intent(in) :: pos, blen
    logical :: yes
    integer :: c, cp
    if (pos > blen) then; yes = .false.; return; end if
    c = iachar(buf(pos))
    if (c < 128) then
      yes = is_ascii_alpha(c); return
    end if
    cp = utf8_decode_cp(buf, pos, blen)
    yes = is_unicode_letter_full(cp)
  end function

  ! ---- BPE merge ----
  subroutine bpe_merge(vocab, piece, piece_len, out_ids, n_out)
    type(vocab_t), intent(in) :: vocab
    character(len=1), intent(in) :: piece(:)
    integer, intent(in) :: piece_len
    integer, intent(out) :: out_ids(:), n_out

    character(len=1), allocatable :: enc(:)
    integer :: enc_len
    integer, parameter :: MAX_SYM = 1024
    integer :: sym_off(MAX_SYM), sym_len(MAX_SYM), n_sym
    integer :: i, j, best_i, best_rank, rank, pos, n
    character(len=1) :: merge_key(512)
    integer :: mk_len, tid

    call byte_encode(piece, piece_len, enc, enc_len)
    if (enc_len == 0) then; n_out = 0; return; end if

    n_sym = 0; pos = 1
    do while (pos <= enc_len)
      n = utf8_char_len(iachar(enc(pos)))
      if (pos + n - 1 > enc_len) n = 1
      n_sym = n_sym + 1
      if (n_sym > MAX_SYM) exit
      sym_off(n_sym) = pos
      sym_len(n_sym) = n
      pos = pos + n
    end do

    do
      best_i = -1; best_rank = huge(0)
      do i = 1, n_sym - 1
        mk_len = sym_len(i) + 1 + sym_len(i + 1)
        if (mk_len > 512) cycle
        merge_key(1:sym_len(i)) = enc(sym_off(i) : sym_off(i) + sym_len(i) - 1)
        merge_key(sym_len(i) + 1) = ' '
        merge_key(sym_len(i) + 2 : mk_len) = enc(sym_off(i+1) : sym_off(i+1) + sym_len(i+1) - 1)
        rank = ht_get(vocab%merge_rank, merge_key, 1, mk_len)
        if (rank /= HT_EMPTY .and. rank < best_rank) then
          best_rank = rank; best_i = i
        end if
      end do
      if (best_i < 0) exit

      sym_len(best_i) = sym_len(best_i) + sym_len(best_i + 1)
      do j = best_i + 1, n_sym - 1
        sym_off(j) = sym_off(j + 1)
        sym_len(j) = sym_len(j + 1)
      end do
      n_sym = n_sym - 1
    end do

    n_out = 0
    do i = 1, n_sym
      tid = ht_get(vocab%token_to_id, enc, sym_off(i), sym_len(i))
      if (tid /= HT_EMPTY) then
        n_out = n_out + 1; out_ids(n_out) = tid
      else
        do j = sym_off(i), sym_off(i) + sym_len(i) - 1
          tid = ht_get(vocab%token_to_id, enc, j, 1)
          if (tid /= HT_EMPTY) then
            n_out = n_out + 1; out_ids(n_out) = tid
          end if
        end do
      end if
    end do
    deallocate(enc)
  end subroutine

  ! ---- Pre-tokenizer (kimi-k2 patterns from llama.cpp) ----
  subroutine tokenize(vocab, text, text_len, out_ids, n_out)
    type(vocab_t), intent(in) :: vocab
    character(len=1), intent(in) :: text(:)
    integer, intent(in) :: text_len
    integer, intent(out) :: out_ids(:), n_out

    integer :: frag_pos, sp_id, sp_len, frag_start
    logical :: found_special

    n_out = 0; frag_pos = 1
    do while (frag_pos <= text_len)
      call try_special_token(vocab, text, frag_pos, text_len, sp_id, sp_len, found_special)
      if (found_special) then
        n_out = n_out + 1
        if (n_out <= size(out_ids)) out_ids(n_out) = sp_id
        frag_pos = frag_pos + sp_len
        cycle
      end if

      frag_start = frag_pos
      do while (frag_pos <= text_len)
        call try_special_token(vocab, text, frag_pos, text_len, sp_id, sp_len, found_special)
        if (found_special) exit
        frag_pos = frag_pos + 1
      end do

      if (frag_pos > frag_start) then
        call tokenize_fragment(vocab, text(frag_start:), frag_pos - frag_start, out_ids, n_out)
      end if
    end do

  contains

    subroutine try_special_token(voc, buf, p, blen, tid, tlen, found)
      type(vocab_t), intent(in) :: voc
      character(len=1), intent(in) :: buf(:)
      integer, intent(in) :: p, blen
      integer, intent(out) :: tid, tlen
      logical, intent(out) :: found
      integer :: s, sid, soff, slen, j, remain
      logical :: match

      found = .false.
      remain = blen - p + 1
      do s = 1, voc%n_special
        sid = voc%special_ids(s)
        soff = voc%tok_off(sid + 1)
        slen = voc%tok_len(sid + 1)
        if (slen > remain) cycle
        match = .true.
        do j = 0, slen - 1
          if (buf(p + j) /= voc%tok_buf(soff + j)) then
            match = .false.; exit
          end if
        end do
        if (match) then
          tid = sid; tlen = slen; found = .true.; return
        end if
      end do
    end subroutine

  end subroutine

  subroutine tokenize_fragment(vocab, text, text_len, out_ids, n_out)
    type(vocab_t), intent(in) :: vocab
    character(len=1), intent(in) :: text(:)
    integer, intent(in) :: text_len
    integer, intent(inout) :: out_ids(:), n_out

    integer :: pos, start, c, n, ndigits
    integer :: piece_ids(4096), n_piece

    pos = 1
    do while (pos <= text_len)
      start = pos
      c = iachar(text(pos))

      if (is_number_at(text, pos, text_len)) then
        ndigits = 0
        do while (pos <= text_len .and. is_number_at(text, pos, text_len) .and. ndigits < 3)
          n = utf8_char_len(iachar(text(pos)))
          if (pos + n - 1 > text_len) n = 1
          pos = pos + n; ndigits = ndigits + 1
        end do

      else if (is_han_at(text, pos, text_len)) then
        do while (pos <= text_len .and. is_han_at(text, pos, text_len))
          n = utf8_char_len(iachar(text(pos)))
          if (pos + n - 1 > text_len) n = 1
          pos = pos + n
        end do

      else if (is_letter_like(text, pos, text_len)) then
        do while (pos <= text_len .and. is_letter_like(text, pos, text_len))
          n = utf8_char_len(iachar(text(pos)))
          if (pos + n - 1 > text_len) n = 1
          pos = pos + n
        end do
        call try_contraction(text, pos, text_len)

      else if (.not. is_newline(c) .and. .not. is_number_at(text, pos, text_len) .and. &
               .not. is_letter_like(text, pos, text_len) .and. &
               is_letter_after_leading(text, pos, text_len)) then
        n = utf8_char_len(c)
        if (pos + n - 1 > text_len) n = 1
        pos = pos + n
        do while (pos <= text_len .and. is_letter_like(text, pos, text_len))
          n = utf8_char_len(iachar(text(pos)))
          if (pos + n - 1 > text_len) n = 1
          pos = pos + n
        end do
        call try_contraction(text, pos, text_len)

      else if (c == 32 .and. pos + 1 <= text_len .and. &
               is_nonword_at(text, pos + 1, text_len)) then
        pos = pos + 1
        do while (pos <= text_len .and. is_nonword_at(text, pos, text_len))
          n = utf8_char_len(iachar(text(pos)))
          if (pos + n - 1 > text_len) n = 1
          pos = pos + n
        end do
        do while (pos <= text_len .and. is_newline(iachar(text(pos))))
          pos = pos + 1
        end do

      else if (is_nonword_at(text, pos, text_len)) then
        do while (pos <= text_len .and. is_nonword_at(text, pos, text_len))
          n = utf8_char_len(iachar(text(pos)))
          if (pos + n - 1 > text_len) n = 1
          pos = pos + n
        end do
        do while (pos <= text_len .and. is_newline(iachar(text(pos))))
          pos = pos + 1
        end do

      else if (is_ascii_space(c)) then
        call consume_whitespace(text, pos, text_len)

      else
        n = utf8_char_len(c)
        if (pos + n - 1 > text_len) n = 1
        pos = pos + n
      end if
      if (pos == start) then
        n = utf8_char_len(iachar(text(pos)))
        if (pos + n - 1 > text_len) n = 1
        pos = pos + n
      end if

      call bpe_merge(vocab, text(start:), pos - start, piece_ids, n_piece)
      do n = 1, n_piece
        n_out = n_out + 1
        if (n_out <= size(out_ids)) out_ids(n_out) = piece_ids(n)
      end do
    end do

  contains

    function is_han_at(buf, p, blen) result(yes)
      character(len=1), intent(in) :: buf(:)
      integer, intent(in) :: p, blen
      logical :: yes
      integer :: cc
      yes = .false.
      if (p > blen) return
      cc = iachar(buf(p))
      if (cc < 128) return
      yes = is_han(utf8_decode_cp(buf, p, blen))
    end function

    function is_letter_after_leading(buf, p, blen) result(yes)
      character(len=1), intent(in) :: buf(:)
      integer, intent(in) :: p, blen
      logical :: yes
      integer :: cc, n
      yes = .false.
      if (p > blen) return
      cc = iachar(buf(p))
      n = utf8_char_len(cc)
      if (p + n > blen) return
      yes = is_letter_like(buf, p + n, blen)
    end function

    function is_nonword_at(buf, p, blen) result(yes)
      use unicode_data, only: is_unicode_letter_full, is_unicode_number_full
      character(len=1), intent(in) :: buf(:)
      integer, intent(in) :: p, blen
      logical :: yes
      integer :: cc, cp
      yes = .false.
      if (p > blen) return
      cc = iachar(buf(p))
      if (cc < 128) then
        yes = .not. (is_ascii_alpha(cc) .or. is_ascii_digit(cc) .or. is_ascii_space(cc))
        return
      end if
      cp = utf8_decode_cp(buf, p, blen)
      if (cp == 0) return
      yes = .not. (is_unicode_letter_full(cp) .or. is_unicode_number_full(cp) .or. &
                   is_han(cp) .or. cp == 9 .or. cp == 10 .or. cp == 13 .or. cp == 32)
    end function

    function is_number_at(buf, p, blen) result(yes)
      character(len=1), intent(in) :: buf(:)
      integer, intent(in) :: p, blen
      logical :: yes
      integer :: cc
      yes = .false.
      if (p > blen) return
      cc = iachar(buf(p))
      if (cc < 128) then
        yes = is_ascii_digit(cc); return
      end if
      yes = is_unicode_number(utf8_decode_cp(buf, p, blen))
    end function

    subroutine try_contraction(buf, p, blen)
      character(len=1), intent(in) :: buf(:)
      integer, intent(inout) :: p
      integer, intent(in) :: blen
      integer :: c1, c2
      if (p > blen) return
      if (iachar(buf(p)) /= 39) return
      if (p + 1 > blen) return
      c1 = ior(iachar(buf(p + 1)), 32)
      if (c1 == 115 .or. c1 == 116 .or. c1 == 109 .or. c1 == 100) then
        p = p + 2; return
      end if
      if (p + 2 > blen) return
      c2 = ior(iachar(buf(p + 2)), 32)
      if ((c1 == 114 .and. c2 == 101) .or. (c1 == 118 .and. c2 == 101) .or. &
          (c1 == 108 .and. c2 == 108)) then
        p = p + 3
      end if
    end subroutine

    subroutine consume_whitespace(buf, p, blen)
      character(len=1), intent(in) :: buf(:)
      integer, intent(inout) :: p
      integer, intent(in) :: blen
      integer :: num_ws, last_nl_end, q, sc

      num_ws = 0; last_nl_end = 0; q = p
      do while (q <= blen .and. is_ascii_space(iachar(buf(q))))
        sc = iachar(buf(q)); q = q + 1; num_ws = num_ws + 1
        if (is_newline(sc)) last_nl_end = q
      end do

      if (last_nl_end > 0) then
        p = last_nl_end
      else if (num_ws > 1 .and. q <= blen) then
        p = p + num_ws - 1
      else
        p = p + num_ws
      end if
    end subroutine

  end subroutine

  ! ---- Detokenize ----
  subroutine detokenize_token(vocab, token_id, out_buf, out_len)
    type(vocab_t), intent(in) :: vocab
    integer, intent(in) :: token_id
    character(len=1), intent(out) :: out_buf(:)
    integer, intent(out) :: out_len

    integer :: off, tlen, i, b, pos, cp

    out_len = 0
    if (token_id < 0 .or. token_id >= vocab%n_vocab) return
    off = vocab%tok_off(token_id + 1)
    tlen = vocab%tok_len(token_id + 1)
    if (tlen == 0) return

    pos = off
    do while (pos < off + tlen)
      cp = utf8_decode_cp(vocab%tok_buf, pos, off + tlen - 1)
      b = cp_to_byte(cp)
      if (b >= 0) then
        out_len = out_len + 1
        if (out_len <= size(out_buf)) out_buf(out_len) = achar(b)
      else
        i = utf8_char_len(iachar(vocab%tok_buf(pos)))
        do b = 0, i - 1
          out_len = out_len + 1
          if (out_len <= size(out_buf)) out_buf(out_len) = vocab%tok_buf(pos + b)
        end do
      end if
      i = utf8_char_len(iachar(vocab%tok_buf(pos)))
      if (pos + i - 1 > off + tlen - 1) i = 1
      pos = pos + i
    end do
  end subroutine

  function cp_to_byte(cp) result(b)
    integer, intent(in) :: cp
    integer :: b, x, n
    if (cp < 256) then
      if ((cp >= 33 .and. cp <= 126) .or. (cp >= 161 .and. cp <= 172) .or. cp >= 174) then
        b = cp; return
      end if
    end if
    if (cp >= 256) then
      n = 0
      do x = 0, 255
        if ((x >= 33 .and. x <= 126) .or. (x >= 161 .and. x <= 172) .or. x >= 174) cycle
        if (256 + n == cp) then; b = x; return; end if
        n = n + 1
      end do
    end if
    b = -1
  end function

  ! ---- Vocab loading ----
  subroutine vocab_load_gguf(gf, vocab, ok)
    use gguf, only: gguf_file_t, gguf_find_key, gguf_read_str_array
    type(gguf_file_t), intent(in) :: gf
    type(vocab_t), intent(out) :: vocab
    logical, intent(out) :: ok

    integer :: idx, i, nstr
    character(len=1), allocatable :: buf(:)
    integer, allocatable :: offsets(:), lengths(:)
    integer :: merge_buf_size

    ok = .false.
    vocab%loaded = .false.

    block
      use unicode_data, only: unicode_init
      call unicode_init()
    end block

    idx = gguf_find_key(gf, 'tokenizer.ggml.tokens')
    if (idx == 0) return
    call gguf_read_str_array(gf, idx, vocab%tok_buf, offsets, lengths, nstr, ok)
    if (.not. ok .or. nstr == 0) return
    vocab%n_vocab = nstr
    allocate(vocab%tok_off(nstr), vocab%tok_len(nstr))
    vocab%tok_off = offsets; vocab%tok_len = lengths
    deallocate(offsets, lengths)

    call ht_init(vocab%token_to_id, nstr, size(vocab%tok_buf) + nstr)
    do i = 1, nstr
      call ht_put(vocab%token_to_id, vocab%tok_buf, vocab%tok_off(i), vocab%tok_len(i), i - 1)
    end do

    idx = gguf_find_key(gf, 'tokenizer.ggml.merges')
    if (idx == 0) then
      ok = .true.; vocab%loaded = .true.; return
    end if
    call gguf_read_str_array(gf, idx, buf, offsets, lengths, nstr, ok)
    if (.not. ok) return
    vocab%n_merges = nstr
    merge_buf_size = 0
    do i = 1, nstr
      merge_buf_size = merge_buf_size + lengths(i)
    end do
    call ht_init(vocab%merge_rank, nstr, merge_buf_size + nstr)
    do i = 1, nstr
      call ht_put(vocab%merge_rank, buf, offsets(i), lengths(i), i - 1)
    end do
    deallocate(buf, offsets, lengths)

    idx = gguf_find_key(gf, 'tokenizer.ggml.bos_token_id')
    if (idx > 0) vocab%bos_id = gf%kvs(idx)%val_u32
    idx = gguf_find_key(gf, 'tokenizer.ggml.eos_token_id')
    if (idx > 0) vocab%eos_id = gf%kvs(idx)%val_u32

    call load_token_types(gf, vocab)
    call build_special_tokens(vocab)

    vocab%loaded = .true.
    ok = .true.
  end subroutine

  subroutine load_token_types(gf, vocab)
    use gguf, only: gguf_file_t, gguf_find_key
    type(gguf_file_t), intent(in) :: gf
    type(vocab_t), intent(inout) :: vocab

    integer :: idx, i
    integer(8) :: off, file_size

    allocate(vocab%tok_type(vocab%n_vocab))
    vocab%tok_type = 1

    idx = gguf_find_key(gf, 'tokenizer.ggml.token_type')
    if (idx == 0) return
    if (gf%kvs(idx)%arr_type /= 5) return
    if (gf%kvs(idx)%arr_n /= vocab%n_vocab) return

    off = gf%kvs(idx)%arr_data_off
    file_size = gf%file_size
    do i = 1, vocab%n_vocab
      if (off + 4 > file_size) exit
      block
        use iso_c_binding, only: c_f_pointer, c_ptr
        integer(4), pointer :: p
        type(c_ptr) :: cptr
        cptr = c_ptr_offset_fn(gf%mm%ptr, off)
        call c_f_pointer(cptr, p)
        vocab%tok_type(i) = p
      end block
      off = off + 4
    end do
  end subroutine

  function c_ptr_offset_fn(base, off) result(p)
    use iso_c_binding
    type(c_ptr), intent(in) :: base
    integer(8), intent(in) :: off
    type(c_ptr) :: p
    integer(c_intptr_t) :: addr
    addr = transfer(base, addr) + int(off, c_intptr_t)
    p = transfer(addr, p)
  end function

  subroutine build_special_tokens(vocab)
    type(vocab_t), intent(inout) :: vocab
    integer :: i, j, ns, tmp
    integer, allocatable :: sids(:)

    ns = 0
    do i = 1, vocab%n_vocab
      if (vocab%tok_type(i) == 3 .and. vocab%tok_len(i) > 0) ns = ns + 1
    end do

    allocate(sids(ns))
    j = 0
    do i = 1, vocab%n_vocab
      if (vocab%tok_type(i) == 3 .and. vocab%tok_len(i) > 0) then
        j = j + 1; sids(j) = i - 1
      end if
    end do

    do i = 1, ns - 1
      do j = i + 1, ns
        if (vocab%tok_len(sids(j) + 1) > vocab%tok_len(sids(i) + 1)) then
          tmp = sids(i); sids(i) = sids(j); sids(j) = tmp
        end if
      end do
    end do

    vocab%special_ids = sids
    vocab%n_special = ns
  end subroutine

  subroutine vocab_free(vocab)
    type(vocab_t), intent(inout) :: vocab
    if (allocated(vocab%tok_buf)) deallocate(vocab%tok_buf)
    if (allocated(vocab%tok_off)) deallocate(vocab%tok_off)
    if (allocated(vocab%tok_len)) deallocate(vocab%tok_len)
    vocab%loaded = .false.
  end subroutine

end module tokenizer
