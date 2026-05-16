#!/usr/bin/env python3
"""Tokenize a prompt using the GGUF vocab and output token IDs.

Usage:
  python3 tests/tokenize.py <shard-1.gguf> "prompt text"
  python3 tests/tokenize.py <shard-1.gguf> "prompt text" > tokens.txt

Output: one token ID per line (0-based), suitable for test_decode.
"""
import struct, sys, os

def read_string(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', errors='replace')

def read_value(f, vtype):
    if vtype == 0: return struct.unpack('<B', f.read(1))[0]    # uint8
    elif vtype == 1: return struct.unpack('<b', f.read(1))[0]  # int8
    elif vtype == 2: return struct.unpack('<H', f.read(2))[0]  # uint16
    elif vtype == 3: return struct.unpack('<h', f.read(2))[0]  # int16
    elif vtype == 4: return struct.unpack('<I', f.read(4))[0]  # uint32
    elif vtype == 5: return struct.unpack('<i', f.read(4))[0]  # int32
    elif vtype == 6: return struct.unpack('<f', f.read(4))[0]  # float32
    elif vtype == 7: return struct.unpack('<?', f.read(1))[0]  # bool
    elif vtype == 8: return read_string(f)                     # string
    elif vtype == 10: return struct.unpack('<Q', f.read(8))[0] # uint64
    elif vtype == 12: return struct.unpack('<d', f.read(8))[0] # float64
    elif vtype == 9:
        atype = struct.unpack('<I', f.read(4))[0]
        alen = struct.unpack('<Q', f.read(8))[0]
        return [read_value(f, atype) for _ in range(alen)]
    else:
        raise ValueError(f'Unknown GGUF value type {vtype}')

def load_gguf_vocab(path):
    """Load vocab tokens and merges from GGUF shard 1."""
    f = open(path, 'rb')
    magic = f.read(4)
    assert magic == b'GGUF', f'Not a GGUF file: {magic}'
    version = struct.unpack('<I', f.read(4))[0]
    n_tensors = struct.unpack('<Q', f.read(8))[0]
    n_kv = struct.unpack('<Q', f.read(8))[0]

    tokens = None
    merges = None
    for _ in range(n_kv):
        key = read_string(f)
        vtype = struct.unpack('<I', f.read(4))[0]
        val = read_value(f, vtype)
        if key == 'tokenizer.ggml.tokens':
            tokens = val
        elif key == 'tokenizer.ggml.merges':
            merges = val
    f.close()
    return tokens, merges

def bpe_encode(text, tokens, merges):
    """Simple GPT2-BPE encode using GGUF vocab + merges."""
    # Build vocab lookup
    vocab = {t: i for i, t in enumerate(tokens)}

    # Convert text to bytes, then to initial token sequence
    # GPT2 BPE uses byte-level encoding: each byte maps to a unicode char
    # The GGUF vocab has byte tokens like <0x00>..<0xFF> for raw bytes
    byte_tokens = []
    text_bytes = text.encode('utf-8')

    # GPT2 pre-tokenization: split on whitespace boundaries
    # Spaces become 'Ġ' (U+0120) prefix in GPT2 BPE
    import re
    # GPT2 pattern from openai/tiktoken
    pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w\d]+|\s+""")
    words = pat.findall(text)

    result = []
    for word in words:
        # Convert word to GPT2 byte representation
        word_bytes = word.encode('utf-8')
        # Map each byte to the GPT2 byte token
        chars = []
        for b in word_bytes:
            # GPT2 maps bytes to unicode chars in a specific way
            c = byte_to_gpt2_char(b)
            chars.append(c)
        word_str = ''.join(chars)

        # Try to find the word directly in vocab
        if word_str in vocab:
            result.append(vocab[word_str])
            continue

        # BPE: start with individual characters, merge pairs
        symbols = list(word_str)
        # Convert single chars to token IDs (they should all be in vocab)
        symbol_ids = []
        for s in symbols:
            if s in vocab:
                symbol_ids.append(s)
            else:
                # Fallback: use byte tokens
                for b in s.encode('utf-8'):
                    bt = f'<0x{b:02X}>'
                    symbol_ids.append(bt)
        symbols = symbol_ids

        # Build merge priority
        merge_rank = {}
        for i, m in enumerate(merges):
            merge_rank[m] = i

        # Iteratively merge
        while len(symbols) > 1:
            best_pair = None
            best_rank = float('inf')
            for i in range(len(symbols) - 1):
                pair = symbols[i] + ' ' + symbols[i+1]
                if pair in merge_rank and merge_rank[pair] < best_rank:
                    best_rank = merge_rank[pair]
                    best_pair = i
            if best_pair is None:
                break
            merged = symbols[best_pair] + symbols[best_pair + 1]
            symbols = symbols[:best_pair] + [merged] + symbols[best_pair+2:]

        for s in symbols:
            if s in vocab:
                result.append(vocab[s])
            else:
                # Unknown token - use byte fallback
                for b in s.encode('utf-8'):
                    bt = f'<0x{b:02X}>'
                    if bt in vocab:
                        result.append(vocab[bt])
                    else:
                        result.append(0)  # unknown
    return result

def byte_to_gpt2_char(b):
    """GPT2 byte-to-unicode mapping."""
    # From openai/gpt-2 encoder.py bytes_to_unicode()
    bs = list(range(ord('!'), ord('~')+1)) + \
         list(range(ord('\xa1'), ord('\xac')+1)) + \
         list(range(ord('\xae'), ord('\xff')+1))
    cs = bs[:]
    n = 0
    for b2 in range(256):
        if b2 not in bs:
            bs.append(b2)
            cs.append(256 + n)
            n += 1
    byte_map = {b2: chr(c) for b2, c in zip(bs, cs)}
    return byte_map[b]

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print(f'Usage: {sys.argv[0]} <shard-1.gguf> "prompt"', file=sys.stderr)
        sys.exit(1)

    gguf_path = sys.argv[1]
    prompt = sys.argv[2]

    tokens, merges = load_gguf_vocab(gguf_path)
    if tokens is None:
        print('ERROR: tokenizer.ggml.tokens not found in GGUF', file=sys.stderr)
        sys.exit(1)

    ids = bpe_encode(prompt, tokens, merges)
    print(f'# prompt: {repr(prompt)}', file=sys.stderr)
    print(f'# {len(ids)} tokens', file=sys.stderr)

    # Print token IDs and their text representation
    for tid in ids:
        tok_str = tokens[tid] if tid < len(tokens) else '?'
        print(f'{tid}  # {repr(tok_str)}', file=sys.stderr)
        print(tid)
