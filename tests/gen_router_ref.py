#!/usr/bin/env python3
"""Generate reference vector for Kimi K2.6 MoE router (blk.1).

Reads real weights from GGUF shard, computes routing with the same
deterministic hidden vector as test_router.f90, saves reference output.

Uses only Python stdlib (struct, mmap, math) -- no numpy needed.
"""
import struct
import mmap
import math
import os
import sys

GGUF_PATH = (
    "/home/nicolas/local-kimi/.ktransformers/models/unsloth/"
    "Kimi-K2.6-GGUF/UD-Q4_K_XL/"
    "Kimi-K2.6-UD-Q4_K_XL-00002-of-00014.gguf"
)
OUTPUT_PATH = "/home/nicolas/kimi-engine/tests/vectors/router_blk1_ref.txt"

# K2.6 dimensions
N_EMBD = 7168
N_EXPERT = 384
N_EXPERT_USED = 8
ROUTED_SCALING_FACTOR = 2.827

# GGUF type codes
GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor type codes
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

def read_string(data, offset):
    """Read a GGUF string (uint64 length + bytes)."""
    length = struct.unpack_from('<Q', data, offset)[0]
    offset += 8
    s = data[offset:offset + length].decode('utf-8')
    offset += length
    return s, offset

def read_kv_value(data, offset, vtype):
    """Read a single KV value, return (value, new_offset)."""
    if vtype == GGUF_TYPE_UINT8:
        v = struct.unpack_from('<B', data, offset)[0]
        return v, offset + 1
    elif vtype == GGUF_TYPE_INT8:
        v = struct.unpack_from('<b', data, offset)[0]
        return v, offset + 1
    elif vtype == GGUF_TYPE_UINT16:
        v = struct.unpack_from('<H', data, offset)[0]
        return v, offset + 2
    elif vtype == GGUF_TYPE_INT16:
        v = struct.unpack_from('<h', data, offset)[0]
        return v, offset + 2
    elif vtype == GGUF_TYPE_UINT32:
        v = struct.unpack_from('<I', data, offset)[0]
        return v, offset + 4
    elif vtype == GGUF_TYPE_INT32:
        v = struct.unpack_from('<i', data, offset)[0]
        return v, offset + 4
    elif vtype == GGUF_TYPE_FLOAT32:
        v = struct.unpack_from('<f', data, offset)[0]
        return v, offset + 4
    elif vtype == GGUF_TYPE_UINT64:
        v = struct.unpack_from('<Q', data, offset)[0]
        return v, offset + 8
    elif vtype == GGUF_TYPE_INT64:
        v = struct.unpack_from('<q', data, offset)[0]
        return v, offset + 8
    elif vtype == GGUF_TYPE_FLOAT64:
        v = struct.unpack_from('<d', data, offset)[0]
        return v, offset + 8
    elif vtype == GGUF_TYPE_BOOL:
        v = struct.unpack_from('<B', data, offset)[0]
        return bool(v), offset + 1
    elif vtype == GGUF_TYPE_STRING:
        return read_string(data, offset)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type = struct.unpack_from('<I', data, offset)[0]
        offset += 4
        count = struct.unpack_from('<Q', data, offset)[0]
        offset += 8
        values = []
        for _ in range(count):
            v, offset = read_kv_value(data, offset, elem_type)
            values.append(v)
        return values, offset
    else:
        raise ValueError(f"Unknown GGUF KV type: {vtype}")

def parse_gguf(data):
    """Parse GGUF header, KV metadata, and tensor directory.
    Returns (kv_dict, tensor_list, data_offset).
    """
    # Header: magic(4) + version(4) + n_tensors(8) + n_kv(8) = 24 bytes
    magic = struct.unpack_from('<I', data, 0)[0]
    # GGUF magic = "GGUF" = 0x46554747 little-endian
    assert magic == 0x46554747, f"Bad GGUF magic: {hex(magic)}"
    version = struct.unpack_from('<I', data, 4)[0]
    n_tensors = struct.unpack_from('<Q', data, 8)[0]
    n_kv = struct.unpack_from('<Q', data, 16)[0]
    print(f"GGUF v{version}, {n_tensors} tensors, {n_kv} KV pairs")

    offset = 24

    # Parse KV metadata
    kv = {}
    for i in range(n_kv):
        key, offset = read_string(data, offset)
        vtype = struct.unpack_from('<I', data, offset)[0]
        offset += 4
        value, offset = read_kv_value(data, offset, vtype)
        kv[key] = value

    # Parse tensor directory
    tensors = {}
    for i in range(n_tensors):
        name, offset = read_string(data, offset)
        n_dims = struct.unpack_from('<I', data, offset)[0]
        offset += 4
        dims = []
        for d in range(n_dims):
            dim = struct.unpack_from('<Q', data, offset)[0]
            dims.append(dim)
            offset += 8
        ttype = struct.unpack_from('<I', data, offset)[0]
        offset += 4
        toffset = struct.unpack_from('<Q', data, offset)[0]
        offset += 8
        tensors[name] = {
            'name': name,
            'n_dims': n_dims,
            'dims': dims,
            'type': ttype,
            'offset': toffset,
        }

    # Data section starts at next alignment boundary (32 bytes for GGUF v3)
    alignment = 32
    if 'general.alignment' in kv:
        alignment = kv['general.alignment']
    data_start = (offset + alignment - 1) // alignment * alignment

    return kv, tensors, data_start

def read_f32_tensor(data, tensor_info, data_start):
    """Read F32 tensor data from mmap'd file."""
    assert tensor_info['type'] == GGML_TYPE_F32, \
        f"Expected F32 (type=0), got type={tensor_info['type']}"

    n_elements = 1
    for d in tensor_info['dims']:
        n_elements *= d

    start = data_start + tensor_info['offset']
    end = start + n_elements * 4  # 4 bytes per float32
    values = struct.unpack_from(f'<{n_elements}f', data, start)
    return list(values), tensor_info['dims']

def main():
    print(f"Reading GGUF: {GGUF_PATH}")
    file_size = os.path.getsize(GGUF_PATH)
    print(f"File size: {file_size / (1024**3):.2f} GiB")

    fd = os.open(GGUF_PATH, os.O_RDONLY)
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)

    kv, tensors, data_start = parse_gguf(mm)
    print(f"Data section starts at offset {data_start}")
    print()

    # Print KV metadata
    for k, v in kv.items():
        if isinstance(v, list) and len(v) > 10:
            print(f"  KV: {k} = [{v[0]}, ...] ({len(v)} elements)")
        else:
            print(f"  KV: {k} = {v}")
    print()

    # Find our tensors
    gate_name = 'blk.1.ffn_gate_inp.weight'
    bias_name = 'blk.1.exp_probs_b.bias'

    if gate_name not in tensors:
        print(f"ERROR: {gate_name} not found in GGUF")
        print("Available tensors:")
        for t in sorted(tensors.keys()):
            if 'blk.1' in t:
                info = tensors[t]
                print(f"  {t}: dims={info['dims']}, type={info['type']}")
        sys.exit(1)

    if bias_name not in tensors:
        print(f"ERROR: {bias_name} not found in GGUF")
        print("Available blk.1 tensors:")
        for t in sorted(tensors.keys()):
            if 'blk.1' in t:
                info = tensors[t]
                print(f"  {t}: dims={info['dims']}, type={info['type']}")
        sys.exit(1)

    gate_info = tensors[gate_name]
    bias_info = tensors[bias_name]
    print(f"Gate tensor: {gate_name}")
    print(f"  dims={gate_info['dims']}, type={gate_info['type']}, offset={gate_info['offset']}")
    print(f"Bias tensor: {bias_name}")
    print(f"  dims={bias_info['dims']}, type={bias_info['type']}, offset={bias_info['offset']}")
    print()

    # Read tensors
    print("Reading gate_inp weights...")
    gate_data, gate_dims = read_f32_tensor(mm, gate_info, data_start)
    print(f"  Read {len(gate_data)} floats, dims={gate_dims}")

    print("Reading exp_probs_b bias...")
    bias_data, bias_dims = read_f32_tensor(mm, bias_info, data_start)
    print(f"  Read {len(bias_data)} floats, dims={bias_dims}")
    print()

    # Verify dimensions
    # GGUF stores dimensions in [n_cols, n_rows] order for 2D
    # gate_inp should be [7168, 384] in GGUF = 384 rows of 7168 cols
    assert len(gate_data) == N_EMBD * N_EXPERT, \
        f"Gate size mismatch: {len(gate_data)} != {N_EMBD * N_EXPERT}"
    assert len(bias_data) == N_EXPERT, \
        f"Bias size mismatch: {len(bias_data)} != {N_EXPERT}"

    # Generate hidden vector -- same as Fortran test_router.f90
    # Fortran (1-based): x(i) = real(mod(i * 17, 257) - 128) / 128.0
    hidden = [((i * 17 % 257) - 128) / 128.0 for i in range(1, N_EMBD + 1)]
    print(f"Hidden vector: first 5 = {hidden[:5]}")
    print(f"Hidden vector: last 5  = {hidden[-5:]}")
    print()

    # Matrix-vector multiply: logits[r] = sum(gate[r*n_embd + c] * hidden[c])
    # Matches Fortran matvec_f32: row r uses base = (r-1) * n_cols
    # In GGUF flat storage, row 0 of gate is gate_data[0:N_EMBD],
    # row 1 is gate_data[N_EMBD:2*N_EMBD], etc.
    print("Computing matvec (384 dot products of 7168 elements)...")
    logits = []
    for r in range(N_EXPERT):
        base = r * N_EMBD
        acc = 0.0
        for c in range(N_EMBD):
            acc += gate_data[base + c] * hidden[c]
        logits.append(acc)

    print(f"  logits[0:5]   = {logits[:5]}")
    print(f"  logits min={min(logits):.6f}, max={max(logits):.6f}")
    print()

    # Sigmoid
    scores = []
    for i in range(N_EXPERT):
        x = logits[i]
        if x >= 0:
            s = 1.0 / (1.0 + math.exp(-x))
        else:
            ex = math.exp(x)
            s = ex / (1.0 + ex)
        scores.append(s)

    # Biased scores for selection
    biased = [scores[i] + bias_data[i] for i in range(N_EXPERT)]

    # Top-8 selection (same algorithm as Fortran topk)
    taken = [False] * N_EXPERT
    top8_ids = []
    for _ in range(N_EXPERT_USED):
        best_val = -1e30
        best_idx = 0
        for j in range(N_EXPERT):
            if not taken[j] and biased[j] > best_val:
                best_val = biased[j]
                best_idx = j

        top8_ids.append(best_idx)
        taken[best_idx] = True

    # Weights from ORIGINAL scores (not biased)
    weights = [scores[i] for i in top8_ids]

    # L1 normalize and scale
    wsum = sum(weights)
    if wsum > 1e-20:
        weights = [w / wsum * ROUTED_SCALING_FACTOR for w in weights]

    # Print results
    # Convert to 0-based for output (matching Fortran ids(i)-1 print)
    print("=" * 60)
    print("ROUTING RESULTS (blk.1)")
    print("=" * 60)
    print(f"  Expert IDs (0-based): {' '.join(str(i) for i in top8_ids)}")
    print(f"  Weights:              {' '.join(f'{w:.4f}' for w in weights)}")
    print(f"  Weight sum:           {sum(weights):.6f}")
    print(f"  Expected sum:         {ROUTED_SCALING_FACTOR:.6f}")
    print()

    # Compare with Fortran output
    fortran_ids = [263, 53, 27, 171, 173, 146, 220, 267]
    fortran_wts = [0.3518, 0.3524, 0.3580, 0.3430, 0.3569, 0.3510, 0.3617, 0.3522]
    print("Comparison with Fortran test_router output:")
    print(f"  Fortran IDs:     {' '.join(str(i) for i in fortran_ids)}")
    print(f"  Python  IDs:     {' '.join(str(i) for i in top8_ids)}")
    ids_match = top8_ids == fortran_ids
    print(f"  IDs match:       {'YES' if ids_match else 'NO'}")

    print(f"  Fortran weights: {' '.join(f'{w:.4f}' for w in fortran_wts)}")
    print(f"  Python  weights: {' '.join(f'{w:.4f}' for w in weights)}")
    max_wt_diff = max(abs(weights[i] - fortran_wts[i]) for i in range(N_EXPERT_USED))
    print(f"  Max weight diff: {max_wt_diff:.6f}")
    print()

    # Save reference vector
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w') as f:
        f.write("# Router reference vector for blk.1\n")
        f.write("# Generated from real K2.6 GGUF weights\n")
        f.write(f"# Hidden: x(i) = mod(i*17, 257) - 128) / 128.0, i=1..{N_EMBD}\n")
        f.write(f"# Gate: {gate_name}, dims={gate_dims}\n")
        f.write(f"# Bias: {bias_name}, dims={bias_dims}\n")
        f.write(f"# routed_scaling_factor = {ROUTED_SCALING_FACTOR}\n")
        f.write(f"# n_expert={N_EXPERT}, n_expert_used={N_EXPERT_USED}\n")
        f.write("#\n")
        f.write(f"n_expert_used {N_EXPERT_USED}\n")
        for k in range(N_EXPERT_USED):
            # Store 0-based IDs
            f.write(f"expert {top8_ids[k]} {weights[k]:.10f}\n")
        f.write(f"weight_sum {sum(weights):.10f}\n")
        # Also store a few logits for intermediate validation
        f.write("#\n")
        f.write("# Selected logits and scores for debugging:\n")
        for k in range(N_EXPERT_USED):
            eid = top8_ids[k]
            f.write(f"# expert {eid}: logit={logits[eid]:.10f} "
                    f"score={scores[eid]:.10f} "
                    f"bias={bias_data[eid]:.10f} "
                    f"biased={biased[eid]:.10f}\n")

    print(f"Reference saved to: {OUTPUT_PATH}")

    mm.close()
    os.close(fd)

if __name__ == '__main__':
    main()
