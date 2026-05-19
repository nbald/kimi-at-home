#!/usr/bin/env python3
"""Generate reference vector for Kimi K2.6 MoE router (blk.1).

Reads real weights from GGUF shard, computes routing with the same
deterministic hidden vector as test_router.f90, saves reference output.

Uses only Python stdlib (struct, mmap, math) -- no numpy needed.
"""
import argparse
import struct
import mmap
import math
import os
import re
import sys
from pathlib import Path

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

EXPERT_GATING_NONE = 0
EXPERT_GATING_SOFTMAX = 1
EXPERT_GATING_SIGMOID = 2
EXPERT_GATING_SOFTMAX_WEIGHT = 3


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the blk.N MoE router reference vector from a Kimi GGUF shard.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Environment overrides:
  KIMI_ENGINE_ROOT   repository root
  KIMI_DEFAULTS_FILE shared fallback values
  KIMI_K26_GGUF_DIR  directory containing Kimi K2.6 GGUF shards
  GGUF               GGUF shard containing the selected layer router tensors
  METADATA_GGUF      GGUF shard containing model metadata
  OUTPUT             output reference-vector path
  KIMI_DRY_RUN=1     print resolved settings without reading the GGUF
""",
    )
    parser.add_argument("--gguf", help="GGUF shard path (default: $GGUF or K2.6 shard 00002 under $KIMI_K26_GGUF_DIR)")
    parser.add_argument("--gguf-dir", help="directory containing Kimi K2.6 GGUF shards")
    parser.add_argument("--metadata-gguf", help="GGUF shard with model metadata (default: $METADATA_GGUF or split shard 00001)")
    parser.add_argument("--output", help="output path (default: tests/vectors/router_blk1_ref.txt)")
    parser.add_argument("--layer", type=int, default=1, help="MoE layer index to generate (default: 1)")
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings and exit")
    return parser.parse_args()


def env_flag(name):
    return os.environ.get(name, "").lower() in ("1", "true", "yes", "on")


def repo_root_from_env():
    if os.environ.get("KIMI_ENGINE_ROOT"):
        return Path(os.environ["KIMI_ENGINE_ROOT"]).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def path_from_root(root, value):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return root / path


def load_shared_defaults(root):
    path = Path(os.environ.get("KIMI_DEFAULTS_FILE", root / "kimi-common.env"))
    defaults = {}
    if not path.is_file():
        raise SystemExit(f"defaults file not found: {path}")
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        defaults[key.strip()] = os.path.expandvars(value.strip())
    return defaults


def shared_default(defaults, name):
    try:
        return defaults[name]
    except KeyError as exc:
        raise SystemExit(f"missing {name} in shared defaults") from exc


def infer_metadata_gguf_path(gguf_path):
    name = gguf_path.name
    meta_name = re.sub(r"-\d{5}-of-(\d{5}\.gguf)$", r"-00001-of-\1", name)
    if meta_name != name:
        return gguf_path.with_name(meta_name)
    return gguf_path


def build_config(args):
    root = repo_root_from_env()
    defaults = load_shared_defaults(root)
    gguf_dir = path_from_root(
        root,
        str(args.gguf_dir or os.environ.get("KIMI_K26_GGUF_DIR") or shared_default(
            defaults, "KIMI_DEFAULT_K26_GGUF_DIR"
        )),
    )
    if args.gguf or os.environ.get("GGUF"):
        gguf_path = path_from_root(root, args.gguf or os.environ["GGUF"])
    else:
        gguf_path = gguf_dir / shared_default(defaults, "KIMI_DEFAULT_GGUF_Q4_SHARD")
    if args.metadata_gguf or os.environ.get("METADATA_GGUF"):
        metadata_gguf_path = path_from_root(root, args.metadata_gguf or os.environ["METADATA_GGUF"])
    else:
        metadata_gguf_path = infer_metadata_gguf_path(gguf_path)
    output_path = path_from_root(
        root,
        args.output
        or os.environ.get("OUTPUT", "tests/vectors/router_blk1_ref.txt"),
    )
    return {
        "repo_root": root,
        "gguf_dir": gguf_dir,
        "gguf_path": gguf_path,
        "metadata_gguf_path": metadata_gguf_path,
        "output_path": output_path,
        "layer": args.layer,
        "dry_run": args.dry_run or env_flag("KIMI_DRY_RUN"),
    }


def print_config(config):
    print("=== Router reference generator ===")
    print(f"Repo: {config['repo_root']}")
    print(f"GGUF dir: {config['gguf_dir']}")
    print(f"GGUF: {config['gguf_path']}")
    print(f"Metadata GGUF: {config['metadata_gguf_path']}")
    print(f"Output: {config['output_path']}")
    print(f"Layer: {config['layer']}")


def required_kv(kv, key):
    if key not in kv:
        raise KeyError(f"Required GGUF key missing: {key}")
    return kv[key]


def has_model_metadata(kv):
    pfx = metadata_prefix(kv)
    required = (
        "embedding_length",
        "expert_count",
        "expert_used_count",
        "expert_weights_scale",
    )
    return all(pfx + key in kv for key in required)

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


def parse_gguf_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        try:
            return parse_gguf(mm)
        finally:
            mm.close()
    finally:
        os.close(fd)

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


def metadata_prefix(kv):
    arch = kv.get("general.architecture", "deepseek2")
    return f"{arch}."


def model_params_from_kv(kv):
    pfx = metadata_prefix(kv)
    return {
        "prefix": pfx,
        "n_embd": int(required_kv(kv, pfx + "embedding_length")),
        "n_expert": int(required_kv(kv, pfx + "expert_count")),
        "n_expert_used": int(required_kv(kv, pfx + "expert_used_count")),
        "routed_scaling_factor": float(required_kv(kv, pfx + "expert_weights_scale")),
        "expert_gating_func": int(kv.get(pfx + "expert_gating_func", 0)),
        "expert_weights_norm": int(kv.get(pfx + "expert_weights_norm", 1)),
    }


def main():
    args = parse_args()
    config = build_config(args)
    print_config(config)
    if config["dry_run"]:
        print("Dry run: no GGUF will be opened and no reference vector will be written.")
        return 0

    if config["layer"] < 0:
        print(f"ERROR: --layer must be non-negative, got {config['layer']}", file=sys.stderr)
        return 1
    if not config["gguf_path"].is_file():
        print(f"ERROR: GGUF shard not found: {config['gguf_path']}", file=sys.stderr)
        return 1
    if not config["metadata_gguf_path"].is_file():
        print(f"ERROR: metadata GGUF shard not found: {config['metadata_gguf_path']}", file=sys.stderr)
        return 1

    print(f"Reading GGUF: {config['gguf_path']}")
    file_size = os.path.getsize(config["gguf_path"])
    print(f"File size: {file_size / (1024**3):.2f} GiB")

    fd = os.open(config["gguf_path"], os.O_RDONLY)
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

    metadata_kv = kv
    if not has_model_metadata(metadata_kv):
        if config["metadata_gguf_path"] == config["gguf_path"]:
            print("ERROR: selected GGUF does not contain model metadata", file=sys.stderr)
            mm.close()
            os.close(fd)
            return 1
        print(f"Reading metadata GGUF: {config['metadata_gguf_path']}")
        metadata_kv, _, _ = parse_gguf_path(config["metadata_gguf_path"])
        print()

    try:
        params = model_params_from_kv(metadata_kv)
    except KeyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        mm.close()
        os.close(fd)
        return 1

    n_embd = params["n_embd"]
    n_expert = params["n_expert"]
    n_expert_used = params["n_expert_used"]
    routed_scaling_factor = params["routed_scaling_factor"]
    print("Resolved model parameters:")
    print(f"  metadata prefix: {params['prefix']}")
    print(f"  n_embd={n_embd}, n_expert={n_expert}, n_expert_used={n_expert_used}")
    print(f"  routed_scaling_factor={routed_scaling_factor}")
    print(f"  expert_gating_func={params['expert_gating_func']}")
    print(f"  expert_weights_norm={params['expert_weights_norm']}")
    if params["expert_gating_func"] != EXPERT_GATING_SIGMOID:
        print(
            "ERROR: this reference generator expects sigmoid expert gating "
            f"(GGUF value {EXPERT_GATING_SIGMOID})",
            file=sys.stderr,
        )
        mm.close()
        os.close(fd)
        return 1
    if params["expert_weights_norm"] == 0:
        print("ERROR: this reference generator expects normalized expert weights", file=sys.stderr)
        mm.close()
        os.close(fd)
        return 1
    print()

    # Find our tensors
    layer = config["layer"]
    gate_name = f'blk.{layer}.ffn_gate_inp.weight'
    bias_name = f'blk.{layer}.exp_probs_b.bias'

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
    # gate_inp should be [n_embd, n_expert] in GGUF = n_expert rows.
    assert len(gate_data) == n_embd * n_expert, \
        f"Gate size mismatch: {len(gate_data)} != {n_embd * n_expert}"
    assert gate_dims == [n_embd, n_expert], \
        f"Gate dims mismatch: {gate_dims} != {[n_embd, n_expert]}"
    assert len(bias_data) == n_expert, \
        f"Bias size mismatch: {len(bias_data)} != {n_expert}"
    assert bias_dims == [n_expert], \
        f"Bias dims mismatch: {bias_dims} != {[n_expert]}"

    # Generate hidden vector -- same as Fortran test_router.f90
    # Fortran (1-based): x(i) = real(mod(i * 17, 257) - 128) / 128.0
    hidden = [((i * 17 % 257) - 128) / 128.0 for i in range(1, n_embd + 1)]
    print(f"Hidden vector: first 5 = {hidden[:5]}")
    print(f"Hidden vector: last 5  = {hidden[-5:]}")
    print()

    # Matrix-vector multiply: logits[r] = sum(gate[r*n_embd + c] * hidden[c])
    # Matches Fortran matvec_f32: row r uses base = (r-1) * n_cols
    # In GGUF flat storage, row 0 of gate is gate_data[0:N_EMBD],
    # row 1 is gate_data[N_EMBD:2*N_EMBD], etc.
    print(f"Computing matvec ({n_expert} dot products of {n_embd} elements)...")
    logits = []
    for r in range(n_expert):
        base = r * n_embd
        acc = 0.0
        for c in range(n_embd):
            acc += gate_data[base + c] * hidden[c]
        logits.append(acc)

    print(f"  logits[0:5]   = {logits[:5]}")
    print(f"  logits min={min(logits):.6f}, max={max(logits):.6f}")
    print()

    # Sigmoid
    scores = []
    for i in range(n_expert):
        x = logits[i]
        if x >= 0:
            s = 1.0 / (1.0 + math.exp(-x))
        else:
            ex = math.exp(x)
            s = ex / (1.0 + ex)
        scores.append(s)

    # Biased scores for selection
    biased = [scores[i] + bias_data[i] for i in range(n_expert)]

    # Top-8 selection (same algorithm as Fortran topk)
    taken = [False] * n_expert
    top8_ids = []
    for _ in range(n_expert_used):
        best_val = -1e30
        best_idx = 0
        for j in range(n_expert):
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
        weights = [w / wsum * routed_scaling_factor for w in weights]

    # Print results
    # Convert to 0-based for output (matching Fortran ids(i)-1 print)
    print("=" * 60)
    print("ROUTING RESULTS (blk.1)")
    print("=" * 60)
    print(f"  Expert IDs (0-based): {' '.join(str(i) for i in top8_ids)}")
    print(f"  Weights:              {' '.join(f'{w:.4f}' for w in weights)}")
    print(f"  Weight sum:           {sum(weights):.6f}")
    print(f"  Expected sum:         {routed_scaling_factor:.6f}")
    print()

    # Save reference vector
    config["output_path"].parent.mkdir(parents=True, exist_ok=True)
    with open(config["output_path"], 'w') as f:
        f.write(f"# Router reference vector for blk.{layer}\n")
        f.write("# Generated from real K2.6 GGUF weights\n")
        f.write(f"# Hidden: x(i) = mod(i*17, 257) - 128) / 128.0, i=1..{n_embd}\n")
        f.write(f"# Gate: {gate_name}, dims={gate_dims}\n")
        f.write(f"# Bias: {bias_name}, dims={bias_dims}\n")
        f.write(f"# routed_scaling_factor = {routed_scaling_factor}\n")
        f.write(f"# n_expert={n_expert}, n_expert_used={n_expert_used}\n")
        f.write("#\n")
        f.write(f"n_expert_used {n_expert_used}\n")
        for k in range(n_expert_used):
            # Store 0-based IDs
            f.write(f"expert {top8_ids[k]} {weights[k]:.10f}\n")
        f.write(f"weight_sum {sum(weights):.10f}\n")
        # Also store a few logits for intermediate validation
        f.write("#\n")
        f.write("# Selected logits and scores for debugging:\n")
        for k in range(n_expert_used):
            eid = top8_ids[k]
            f.write(f"# expert {eid}: logit={logits[eid]:.10f} "
                    f"score={scores[eid]:.10f} "
                    f"bias={bias_data[eid]:.10f} "
                    f"biased={biased[eid]:.10f}\n")

    print(f"Reference saved to: {config['output_path']}")

    mm.close()
    os.close(fd)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
