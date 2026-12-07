"""Apply OpenUncensored rank-2 edit.safetensors to Qwen4-35B-A3B-oQ8e-mtp via APFS CoW."""
import argparse
import ctypes
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

EDIT_SHA256 = "e21d8173df3f732ae308ce8fbcee6bdf97f51701817b956d5c45ad21a009ce91"
PARTS = ("weight", "scales", "biases")
CHUNK_EXPERTS = 64


class TensorSlice:
    def __init__(self, path: Path, header_size: int, meta: dict):
        self.path = path
        start, end = meta["data_offsets"]
        self.offset = header_size + start
        self.nbytes = end - start
        self.shape = tuple(meta["shape"])
        self.dtype = meta["dtype"]
        self.experts = self.shape[0] if len(self.shape) == 3 else 1
        self.stride = self.nbytes // self.experts
        elem_size = {"BF16": 2, "U32": 4}[self.dtype]
        if self.nbytes != int(np.prod(self.shape)) * elem_size or header_size + end > path.stat().st_size:
            raise ValueError(f"Invalid tensor range in {path}")

    def read_chunk(self, start_e: int, count: int) -> mx.array:
        with self.path.open("rb") as f:
            buf = os.pread(f.fileno(), self.stride * count, self.offset + start_e * self.stride)
        np_dtype = "<u2" if self.dtype == "BF16" else "<u4"
        shape = (count, *self.shape[-2:]) if len(self.shape) == 3 else self.shape
        arr = mx.array(np.frombuffer(buf, dtype=np_dtype).reshape(shape))
        return arr.view(mx.bfloat16) if self.dtype == "BF16" else arr

    def write_chunk(self, stage: Path, start_e: int, count: int, data: bytes) -> None:
        if len(data) != self.stride * count:
            raise ValueError(f"Requantized size mismatch: {len(data)} != {self.stride * count}")
        with (stage / self.path.name).open("r+b") as f:
            written = os.pwrite(f.fileno(), data, self.offset + start_e * self.stride)
            if written != len(data):
                raise OSError("Incomplete pwrite")


def build_plan(source: Path, edit_path: Path):
    if hashlib.sha256(edit_path.read_bytes()).hexdigest() != EDIT_SHA256:
        raise ValueError("Unexpected edit.safetensors SHA-256")
    edits = mx.load(str(edit_path))
    qcfg = json.loads((source / "config.json").read_bytes())["quantization"]
    defaults = {k: qcfg[k] for k in ("group_size", "bits", "mode") if k in qcfg}
    index = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]

    headers = {}
    for shard in set(index.values()):
        if Path(shard).name != shard:
            raise ValueError(f"Expected flat shard name: {shard}")
        with (source / shard).open("rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            headers[shard] = (8 + hlen, json.loads(f.read(hlen)))

    plan = []
    for name in sorted(k[:-2] for k in edits if k.endswith(".B")):
        key = (
            name.removesuffix(".weight")
            .replace("model.language_model.", "language_model.model.")
            .replace(".experts.", ".switch_mlp.")
        )
        basis = edits[name + ".B"].astype(mx.float32)
        strength = float(edits[name + ".s"].item())
        opts = qcfg.get(key, defaults)
        opts = {"group_size": opts["group_size"], "bits": opts["bits"], "mode": opts["mode"]}
        parts = []
        for suf in PARTS:
            full = f"{key}.{suf}"
            shard = index[full]
            hsize, hmeta = headers[shard]
            parts.append(TensorSlice(source / shard, hsize, hmeta[full]))
        w, sc, bi = parts
        if not (
            basis.shape == (2048, 2)
            and strength == 1.5
            and opts["mode"] == "affine"
            and opts["bits"] == 8
            and opts["group_size"] in (64, 128)
            and len(w.shape) in (2, 3)
            and w.dtype == "U32"
            and sc.dtype == bi.dtype == "BF16"
            and sc.shape == bi.shape
            and w.shape[:-1] == sc.shape[:-1]
            and w.shape[-2] == basis.shape[0]
            and w.shape[-1] * 32 == sc.shape[-1] * opts["group_size"] * opts["bits"]
        ):
            raise ValueError(f"Incompatible layout for {key}: {opts}, {w.shape}")
        plan.append((key, basis, strength, opts, parts))

    if len(plan) != 78 or len(edits) != 156:
        raise ValueError(f"Expected 78 targets / 156 edit tensors, got {len(plan)} / {len(edits)}")
    return plan


def edit_chunk(basis: mx.array, strength: float, opts: dict, parts, start_e: int, count: int):
    w, sc, bi = (p.read_chunk(start_e, count) for p in parts)
    orig = mx.dequantize(w, sc, bi, dtype=mx.float32, **opts)
    # Apply rank-2 subspace edit in FP32, then quantize directly from BF16 so codes match stored BF16 scales/biases.
    edited = orig - strength * mx.matmul(basis, mx.matmul(basis.T, orig))
    qw, qsc, qbi = mx.quantize(edited.astype(mx.bfloat16), **opts)
    mx.eval(qw, qsc, qbi)
    out = (qw, qsc.view(mx.uint16), qbi.view(mx.uint16))
    return tuple(np.asarray(a).tobytes() for a in out)


def convert(source: Path, edit_path: Path, output: Path):
    t0 = time.monotonic()
    plan = build_plan(source, edit_path)

    if os.path.lexists(output) or output.resolve().is_relative_to(source):
        raise ValueError(f"Output must be a new path outside source: {output}")
    files = [p for p in source.iterdir() if not p.name.startswith(".")]
    if any(not p.is_file() or p.is_symlink() for p in files):
        raise ValueError("Source must be a flat directory of regular files")

    same_volume = source.stat().st_dev == output.parent.stat().st_dev
    touched_shards = sorted({p.path for *_, parts in plan for p in parts})
    required = sum(p.stat().st_size for p in touched_shards) if same_volume else sum(p.stat().st_size for p in files)
    if shutil.disk_usage(output.parent).free < required + 1024**3:
        raise OSError(f"Insufficient free space (need ~{required / 1e9:.2f} GB)")

    # Record pre-edit digest of first touched shard to assert CoW leaves source untouched.
    sentinel = touched_shards[0]
    sentinel_before = hashlib.file_digest(sentinel.open("rb"), "sha256").hexdigest()

    libc = ctypes.CDLL(None, use_errno=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".oq8e-uncensored-") as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        for path in files:
            dst = stage / path.name
            if same_volume:
                if libc.clonefile(os.fsencode(path), os.fsencode(dst), 0):
                    raise OSError(ctypes.get_errno(), "APFS clonefile failed", str(path))
            else:
                shutil.copyfile(path, dst)

        for idx, (key, basis, strength, opts, parts) in enumerate(plan, 1):
            n_exp = parts[0].experts
            step = CHUNK_EXPERTS if n_exp > 1 else 1
            for start_e in range(0, n_exp, step):
                cnt = min(step, n_exp - start_e)
                blobs = edit_chunk(basis, strength, opts, parts, start_e, cnt)
                for part, blob in zip(parts, blobs):
                    part.write_chunk(stage, start_e, cnt, blob)
            if idx % 13 == 0 or idx == len(plan):
                print(f"[{idx:2d}/{len(plan)}] edited {key} ({time.monotonic() - t0:.1f}s)", flush=True)

        if libc.renamex_np(os.fsencode(stage), os.fsencode(output), 4):
            raise OSError(ctypes.get_errno(), "renamex_np failed", str(output))

    sentinel_after = hashlib.file_digest(sentinel.open("rb"), "sha256").hexdigest()
    assert sentinel_before == sentinel_after, "Source shard changed unexpectedly!"
    print(f"DONE: {output} in {time.monotonic() - t0:.1f}s (source sentinel unchanged)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--edit", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    convert(args.source.resolve(), args.edit.resolve(), args.output.expanduser().absolute())
