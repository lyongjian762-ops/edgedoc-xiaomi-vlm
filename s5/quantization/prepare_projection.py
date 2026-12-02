"""Create real up_proj Q4/64, Q4/128 and Q3/64 fixtures with independent references."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import site
import sys
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open

IN, OUT = 1024, 3584
LAYER = "/layers.0/mlp/up_proj/Linear"
CHECKPOINT_KEY = "model.language_model.layers.0.mlp.up_proj.weight"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def packed_reference(path, bit, block, external, input_row):
    """Decode the external bitstream directly, without calling MNN or the exporter."""
    raw = path.read_bytes()
    _, weight_len, alpha_len, bias_len, extra_len = external
    header = 1 + 4 + 1 + (1 << bit)
    assert raw[:1] == b"\x02"
    assert np.frombuffer(raw[1:5], dtype="<i2").tolist() == [OUT, IN]
    qmap = np.frombuffer(raw[6:header], dtype=np.int8)
    assert qmap.tolist() == list(range(-(1 << (bit - 1)), 1 << (bit - 1)))
    assert raw[5] == 1 << bit and bias_len == extra_len == 0
    assert weight_len - header == OUT * IN * bit // 8
    assert alpha_len == OUT * (IN // block) * 2 * 2 and len(raw) == weight_len + alpha_len
    data = np.frombuffer(raw[header:weight_len], dtype=np.uint8)
    bits = np.unpackbits(data, bitorder="big").reshape(-1, bit)
    code = (bits @ (1 << np.arange(bit - 1, -1, -1))).reshape(OUT, IN)
    codes = qmap[code].reshape(OUT, IN // block, block).astype(np.float32)
    alpha = np.frombuffer(raw[weight_len:], dtype="<f2").reshape(OUT, IN // block, 2).astype(np.float32)
    weights = codes * alpha[:, :, 1, None] + alpha[:, :, 0, None]
    return (input_row @ weights.reshape(OUT, IN).T).astype("<f4")


def encode(quant, weight, bit, block):
    packed, alpha = quant(weight, bit, block, False, False, False)
    offset = 1 << (bit - 1)
    header = b"\x02" + np.array([OUT, IN], dtype="<i2").tobytes() + bytes([2 * offset])
    header += np.arange(-offset, offset, dtype=np.int8).tobytes()
    buf = packed.numpy().tobytes()
    scales = alpha.numpy().astype("<f2").tobytes()
    return header + buf + scales, [0, len(header) + len(buf), len(scales), 0, 0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "baseline", "candidate", "mnn_source", "mnn_site", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.output.mkdir()
    torch.set_num_threads(4)
    shutil.copy2(args.baseline / "input.f32", args.output / "input.f32")
    shutil.copy2(args.baseline / "reference-bf16-weights.f32", args.output / "reference-bf16-weights.f32")
    x = np.fromfile(args.output / "input.f32", dtype="<f4").reshape(268, IN)[-1]
    ref = np.fromfile(args.output / "reference-bf16-weights.f32", dtype="<f4").reshape(268, OUT)[-1]
    base = args.output / "q4-64"
    base.mkdir()
    for name in ("up_proj.json", "up_proj.mnn", "up_proj.mnn.weight"):
        shutil.copy2(args.baseline / name, base / name)
    graph4 = json.loads((base / "up_proj.json").read_text())
    op = graph4["oplists"][1]
    assert op["name"] == LAYER and op["main"]["quanParameter"]["aMaxOrBits"] == 4

    # Prove the isolated exporter setup reproduces the exact original Q4 fixture before Q3.
    sys.path.insert(0, str(args.mnn_source / "transformers/llm/export"))
    from utils.torch_utils import quant
    with safe_open(args.checkpoint, framework="pt", device="cpu") as f:
        w = f.get_tensor(CHECKPOINT_KEY)
    assert list(w.shape) == [OUT, IN]
    original = (base / "up_proj.mnn.weight").read_bytes()
    matched = None
    for dtype in (torch.float32, torch.bfloat16):
        buffer, _ = encode(quant, w.to(dtype), 4, 64)
        if buffer == original:
            matched = dtype
            break
    if matched is None:
        raise ValueError("could not reproduce the exact original Q4 buffer from the checkpoint")
    print("Reproduced baseline Q4 weight byte-for-byte from", matched)

    # Extract the candidate projection from its genuine exported full graph, not a new approximation.
    candidate = args.output / "q4-128"
    candidate.mkdir()
    full_graph = json.loads((args.candidate / "llm.mnn.json").read_text())
    selected, = (o for o in full_graph["oplists"] if o["name"] == LAYER)
    selected = copy.deepcopy(selected)
    ext = selected["main"]["external"]
    with (args.candidate / "llm.mnn.weight").open("rb") as f:
        f.seek(ext[0]); data = f.read(sum(ext[1:]))
    assert len(data) == sum(ext[1:]) and selected["main"]["quanParameter"]["aMaxOrBits"] == 4
    (candidate / "up_proj.mnn.weight").write_bytes(data)
    selected["main"]["external"][0] = 0
    selected["inputIndexes"], selected["outputIndexes"] = [0], [1]
    graph128 = copy.deepcopy(graph4)
    graph128["oplists"][1] = selected

    # Change just the isolated layer's bit width, retaining the original block and exact MNN format.
    q3 = args.output / "q3-64"
    q3.mkdir()
    data3, ext3 = encode(quant, w.to(matched), 3, 64)
    (q3 / "up_proj.mnn.weight").write_bytes(data3)
    graph3 = copy.deepcopy(graph4)
    selected3 = graph3["oplists"][1]
    selected3["main"]["external"] = ext3
    selected3["main"]["quanParameter"]["aMaxOrBits"] = 3

    site.addsitedir(str(args.mnn_site))
    from MNN.tools import mnnconvert
    for folder, graph in ((candidate, graph128), (q3, graph3)):
        source = folder / "up_proj.json"
        source.write_text(json.dumps(graph, indent=2) + "\n")
        # MNN's converter is a Python entry point; avoid mutating the original fixture.
        sys.argv = ["mnnconvert", "-f", "JSON", "--modelFile", str(source), "--MNNModel", str(folder / "up_proj.mnn")]
        mnnconvert.main()
        assert (folder / "up_proj.mnn").stat().st_size > 0

    manifests = {}
    for folder, graph, bit, block in ((base, graph4, 4, 64), (candidate, graph128, 4, 128), (q3, graph3, 3, 64)):
        ext = graph["oplists"][1]["main"]["external"]
        reference = packed_reference(folder / "up_proj.mnn.weight", bit, block, ext, x)
        reference.tofile(folder / "reference-quant.f32")
        error = float(np.linalg.norm(reference - ref) / np.linalg.norm(ref))
        manifests[folder.name] = {"bit": bit, "block": block, "external": ext,
                                  "weight_bytes": (folder / "up_proj.mnn.weight").stat().st_size,
                                  "relative_l2_vs_bf16": error,
                                  "files": {f.name: sha(f) for f in sorted(folder.iterdir()) if f.is_file()}}
        print(folder.name, manifests[folder.name]["weight_bytes"], "relative_L2_vs_BF16", error)
    (args.output / "manifest.json").write_text(json.dumps({"layer": LAYER, "shape": [OUT, IN],
        "checkpoint_dtype_matching_q4": str(matched), "baseline_reproduced_bytewise": True,
        "input_sha256": sha(args.output / "input.f32"), "variants": manifests}, indent=2) + "\n")


if __name__ == "__main__":
    main()
