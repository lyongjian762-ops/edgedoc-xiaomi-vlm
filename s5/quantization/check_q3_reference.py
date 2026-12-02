"""Independently verify the real Q3 codes and dequantization against original BF16 weights."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    with safe_open(a.checkpoint, framework="pt", device="cpu") as f:
        w = f.get_tensor("model.language_model.layers.0.mlp.up_proj.weight").bfloat16().reshape(3584, 16, 64)
    # Derive the unsigned 3-bit code and pair of quantization parameters directly.
    minimum = w.amin(dim=-1, keepdim=True)
    maximum = w.amax(dim=-1, keepdim=True)
    scale = (maximum - minimum) / 7
    code = torch.round((w - minimum) / scale).clamp(0, 7).to(torch.uint8).numpy().reshape(-1)
    offset = minimum + 4 * scale
    params = torch.stack([offset.flatten(), scale.flatten()], dim=-1).float().numpy().astype("<f2")
    raw = (a.fixtures / "q3-64/up_proj.mnn.weight").read_bytes()
    header = 14
    main = 3584 * 1024 * 3 // 8
    unpacked = np.unpackbits(np.frombuffer(raw[header:header + main], dtype=np.uint8), bitorder="big").reshape(-1, 3)
    observed = (unpacked @ np.array([4, 2, 1])).astype(np.uint8)
    assert len(observed) == len(code)
    mismatches = int(np.count_nonzero(observed != code))
    alpha_same = raw[header + main:] == params.tobytes()
    # This calculation does not decode the packed bitstream at all.
    q = code.astype(np.float32).reshape(3584, 16, 64) - 4
    fp = params.astype(np.float32).reshape(3584, 16, 2)
    reconstructed = q * fp[:, :, 1, None] + fp[:, :, 0, None]
    x = np.fromfile(a.fixtures / "input.f32", dtype="<f4").reshape(268, 1024)[-1]
    direct = x @ reconstructed.reshape(3584, 1024).T
    packed_ref = np.fromfile(a.fixtures / "q3-64/reference-quant.f32", dtype="<f4")
    error = float(np.linalg.norm(direct - packed_ref) / np.linalg.norm(packed_ref))
    report = {"codes": len(code), "code_mismatches": mismatches, "fp16_parameters_byte_identical": alpha_same,
              "direct_vs_packed_reference_relative_l2": error}
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    assert mismatches == 0 and alpha_same and error < 1e-6


if __name__ == "__main__":
    main()
