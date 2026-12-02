"""Reuse the exact archived Q4 lm_head graph, capture a real Decode operand."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "image", "prompt", "archived_head", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    old = json.loads((a.archived_head / "manifest.json").read_text())
    weight = a.archived_head / "lm_head.mnn.weight"
    graph = a.archived_head / "lm_head.mnn"
    assert sha(weight) == old["files"][weight.name] and sha(graph) == old["files"][graph.name]
    assert sha(a.image) == old["source_image_sha256"]
    torch.set_num_threads(4)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.checkpoint, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="eager").eval()
    processor = AutoProcessor.from_pretrained(a.checkpoint, local_files_only=True)
    rows, shapes = [], []
    def hook(_module, args):
        x = args[0].detach()
        shapes.append(list(x.shape))
        rows.append(x[0, -1].float().contiguous().numpy().copy())
    prompt = a.prompt.read_text(encoding="utf8").strip()
    msg = [{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
    rendered = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    with Image.open(a.image) as im:
        assert im.size == (448,448)
        inputs = processor(text=[rendered], images=[im.convert("RGB")], return_tensors="pt")
    with torch.inference_mode(), model.lm_head.register_forward_pre_hook(hook):
        out = model.generate(**inputs, max_new_tokens=2, do_sample=False, use_cache=True)
    ids = out[0,inputs["input_ids"].shape[-1]:].tolist()
    assert len(rows) == 2 and ids == [550,220] and shapes[1] == [1,1,1024], (shapes,ids)
    x = rows[1]
    assert x.shape == (1024,) and np.isfinite(x).all()
    del model
    x.astype("<f4").tofile(a.output / "input.f32")
    # Use blockwise reference to avoid expanding the full 143 MB packed head
    # to an enormous FP32 weight matrix in host memory.
    inc, outc = 1024, 248320
    wlen, alen, bias, extra = old["quantized_weights"]["external_sizes"]
    assert (wlen, alen, bias, extra) == (26+inc*outc//2,outc*inc//64*4,0,0)
    raw = np.memmap(weight, mode="r", dtype=np.uint8)
    assert raw[0] == 2 and np.frombuffer(raw[1:9], dtype="<i4").tolist() == [outc,inc]
    assert raw[9] == 16 and raw[10:26].view(np.int8).tolist() == list(range(-8,8))
    packed = raw[26:wlen].reshape(outc, inc//2)
    alpha = raw[wlen:].view("<f2").reshape(outc,inc//64,2)
    reference = np.empty(outc,dtype="<f4")
    for start in range(0,outc,1024):
        w = packed[start:start+1024]
        q = np.empty((len(w),inc),dtype=np.int8)
        q[:,0::2] = (w>>4).astype(np.int8)-8
        q[:,1::2] = (w&15).astype(np.int8)-8
        a32 = alpha[start:start+len(w)].astype(np.float32)
        matrix = q.reshape(len(w),inc//64,64)*a32[:,:,1,None]+a32[:,:,0,None]
        reference[start:start+len(w)] = matrix.reshape(len(w),inc)@x
    assert np.isfinite(reference).all()
    reference.tofile(a.output/"reference-q4.f32")
    report = {"source":"second BF16 language forward (true single-token Decode), archived exact MNN Q4 head graph",
        "shapes":shapes,"generated_token_ids":ids,"graph_sha256":sha(graph),"weight_sha256":sha(weight),
        "input_sha256":sha(a.output/"input.f32"),"reference_sha256":sha(a.output/"reference-q4.f32"),
        "input_width":inc,"output_width":outc,"reference_argmax":int(reference.argmax())}
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
