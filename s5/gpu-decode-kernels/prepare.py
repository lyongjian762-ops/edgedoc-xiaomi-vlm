"""Extract four real Q4/64 MNN projections and capture one-token HF Decode inputs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import site
import sys

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

LAYERS = {
    "qkv": ("/layers.0/self_attn/in_proj_qkv/Linear", 1024, 6144),
    "gate": ("/layers.0/mlp/gate_proj/Linear", 1024, 3584),
    "up": ("/layers.0/mlp/up_proj/Linear", 1024, 3584),
    "down": ("/layers.0/mlp/down_proj/Linear", 3584, 1024),
}
BASE_WEIGHT_SHA = "603a2025baa1e4c5ae23b88129f398c0fac682a4892ec78d00da960f8b73b8d9"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture(args):
    torch.set_num_threads(4)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(args.checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager").eval()
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    layer = model.model.language_model.layers[0]
    modules = {"qkv":layer.linear_attn.in_proj_qkv, "gate":layer.mlp.gate_proj, "up":layer.mlp.up_proj, "down":layer.mlp.down_proj}
    rows = {}; sequences={k:[] for k in modules}
    def get_hook(name):
        def hook(_module, inputs):
            x = inputs[0].detach(); sequences[name].append(list(x.shape))
            if x.ndim == 3 and tuple(x.shape[:2]) == (1, 1):
                rows[name] = x[0,0].float().contiguous().numpy().copy()
        return hook
    handles=[module.register_forward_pre_hook(get_hook(name)) for name,module in modules.items()]
    prompt = args.prompt.read_text(encoding="utf-8").strip()
    msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
    rendered=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    with Image.open(args.image) as im:
        assert im.size == (448,448)
        inputs=processor(text=[rendered],images=[im.convert("RGB")],return_tensors="pt")
    try:
        with torch.inference_mode():
            output=model.generate(**inputs,max_new_tokens=2,do_sample=False,use_cache=True)
    finally:
        for h in handles:h.remove()
    assert set(rows)==set(LAYERS),sequences
    return rows,sequences,output[0,inputs["input_ids"].shape[-1]:].tolist()


def q4_ref(weights, sizes, input_width, output_width, x):
    wlen, alen, bias, extra = sizes
    assert bias == extra == 0
    # Header from the existing MNN Q4/64 export: two 16-bit dimensions,
    # 16 signed code values, packed high/low nibbles, FP16 offset+scale.
    assert weights[:1]==b"\x02" and list(np.frombuffer(weights[1:5],dtype="<i2"))==[output_width,input_width]
    assert weights[5]==16 and np.frombuffer(weights[6:22],dtype=np.int8).tolist()==list(range(-8,8))
    assert wlen==22+input_width*output_width//2 and alen==output_width*(input_width//64)*4
    packed=np.frombuffer(weights[22:wlen],dtype=np.uint8)
    code=np.empty(packed.size*2,dtype=np.int8); code[0::2]=(packed>>4).astype(np.int8)-8; code[1::2]=(packed&15).astype(np.int8)-8
    code=code.reshape(output_width,input_width//64,64).astype(np.float32)
    alpha=np.frombuffer(weights[wlen:],dtype="<f2").reshape(output_width,input_width//64,2).astype(np.float32)
    deq=code*alpha[:,:,1,None]+alpha[:,:,0,None]
    return (deq.reshape(output_width,input_width)@x).astype("<f4")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","image","prompt","graph","weights","mnn_site","output"):p.add_argument(k,type=Path)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    assert sha(a.weights)==BASE_WEIGHT_SHA
    print("Capture real Decode inputs",flush=True)
    rows,shapes,token_ids=capture(a)
    print("Captured",shapes,"generated IDs",token_ids,flush=True)
    full=json.loads(a.graph.read_text())
    site.addsitedir(str(a.mnn_site));from MNN.tools import mnnconvert
    metadata={"source":"BF16 checkpoint, second generation forward after first greedy token; one-row inputs; Q4 packed model weights exact", "source_image_sha256":sha(a.image),"model_weight_sha256":BASE_WEIGHT_SHA,"hf_generated_token_ids":token_ids,"activation_shapes":shapes,"layers":{}}
    for key,(name,inc,outc) in LAYERS.items():
        x=rows[key];assert x.shape==(inc,) and np.isfinite(x).all()
        op,=(copy.deepcopy(o) for o in full["oplists"] if o["name"]==name)
        common=op["main"]["common"];q=op["main"]["quanParameter"]
        assert op["type"]=="Convolution" and (common["inputCount"],common["outputCount"],common["kernelX"],common["kernelY"])==(inc,outc,1,1)
        assert q["aMaxOrBits"]==4 and q["scaleStorage"]=="FP16" and q["readType"]==outc*(inc//64)
        offset,*sizes=op["main"]["external"]
        with a.weights.open("rb") as f:f.seek(offset);weight=f.read(sum(sizes))
        assert len(weight)==sum(sizes)
        folder=a.output/key;folder.mkdir();(folder/"projection.mnn.weight").write_bytes(weight)
        x.astype("<f4").tofile(folder/"input.f32");q4_ref(weight,sizes,inc,outc,x).tofile(folder/"reference-q4.f32")
        op["main"]["external"][0]=0;op["inputIndexes"]=[0];op["outputIndexes"]=[1]
        graph={"bizCode":full["bizCode"],"sourceType":full["sourceType"],"usage":full["usage"],"tensorNumber":2,"tensorName":["input","output"],"outputName":["output"],"oplists":[{"type":"Input","main_type":"Input","name":"input","outputIndexes":[0],"main":{"dims":[1,inc,1,1],"dtype":"DT_FLOAT","dformat":"NC4HW4"}},op]}
        (folder/"projection.json").write_text(json.dumps(graph,indent=2)+"\n")
        sys.argv=["mnnconvert","-f","JSON","--modelFile",str(folder/"projection.json"),"--MNNModel",str(folder/"projection.mnn")];mnnconvert.main()
        assert (folder/"projection.mnn").stat().st_size>0
        metadata["layers"][key]={"op":name,"input":inc,"output":outc,"group":64,"external_offset":offset,"external_sizes":sizes,"files":{f.name:sha(f) for f in folder.iterdir() if f.is_file()}}
        print(key,inc,outc,flush=True)
    (a.output/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":main()
