"""Controlled original-model OCR: 448 stretch vs higher aspect-preserved input."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("dataset",type=Path);p.add_argument("prompt",type=Path)
    p.add_argument("output",type=Path);p.add_argument("--samples",nargs="+",required=True)
    p.add_argument("--max-tokens",type=int,default=512);p.add_argument("--high-pixels",type=int,default=1024*1024)
    p.add_argument("--threads",type=int,default=8);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(a.threads)
    print("Loading fixed original BF16",flush=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(
        a.checkpoint,local_files_only=True,dtype=torch.bfloat16,attn_implementation="eager").eval()
    processor=AutoProcessor.from_pretrained(a.checkpoint,local_files_only=True)
    prompt=a.prompt.read_text(encoding="utf8").strip()
    msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
    text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    report={"torch":torch.__version__,"device":"CPU","precision":"BF16","threads":a.threads,"max_tokens":a.max_tokens,
            "high_pixel_cap":a.high_pixels,"samples":[]}
    for sample in a.samples:
        source=a.dataset/sample/"image.jpg"
        with Image.open(source) as im:original=im.convert("RGB")
        w,h=original.size
        for mode in ("fixed448","high_aspect"):
            folder=a.output/f"{sample}-{mode}";folder.mkdir()
            if mode=="fixed448":size=(448,448)
            else:
                scale=min(1,math.sqrt(a.high_pixels/(w*h)))
                size=(max(32,math.floor(w*scale/32)*32),max(32,math.floor(h*scale/32)*32))
            image=original.resize(size,Image.Resampling.BICUBIC);image.save(folder/"input.png")
            inputs=processor(text=[text],images=[image],return_tensors="pt")
            prompt_tokens=int(inputs["input_ids"].shape[-1]);grid=inputs["image_grid_thw"].tolist()
            print("START",sample,mode,size,prompt_tokens,grid,flush=True)
            start=time.monotonic()
            with torch.inference_mode():
                ids=model.generate(**inputs,max_new_tokens=a.max_tokens,do_sample=False,use_cache=True)
            elapsed=(time.monotonic()-start)*1000
            ids=ids[0,prompt_tokens:].tolist()
            eos=model.generation_config.eos_token_id
            eogs=set(eos if isinstance(eos,list) else [eos])
            ended=bool(ids and ids[-1] in eogs)
            output=processor.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            raw=processor.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            (folder/"page.md").write_text(output,encoding="utf8")
            (folder/"raw.txt").write_text(raw,encoding="utf8")
            (folder/"token-ids.json").write_text(json.dumps(ids)+"\n")
            m={"sample":sample,"mode":mode,"source_image_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
               "image_shape":list(size),"original_shape":[w,h],"prompt_tokens":prompt_tokens,"grid_thw":grid,
               "visual_tokens":grid[0][0]*grid[0][1]*grid[0][2]//4,
               "generated_content_tokens":len(ids)-int(ended),"finish_reason":"eog" if ended else "limit",
               "generate_ms":elapsed}
            report["samples"].append(m);(folder/"metrics.json").write_text(json.dumps(m,indent=2)+"\n")
            (a.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
            print("DONE",m,flush=True)
            del inputs


if __name__=="__main__":main()
