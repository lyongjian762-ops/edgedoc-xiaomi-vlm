"""Same-region high/detail vs simulated whole-page 448 sampling diagnostic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from PIL import Image


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    root=a.project/"data/ocr-eval-mini/holdout";out=a.output
    samples=[]
    # Select fixed annotated regions before seeing diagnostic results. This is
    # oracle cropping for error attribution, not a production layout detector.
    for name,source,anno,width in (("math","omni-zh-single",2,6),("paragraph","omni-zh-double",6,None)):
        path=root/source;g=json.loads((path/"annotation.json").read_text())
        r=next(x for x in g["layout_dets"] if x["anno_id"]==anno)
        if width:
            spans=r["line_with_spans"][:width]
            x=[z for t in spans for z in t["poly"][::2]];y=[z for t in spans for z in t["poly"][1::2]]
            ref="".join(t.get("text",t.get("latex","")) for t in spans)
            box=(math.floor(min(x))-2,math.floor(min(y))-4,math.ceil(max(x)),math.ceil(max(y))+4)
        else:
            x=r["poly"][::2];y=r["poly"][1::2];ref=r["text"]
            box=(math.floor(min(x))-3,math.floor(min(y))-3,math.ceil(max(x))+3,math.ceil(max(y))+3)
        with Image.open(path/"image.jpg") as src:
            im=src.convert("RGB")
            crop=im.crop(box)
            ow,oh=im.size;cw,ch=crop.size
            low=(max(1,round(cw*448/ow)),max(1,round(ch*448/oh)))
            degraded=crop.resize(low,Image.Resampling.BICUBIC).resize(crop.size,Image.Resampling.BICUBIC)
            side=max(cw,ch)+20
            for detail,image in (("low",degraded),("high",crop)):
                canvas=Image.new("RGB",(side,side),"white")
                canvas.paste(image,((side-cw)//2,(side-ch)//2))
                dest=out/f"{name}-{detail}.png";canvas.save(dest)
                samples.append({"id":f"{name}-{detail}","file":dest.name,"sha256":sha(dest),
                    "source":source,"annotation_id":anno,"source_sha256":sha(path/"image.jpg"),
                    "crop_box":box,"original_image_shape":[ow,oh],"crop_shape":[cw,ch],
                    "simulated_whole_page_crop_shape":low,"canvas_shape":[side,side],
                    "reference":ref,"detail":detail})
    # Matched regions, low then high; same canvas geometry downstream.
    (out/"manifest.json").write_text(json.dumps({"method":"oracle crop; bicubic downsample/upsample low detail; same square canvas and same board preprocessing",
        "samples":samples},ensure_ascii=False,indent=2)+"\n")
    print([(x["id"],x["crop_shape"],x["simulated_whole_page_crop_shape"]) for x in samples],flush=True)


if __name__=="__main__":main()
