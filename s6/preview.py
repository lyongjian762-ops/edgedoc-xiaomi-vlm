"""Overlay automatically selected regions on original pages for inspection."""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path);p.add_argument("project",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    samples=json.loads(a.manifest.read_text())["samples"]
    out=Image.new("RGB",(1000,530*((len(samples)+2)//3)),"#f2f2f2");d=ImageDraw.Draw(out)
    colors=("red","#1774bf","#1d9c44","#a400bb","#f08200","#008080")
    for i,p in enumerate(samples):
        src=a.project/"s0/samples/zh-notice.png" if p["id"]=="notice" else a.project/"data/ocr-eval-mini/holdout"/p["id"].removesuffix("-holdout")/"image.jpg"
        with Image.open(src) as image:im=image.convert("RGB")
        scale=min(296/im.width,475/im.height)
        im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
        x=(i%3)*333+18;y=(i//3)*530+38;out.paste(im,(x,y))
        d.text((i%3*333+8,i//3*530+8),p["id"],fill="black")
        for k,t in enumerate(p["tiles"]):
            xx,yy,w,h=t["original_rect_xywh"];r=(x+xx*scale,y+yy*scale,x+(xx+w)*scale,y+(yy+h)*scale)
            c=colors[k%len(colors)];d.rectangle(r,outline=c,width=2)
            d.text((r[0]+3,r[1]+3),str(k+1),fill=c,stroke_width=1,stroke_fill="white")
    out.save(a.output)


if __name__=="__main__":main()
