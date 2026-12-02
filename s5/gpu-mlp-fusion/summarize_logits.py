"""Inspect the capped 12-token diagnostic, without treating its timing as OCR."""
import argparse
import json
import math
from pathlib import Path
import struct
import hashlib


def data(path):
    raw=path.read_bytes();assert len(raw)==248320*4
    a=struct.unpack("<248320f",raw);assert all(math.isfinite(x) for x in a)
    return a,hashlib.sha256(raw).hexdigest()


def compare(a,b):
    return math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/math.fsum(x*x for x in a))


def describe(a):
    top=sorted(range(len(a)),key=a.__getitem__,reverse=True)[:2]
    return {"top1_id":top[0],"top1":a[top[0]],"top2_id":top[1],"top2":a[top[1]],"margin":a[top[0]]-a[top[1]]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);a=p.parse_args()
    root=a.root/"logit-diagnostic"
    result={"scope":"12-token repeat, no performance claim","runs":{},"steps":{}}
    for name in ("a-base","a-extra","b-extra","b-base"):
        d=root/name;proc=json.loads((d/"process.json").read_text())
        assert proc["returncode"]==2 and not proc["timed_out"]
        ids=[json.loads(l) for l in (d/"token-ids.jsonl").read_text().splitlines()]
        assert len(ids)==12 and [x["step"] for x in ids]==list(range(12)),ids
        result["runs"][name]=[x["id"] for x in ids]
    for step in range(12):
        arrays={};info={}
        for name,ids in result["runs"].items():
            arr,digest=data(root/name/f"logits-step-{step}.f32");arrays[name]=arr
            info[name]={"sampled_id":ids[step],"sha256":digest,**describe(arr)}
        base=arrays["a-base"]
        result["steps"][str(step)]={"runs":info,"l2_vs_a_base":{k:compare(base,v) for k,v in arrays.items()},
            "l2_extra_repeat":compare(arrays["a-extra"],arrays["b-extra"])}
        print(step,{k:(v["sampled_id"],round(v["margin"],5)) for k,v in info.items()},
              {k:round(v,6) for k,v in result["steps"][str(step)]["l2_vs_a_base"].items()})
    (a.root/"logit-diagnostic-summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
