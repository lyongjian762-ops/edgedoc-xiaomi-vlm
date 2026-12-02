"""Audit full OCR timing, exact tokens and MLP GPU command counts."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gpu-decode-kernels"))
import summarize as previous


def profile(d):
    previous.proc(d)
    with (d/"gpu-host.tsv").open() as f: host={int(x["command_id"]):x for x in csv.DictReader(f,delimiter="\t")}
    all_steps=collections.defaultdict(lambda:collections.defaultdict(float))
    counts=collections.defaultdict(collections.Counter)
    with (d/"gpu-events.tsv").open() as f:
        for e in csv.DictReader(f,delimiter="\t"):
            h=host[int(e["command_id"])];step=int(e["step"])
            q,s,b,end=map(int,(e["queued_ns"],e["submit_ns"],e["start_ns"],e["end_ns"]))
            assert int(e["status"])==0 and 0<q<=s<=b<=end and int(h["step"])==step
            name=h["name"];category="other"
            if re.fullmatch(r"/layers\.\d+/mlp/gate_proj/Linear",name):category="gate"
            elif re.fullmatch(r"/layers\.\d+/mlp/up_proj/Linear",name):category="up"
            elif re.fullmatch(r"/layers\.\d+/mlp/gate_up_proj/Linear",name):category="merged_projection"
            elif re.fullmatch(r"/blocks\.\d+/mlp/Mul_output_0(?:/EdgedocGateUpSilu)?",name):category="activation"
            elif re.fullmatch(r"/layers\.\d+/mlp/down_proj/Linear",name):category="down"
            elif "/lm_head/Linear" in name:category="head"
            t=(end-b)/1e6
            all_steps[step]["total"]+=t;all_steps[step][category]+=t
            counts[step]["total"]+=1;counts[step][category]+=1
            if category in ("gate","up","merged_projection","activation"):
                all_steps[step]["mlp_gateup_activation"]+=t;counts[step]["mlp_gateup_activation"]+=1
    assert all_steps and min(all_steps)==1
    keys=set().union(*(x.keys() for x in all_steps.values()))
    result={"steps":len(all_steps),"event_count":sum(x["total"] for x in counts.values()),
            "median_event_ms_per_step":{k:median(x[k] for x in all_steps.values()) for k in sorted(keys)},
            "median_event_count_per_step":{k:median(x[k] for x in counts.values()) for k in sorted(keys)},
            "ocr":previous.ocr(d.parent.parent,d.name)}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("root",type=Path);a=parser.parse_args();root=a.root
    result={"probe":json.loads((root/"probe-summary.json").read_text()),
            "screen":{m:previous.ocr(root,f"screen-{m}") for m in ("base","extra")},"live":{}}
    fields=("process_wall_ms","request_ms","prefill_ms","decode_ms","decode_ms_per_token","peak_rss_kib","sample_ms")
    for page in ("notice","mixed"):
        runs={m:[previous.ocr(root,f"live-{page}-{r}-{m}") for r in "ab"] for m in ("base","extra")}
        exact=all(previous.same(x,runs["base"][0]) for rows in runs.values() for x in rows)
        med={m:{k:median(x[k] for x in rows) for k in fields} for m,rows in runs.items()}
        changes={k:100*(med["extra"][k]/med["base"][k]-1) for k in fields if med["base"][k]}
        result["live"][page]={"runs":runs,"median":med,"change_percent":changes,"all_tokens_text_features_equal":exact}
        print(page,"exact",exact,"medians",med,"change",changes)
    prof={m:profile(root/"runs"/f"full-profile-{m}") for m in ("base","extra")}
    result["full_model_device_diagnostic"]=prof
    for mode,p in prof.items():print(mode,"events",p["event_count"],"event medians",p["median_event_ms_per_step"],"count",p["median_event_count_per_step"])
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
