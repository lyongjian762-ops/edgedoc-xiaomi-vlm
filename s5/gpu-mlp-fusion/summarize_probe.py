"""Measure actual MLP commands, output error and wall time, not only GEMV."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
from statistics import median
import struct


def floats(path):
    v=path.read_bytes();return struct.unpack(f"<{len(v)//4}f",v)


def error(a,b):
    assert len(a)==len(b) and all(math.isfinite(x) for x in a+b)
    return math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/math.fsum(y*y for y in b))


def profile(d):
    with (d/"gpu-host.tsv").open() as f:host={int(x["command_id"]):x for x in csv.DictReader(f,delimiter="\t")}
    steps=collections.defaultdict(float);count=collections.Counter();labels=collections.Counter()
    by_step=collections.defaultdict(lambda:collections.defaultdict(float))
    with (d/"gpu-events.tsv").open() as f:
        for e in csv.DictReader(f,delimiter="\t"):
            step=int(e["step"]);h=host[int(e["command_id"])]
            q,s,b,end=map(int,(e["queued_ns"],e["submit_ns"],e["start_ns"],e["end_ns"]))
            assert int(e["status"])==0 and 0<q<=s<=b<=end and int(h["step"])==step
            t=(end-b)/1e6;steps[step]+=t;count[step]+=1
            cat=e["label"].split(":")[0];labels[cat]+=1;by_step[cat][step]+=t
    assert set(steps)==set(range(1,11)),(d,steps)
    return {"ms_by_step":list(steps.values()),"event_count_by_step":dict(count),"labels":dict(labels),
            "label_median_ms":{k:median(v.values()) for k,v in by_step.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("prior_fixtures",type=Path);a=p.parse_args()
    ref_gate=floats(a.prior_fixtures/"gate/reference-q4.f32");ref_up=floats(a.prior_fixtures/"up/reference-q4.f32")
    ref=tuple(u*g/(1+math.exp(-g)) for u,g in zip(ref_up,ref_gate))
    result={}
    for rows in (1,8):
        base=floats(a.root/"runs"/f"probe-{rows}-a-base"/"output.f32")
        report={}
        for mode in ("base","split","extra"):
            runs=[]
            for r in "ab":
                d=a.root/"runs"/f"probe-{rows}-{r}-{mode}"
                status=json.loads((d/"process.json").read_text())
                if status["returncode"]!=0 or status["timed_out"]:
                    runs.append({"run":d.name,"success":False,"process":status});continue
                out=floats(d/"output.f32");assert len(out)==rows*3584
                pr=profile(d)
                with (d/"timing.csv").open() as f:wall=[float(x["wall_ms"]) for x in csv.DictReader(f)]
                assert len(wall)==10
                runs.append({"run":d.name,"success":True,"relative_l2_vs_base":error(out,base),
                    "relative_l2_vs_q4_reference":error(out,ref) if rows==1 else None,
                    "max_abs_vs_base":max(abs(x-y) for x,y in zip(out,base)),
                    "byte_identical_to_base":out==base,"profile":pr,"wall_ms":wall})
            good=[r for r in runs if r["success"]]
            report[mode]={"runs":runs,"numeric_pass":len(good)==2 and all(r["relative_l2_vs_base"]<0.01 and
                    (rows!=1 or r["relative_l2_vs_q4_reference"]<0.01) for r in good)}
            if good:
                report[mode].update({"median_event_ms":median([x for r in good for x in r["profile"]["ms_by_step"]]),
                    "median_wall_ms":median([x for r in good for x in r["wall_ms"]]),
                    "event_labels":good[0]["profile"]["labels"]})
        result[str(rows)]=report
        print(rows,{k:(v.get("median_event_ms"),v.get("median_wall_ms"),v["numeric_pass"],v.get("event_labels")) for k,v in report.items()})
    (a.root/"probe-summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
