"""Select shape-specific native GEMV policy from two rounds of device Events."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import struct

SHAPES = {"head": (1024,248320), "qkv": (1024,6144), "gate": (1024,3584),
          "up": (1024,3584), "down": (3584,1024)}
MODES = ("group","stripe16","stripe8")


def load_f32(path):
    data=path.read_bytes()
    return struct.unpack(f"<{len(data)//4}f",data)


def norm_error(a,b):
    assert len(a)==len(b) and all(math.isfinite(x) for x in a+b)
    return math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/math.fsum(y*y for y in b))


def event_times(run, expected=5):
    p=json.loads((run/"process.json").read_text())
    assert not p["timed_out"] and p["returncode"]==0, run
    with (run/"gpu-host.tsv").open() as f:
        host={int(x["command_id"]):int(x["step"]) for x in csv.DictReader(f,delimiter="\t")}
    steps={}
    with (run/"gpu-events.tsv").open() as f:
        for e in csv.DictReader(f,delimiter="\t"):
            step=int(e["step"])
            q,s,b,end=map(int,(e["queued_ns"],e["submit_ns"],e["start_ns"],e["end_ns"]))
            assert int(e["status"])==0 and 0<q<=s<=b<=end and host[int(e["command_id"])]==step
            if "gemv_conv_c8_buf" in e["label"]:steps[step]=steps.get(step,0)+(end-b)/1e6
    assert set(steps)==set(range(1,expected+1)),(run,steps)
    return list(steps.values())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path);ap.add_argument("previous_fixtures",type=Path)
    a=ap.parse_args();root=a.root
    result={}
    for layer,shape in SHAPES.items():
        ref=load_f32((root/"head" if layer=="head" else a.previous_fixtures/layer)/"reference-q4.f32")
        base=load_f32(root/"runs"/f"{layer}-a-group"/"output.f32")
        reference_max=max(range(len(ref)),key=ref.__getitem__)
        data={}
        for mode in MODES:
            rows=[]
            for letter in "ab":
                run=root/"runs"/f"{layer}-{letter}-{mode}"
                events=event_times(run)
                out=load_f32(run/"output.f32")
                assert len(out)==shape[1]
                rows.append({"run":run.name,"event_ms":events,"median_ms":median(events),
                    "relative_l2_vs_group":norm_error(out,base),"relative_l2_vs_q4":norm_error(out,ref),
                    "argmax":max(range(len(out)),key=out.__getitem__)})
            data[mode]={"runs":rows,"median_event_ms":median([t for r in rows for t in r["event_ms"]]),
                "numeric_pass":all(r["relative_l2_vs_group"]<0.01 and r["relative_l2_vs_q4"]<0.01 and
                                   (layer!="head" or r["argmax"]==reference_max) for r in rows)}
        result[layer]={"shape":shape,"reference_argmax":reference_max,"modes":data}
        print(layer,{k:(round(v["median_event_ms"],4),v["numeric_pass"]) for k,v in data.items()},flush=True)
    # Require the candidate to beat Group in each matched round for all layers
    # with the same geometry; at least 3% aggregate gain. Same-shape gate/up
    # must use the same policy. Otherwise leave the validated Group unchanged.
    selection=[]
    for shape in dict.fromkeys(SHAPES.values()):
        layers=[l for l,s in SHAPES.items() if s==shape]
        cost=lambda mode:sum(result[l]["modes"][mode]["median_event_ms"] for l in layers)
        base=cost("group")
        eligible=["group"]
        for mode in MODES[1:]:
            if all(result[l]["modes"][mode]["numeric_pass"] and
                   all(x["median_ms"]<y["median_ms"] for x,y in zip(result[l]["modes"][mode]["runs"],result[l]["modes"]["group"]["runs"])) for l in layers) and cost(mode)<0.97*base:
                eligible.append(mode)
        best=min(eligible,key=cost)
        selection.append([list(shape),best])
    report={"layers":result,"selection":selection,
            "criteria":"two matched rounds faster on all tested layers of identical shape, combined median event time >3% lower, L2 <1% vs group and Q4 reference, head argmax unchanged"}
    (root/"probe-summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("SELECTION",selection)


if __name__=="__main__":main()
