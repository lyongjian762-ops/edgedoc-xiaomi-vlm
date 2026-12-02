"""Warm real lm_head Event sweep, then choose head / shape policies conservatively."""
import argparse
import json
from pathlib import Path
from statistics import median
from summarize_probe import MODES, event_times, load_f32, norm_error

WORKGROUPS=(8,16,32,64,128,256)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);a=p.parse_args();root=a.root
    probe=json.loads((root/"probe-summary.json").read_text())
    ref=load_f32(root/"head/reference-q4.f32")
    argmax=max(range(len(ref)),key=ref.__getitem__)
    group=load_f32(root/"runs/head-a-group/output.f32")
    results={}
    for mode in MODES:
        results[mode]={}
        for wgs in WORKGROUPS:
            rows=[]
            for letter in "ab":
                d=root/"runs"/f"wgs-{letter}-{mode}-{wgs}"
                times=event_times(d,expected=10)
                out=load_f32(d/"output.f32")
                rows.append({"run":d.name,"event_ms":times,"median_ms":median(times),
                    "relative_l2_vs_q4":norm_error(out,ref),"relative_l2_vs_group":norm_error(out,group),
                    "argmax":max(range(len(out)),key=out.__getitem__)})
            results[mode][str(wgs)]={"runs":rows,"median_ms":median([t for r in rows for t in r["event_ms"]]),
                "numeric_pass":all(r["relative_l2_vs_q4"]<0.01 and r["relative_l2_vs_group"]<0.01 and r["argmax"]==argmax for r in rows)}
        print(mode,{w:round(v["median_ms"],3) for w,v in results[mode].items()})
    group_auto=json.loads((root/"wgs-cache/group/manifest.json").read_text())["original_min_cost_wgs"]
    base=results["group"][str(group_auto)]
    eligible=[("group",group_auto)]
    for mode in MODES:
        for wgs in WORKGROUPS:
            candidate=results[mode][str(wgs)]
            if candidate["numeric_pass"] and candidate["median_ms"]<0.97*base["median_ms"] and all(
                    x["median_ms"]<y["median_ms"] for x,y in zip(candidate["runs"],base["runs"])):
                eligible.append((mode,wgs))
    mode,wgs=min(eligible,key=lambda pair:results[pair[0]][str(pair[1])]["median_ms"])
    selection=[[shape,mode if shape==[1024,248320] else choice] for shape,choice in probe["selection"]]
    report={"wgs_sweep":results,"group_cold_autotuned_wgs":group_auto,
            "group_auto_measured_ms":base["median_ms"],"chosen_head_mode":mode,
            "chosen_head_wgs":wgs,"chosen_head_measured_ms":results[mode][str(wgs)]["median_ms"],"selection":selection,
            "criteria":"numeric validation, faster in both rounds and at least 3% lower median than Group auto WGS; otherwise Group auto"}
    (root/"selection.json").write_text(json.dumps(report,indent=2)+"\n")
    print("HEAD",mode,wgs,"group auto",group_auto,"SELECTION",selection,flush=True)


if __name__=="__main__":main()
