"""Audit native GPU GEMV correctness, device events and full OCR benchmarks."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import struct
from collections import Counter

LAYERS=("qkv","gate","up","down")
MODES=("cpu","base","vector","group")


def j(p):return json.loads(p.read_text(encoding="utf8"))
def f(p):
    raw=p.read_bytes();return struct.unpack(f"<{len(raw)//4}f",raw)
def relative(a,b):
    assert len(a)==len(b) and all(math.isfinite(x) for x in a+b)
    return math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/math.fsum(y*y for y in b))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def p95(values):
    v=sorted(values);x=0.95*(len(v)-1);i=int(x);return v[i]+(x-i)*(v[min(i+1,len(v)-1)]-v[i])
def proc(d):
    p=j(d/"process.json");assert p["returncode"]==0 and not p["timed_out"],d;return p


def environment_samples(d):
    with (d/"samples.csv").open() as f: rows=list(csv.DictReader(f))
    temps=[int(x["soc_millic"])/1000 for x in rows if x["soc_millic"]]
    freq=Counter(x["gpu_hz"] for x in rows if x["mali_fd"]=="1" and x["gpu_hz"])
    return {"observed_soc_start_c":temps[0] if temps else None,"observed_soc_max_c":max(temps) if temps else None,
            "gpu_frequency_poll_counts_with_mali_fd":dict(freq)}


def micro(root):
    result={}
    for layer in LAYERS:
        row={}; ref=f(root/"fixtures"/layer/"reference-q4.f32");base=f(root/"v2/runs"/f"{layer}-a-base"/"output.f32")
        for mode in MODES:
            runs=[];values=[]
            for letter in "ab":
                d=root/"v2/runs"/f"{layer}-{letter}-{mode}";p=proc(d);out=f(d/"output.f32")
                with (d/"timing.csv").open() as file:
                    a=[float(x["wall_ms"]) for x in csv.DictReader(file)];assert len(a)==30
                assert all(t>=0 for t in a)
                values+=a
                runs.append({"run":d.name,"median_ms":median(a),"p95_ms":p95(a),"wall_ms":a,
                             "relative_l2_vs_q4_reference":relative(out,ref),"relative_l2_vs_native_gpu":relative(out,base),
                             "max_abs_vs_native_gpu":max(abs(x-y) for x,y in zip(out,base)),"output_sha256":sha(d/"output.f32"),
                             "native_gpu_byte_identical":(d/"output.f32").read_bytes()==(root/"v2/runs"/f"{layer}-a-base"/"output.f32").read_bytes(),
                             "process_wall_ms":p["process_wall_ms"],"mali_seen_in_poll_samples":p["opened_mali_device"]})
            row[mode]={"runs":runs,"median_ms":median(values),"p95_ms":p95(values),"max_l2_ref":max(x["relative_l2_vs_q4_reference"] for x in runs),
                       "max_l2_gpu":max(x["relative_l2_vs_native_gpu"] for x in runs),"exact_native_gpu":all(x["native_gpu_byte_identical"] for x in runs)}
        for v in row.values():v["wall_change_vs_native_gpu_percent"]=(v["median_ms"]/row["base"]["median_ms"]-1)*100
        assert row["vector"]["exact_native_gpu"],layer
        assert row["group"]["max_l2_gpu"]<0.01 and row["group"]["max_l2_ref"]<0.01,layer
        print(layer,{k:round(v["median_ms"],4) for k,v in row.items()},"group vs base l2",row["group"]["max_l2_gpu"])
        result[layer]=row
    return result


def profiles(root):
    result={}
    for layer in LAYERS:
        runs={}
        for mode in MODES[1:]:
            d=root/"runs"/f"profile-{layer}-{mode}";proc(d)
            with (d/"gpu-host.tsv").open() as fi:host={int(x["command_id"]):int(x["step"]) for x in csv.DictReader(fi,delimiter="\t")}
            with (d/"gpu-events.tsv").open() as fi:rows=list(csv.DictReader(fi,delimiter="\t"))
            ticks={}; labels={};invalid=0
            for e in rows:
                step=int(e["step"]);q,s,b,end=map(int,(e["queued_ns"],e["submit_ns"],e["start_ns"],e["end_ns"]))
                assert int(e["status"])==0 and 0<q<=s<=b<=end and host[int(e["command_id"])]==step
                label=e["label"]; labels[label]=labels.get(label,0)+1
                if "gemv_conv_c8_buf" in label:ticks[step]=ticks.get(step,0)+(end-b)/1e6
            assert set(ticks)==set(range(1,6)),(d,labels)
            runs[mode]={"event_count":len(rows),"labels":labels,"gemv_event_ms_by_step":ticks,"gemv_event_median_ms":median(ticks.values()),"valid":True}
        print("device",layer,{k:round(x["gemv_event_median_ms"],4) for k,x in runs.items()})
        result[layer]=runs
    return result


def ocr(root,name):
    d=root/"runs"/name;p=proc(d);m=j(d/"metrics.json"); assert m["finish_reason"]=="eog" and m["prompt_tokens"]==268
    tokens=[json.loads(line) for line in (d/"token-ids.jsonl").read_text().splitlines()];assert len(tokens)==m["generated_tokens"]+1
    return {**m,"run":name,"process_wall_ms":p["process_wall_ms"],"peak_rss_kib":p["peak_process_rss_kib"],"text_sha256":sha(d/"page.md"),"token_sha256":sha(d/"token-ids.jsonl"),"feature_sha256":sha(d/"img_vec.bin"),"decode_ms_per_token":m["decode_ms"]/m["generated_tokens"],**environment_samples(d)}


def same(a,b):return all(a[k]==b[k] for k in ("text_sha256","token_sha256","feature_sha256"))


def full_profiles(root):
    result={}
    for mode in MODES[1:]:
        d=root/"runs"/f"full-profile-{mode}"
        if not (d/"metrics.json").exists():continue
        proc(d);m=j(d/"metrics.json")
        with (d/"gpu-host.tsv").open() as fi:host={int(x["command_id"]):x for x in csv.DictReader(fi,delimiter="\t")}
        with (d/"gpu-events.tsv").open() as fi:rows=list(csv.DictReader(fi,delimiter="\t"))
        steps={};counts={}
        for e in rows:
            step=int(e["step"]);q,s,b,end=map(int,(e["queued_ns"],e["submit_ns"],e["start_ns"],e["end_ns"]))
            assert int(e["status"])==0 and 0<q<=s<=b<=end
            h=host[int(e["command_id"])];assert int(h["step"])==step
            t=(end-b)/1e6;name=h["name"];cat="other"
            if "gemv_conv_c8_buf" in e["label"]:
                cat=next((k for needle,k in (("in_proj_qkv","qkv"),("gate_proj","gate"),("up_proj","up"),("down_proj","down"),("lm_head","lm_head")) if needle in name),"other_gemv")
            totals=steps.setdefault(step,dict.fromkeys(("total","qkv","gate","up","down","lm_head","other_gemv","other"),0.0))
            totals["total"]+=t;totals[cat]+=t;counts[cat]=counts.get(cat,0)+1
        assert steps and min(steps)>=1
        result[mode]={"metrics":m,"steps":len(steps),"event_count":len(rows),"event_counts_by_category":counts,
                      "event_ms_median_per_step":{k:median(x[k] for x in steps.values()) for k in next(iter(steps.values()))},
                      "text_sha256":sha(d/"page.md"),"token_sha256":sha(d/"token-ids.jsonl"),**environment_samples(d)}
        print("full profile",mode,result[mode]["event_ms_median_per_step"])
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("--selected",choices=("vector","group"));a=ap.parse_args();root=a.archive
    result={"microbenchmark":micro(root),"device_profile":profiles(root),"screen":{}}
    for mode in MODES[1:]:
        if (root/"runs"/f"screen-{mode}"/"metrics.json").exists():result["screen"][mode]=ocr(root,f"screen-{mode}")
    if len(result["screen"])==3:
        print("fixed screen",{k:{"tokens":v["generated_tokens"],"same_as_base":same(v,result["screen"]["base"])} for k,v in result["screen"].items()})
    if a.selected:
        sel=a.selected;result["selected"]=sel;result["live_paired"]={}
        for page in ("notice","mixed"):
            runs={m:[ocr(root,f"live-{page}-{r}-{m}") for r in "ab"] for m in ("base",sel)}
            exact=all(same(x,runs["base"][0]) for rows in runs.values() for x in rows)
            m={k:{key:median(x[key] for x in rows) for key in ("process_wall_ms","request_ms","prefill_ms","decode_ms","decode_ms_per_token","sample_ms","peak_rss_kib")} for k,rows in runs.items()}
            result["live_paired"][page]={"runs":runs,"medians":m,"all_tokens_text_features_equal":exact,"decode_change_percent":100*(m[sel]["decode_ms"]/m["base"]["decode_ms"]-1)}
            print("live",page,"exact",exact,"medians",m)
        if (root/"runs/mixed-check-group/metrics.json").exists():
            comp={m:ocr(root,f"mixed-check-{m}") for m in MODES[1:] if (root/"runs"/f"mixed-check-{m}"/"metrics.json").exists()}
            base=comp.get("base",result["live_paired"]["mixed"]["runs"]["base"][0])
            result["mixed_diagnostic"]={"runs":comp,"all_match_baseline":all(same(v,base) for v in comp.values())}
            print("mixed diagnostic",{k:same(v,base) for k,v in comp.items()})
    if (root/"runs/live-group-mixed-b-base/metrics.json").exists():
        result["live_group_paired"]={}
        for page in ("notice","mixed"):
            runs={m:[ocr(root,f"live-group-{page}-{r}-{m}") for r in "ab"] for m in ("base","group")}
            exact=all(same(x,runs["base"][0]) for rows in runs.values() for x in rows)
            med={k:{key:median(x[key] for x in rows) for key in ("process_wall_ms","request_ms","prefill_ms","decode_ms","decode_ms_per_token","sample_ms","peak_rss_kib")} for k,rows in runs.items()}
            result["live_group_paired"][page]={"runs":runs,"medians":med,"all_tokens_text_features_equal":exact,"decode_change_percent":100*(med["group"]["decode_ms"]/med["base"]["decode_ms"]-1)}
            print("live group",page,"exact",exact,"medians",med)
    result["full_model_device_diagnostic"]=full_profiles(root)
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
