"""Verify bit-exact CPU Q4 kernel/sampler changes and summarize paired measurements."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def p95(values):
    values = sorted(values); i = (len(values)-1)*0.95; j = int(i)
    return values[j] + (values[min(j+1, len(values)-1)]-values[j])*(i-j)


def case(root, name):
    path = root / "runs" / name
    p = load(path / "process.json")
    assert p["returncode"] == 0 and not p["timed_out"], name
    return path, p


def bench(root, prefix, kind, variants):
    cases = {}
    fingerprints = set()
    for variant in variants:
        rounds = []
        for r in "abc":
            path, proc = case(root, f"{prefix}{kind}-{r}-{variant}")
            with (path / "timing.csv").open() as file:
                rows = list(csv.DictReader(file))
            assert len(rows) == 30 and all(x["rows"] == "1" for x in rows)
            values = [float(x["wall_us"])/1000 for x in rows]
            assert all(v>=0 for v in values)
            h = sha(path / "rows-1.f32"); fingerprints.add(h)
            rounds.append({"run": path.name, "median_ms": median(values), "p95_ms": p95(values), "samples_ms": values,
                           "output_sha256": h, "process_wall_ms": proc["process_wall_ms"]})
        allv = [x for r in rounds for x in r["samples_ms"]]
        cases[variant] = {"rounds": rounds, "pooled_median_ms": median(allv), "pooled_p95_ms": p95(allv),
                          "median_of_round_medians_ms": median(r["median_ms"] for r in rounds)}
    assert len(fingerprints)==1, (prefix,kind)
    for variant,v in cases.items():
        v["pooled_change_percent"]=(v["pooled_median_ms"]/cases["base"]["pooled_median_ms"]-1)*100
        v["round_changes_percent"]=[(a["median_ms"]/b["median_ms"]-1)*100 for a,b in zip(v["rounds"],cases["base"]["rounds"])]
    return cases


def pipeline(root, prefix, variant, reference):
    result = {}
    for mode in ("base",variant):
        rounds = []
        for letter in "ab":
            path, proc = case(root,f"{prefix}-{letter}-{mode}")
            assert proc["opened_mali_device"]  # same GPU preprocessor, language CPU
            pages = []
            for i in (1,2,3):
                target = path / "result" / f"page-{i}"
                row = load(target.with_suffix(".json"))
                assert row["status"]=="ok" and row["prompt_tokens"]==268
                old = reference / f"page-{i}"
                prev = load(old.with_suffix(".json"))
                assert all(row[k]==prev[k] for k in ("rgb_fingerprint","visual_fingerprint","generated_tokens"))
                assert target.with_suffix(".md").read_bytes()==old.with_suffix(".md").read_bytes()
                assert Path(str(target)+".tokens.json").read_bytes()==Path(str(old)+".tokens.json").read_bytes()
                row["text_sha256"]=sha(target.with_suffix(".md")); row["token_sha256"]=sha(Path(str(target)+".tokens.json"))
                row["decode_ms_per_token"]=row["decode_ms"]/row["generated_tokens"]
                row["sampling_ms_per_call"]=row["sample_ms"]/(row["generated_tokens"]+1)
                pages.append(row)
            n = sum(x["generated_tokens"] for x in pages)
            with (path / "samples.csv").open() as file:
                temperatures = [int(x["soc_millic"])/1000 for x in csv.DictReader(file) if x["soc_millic"].isdigit()]
            rounds.append({"run": path.name, "pages": pages, "content_tokens": n, "sample_calls_including_eog": n+len(pages),
                           "decode_ms": sum(x["decode_ms"] for x in pages), "sample_ms": sum(x["sample_ms"] for x in pages),
                           "decode_ms_per_token": sum(x["decode_ms"] for x in pages)/n,
                           "sampling_ms_per_call": sum(x["sample_ms"] for x in pages)/(n+len(pages)),
                           "language_ms": sum(x["language_ms"] for x in pages), "process_wall_ms": proc["process_wall_ms"],
                           "peak_rss_kib": proc["peak_process_rss_kib"], "max_sampled_soc_c": max(temperatures,default=None),
                           "active_span_ms": pages[-1]["finish_ms"]-pages[0]["prepare_start_ms"]})
        keys=("decode_ms","sample_ms","decode_ms_per_token","sampling_ms_per_call","language_ms","process_wall_ms","active_span_ms","peak_rss_kib")
        result[mode]={"rounds":rounds,"medians":{k:median(r[k] for r in rounds) for k in keys}}
    result["change_percent"]={k:(result[variant]["medians"][k]/v-1)*100 for k,v in result["base"]["medians"].items()}
    result["same_rgb_visual_tokens_and_text_as_previous_validated_pipeline"]=True
    return result


def sampler_bench(root):
    rows = {k:[] for k in ("copy","direct","neon")}; selected=set()
    for r in "abc":
        with (root/f"greedy-{r}.csv").open() as file:
            data=list(csv.DictReader(file)); assert len(data)==300
        assert "PASS edge cases" in (root/f"greedy-{r}.log").read_text()
        for key in rows:
            entries=[x for x in data if x["variant"]==key]; assert len(entries)==100
            vals=[float(x["wall_us"]) for x in entries]; selected.update(int(x["token_id"]) for x in entries)
            rows[key].append({"round":r,"median_us":median(vals),"p95_us":p95(vals),"samples_us":vals})
    assert selected=={550},selected
    result={k:{"rounds":v,"median_us":median(x for row in v for x in row["samples_us"]),"p95_us":p95([x for row in v for x in row["samples_us"]])} for k,v in rows.items()}
    result["selected_token"]=550
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("archive",type=Path); ap.add_argument("project",type=Path); a=ap.parse_args()
    root=a.archive
    prior=a.project/"s5/results/board-resample-quality-2026-11-30-9XVNP3w6/runs/pipeline-a/result"
    trace={}
    for name in ("trace-head","trace-live"):
        path,_=case(root,name)
        m=re.search(r"EDGEDOC_Q4_TRACE fp32_single=(\d+) fp32_many=(\d+) fp16_single=(\d+) fp16_many=(\d+)",(path/"stderr.log").read_text(errors="replace")); assert m
        trace[name]=dict(zip(("fp32_single","fp32_many","fp16_single","fp16_many"),map(int,m.groups())))
    assert trace["trace-head"]["fp16_single"]>0 and trace["trace-live"]["fp16_single"]>0
    report={"trace_only_not_timed":trace,
            "prefetch_bench":{k:bench(root,"",k,("base","near","far")) for k in ("head","up")},
            "register_bench":{k:bench(root,"reg-",k,("base","register")) for k in ("head","up")},
            "register_pipeline":pipeline(root,"pipe","register",prior),
            "sampler_bench":sampler_bench(root),
            "sampler_pipeline":pipeline(root,"sample","sampler",prior),
            "memory_estimates_not_hardware_counters":{"head_removed_scratch_access_bytes_per_forward":(248320//8)*(16-1)*2*32,
                                                      "up_proj_removed_scratch_access_bytes_per_forward":(3584//8)*(16-1)*2*32,
                                                      "greedy_removed_copy_bytes_per_sample":248320*4,
                                                      "greedy_removed_copy_read_plus_write_bytes_per_sample":2*248320*4}}
    (root/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    for kind in ("prefetch_bench","register_bench"):
        print(kind,{k:{v:round(x["pooled_median_ms"],5) for v,x in vals.items()} for k,vals in report[kind].items()})
    print("sampler benchmark",{k:round(v["median_us"],3) for k,v in report["sampler_bench"].items() if isinstance(v,dict)})
    for kind in ("register_pipeline","sampler_pipeline"):
        print(kind,{k:v["medians"] for k,v in report[kind].items() if isinstance(v,dict) and "medians" in v}); print("change %",report[kind]["change_percent"])
    print("All OCR and token IDs match the preceding validated pipeline exactly.")


if __name__=="__main__":main()
