"""Same-run CPU/GPU holdout quality, per-page timing and resident throughput."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median


def load(p):return json.loads(p.read_text(encoding="utf8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))


def flatten_fields(x,prefix=""):
    if isinstance(x,dict):
        for k,v in x.items():yield from flatten_fields(v,prefix+"."+k if prefix else k)
    elif isinstance(x,list):
        for i,v in enumerate(x):yield from flatten_fields(v,prefix+f"[{i}]")
    elif isinstance(x,str):
        yield prefix,x


def read_case(root,label,backend,samples,quality,schedule):
    d=root/"runs"/label;process=load(d/"process.json");out=d/"result";init=load(out/"init.json");run=load(out/"run.json")
    assert process["returncode"] in (0,2) and not process["timed_out"]
    assert run["completed"]==len(samples) and run["invalid"]==0
    assert init["language_backend"]==("cpu" if backend=="cpu" else "opencl")
    assert init["producer_cores"]==[0,1,2,3] and init["consumer_cores"]==[4,5,6,7]
    assert run["mode"]==schedule and init["preprocess"]=="gpu-aa-cubic" and run["slot_peak"]<=(2 if schedule=="pipeline" else 1)
    rows=[]
    for i,s in enumerate(samples,1):
        f=out/f"page-{i}";m=load(f.with_suffix(".json"));tokens=load(out/f"page-{i}.tokens.json")
        text=f.with_suffix(".md").read_text(encoding="utf8")
        assert Path(m["path"]).name==Path(s["test_image"]).name
        assert m["prompt_tokens"]==268 and m["logical_length_after_reset"]==0 and m["status"] in ("ok","limit")
        assert len(tokens)==m["generated_tokens"]+(m["status"]=="ok") and m["generated_tokens"]>0
        assert m["prepare_start_ms"]<=m["vision_start_ms"]<=m["vision_end_ms"]<=m["ready_ms"]<=m["language_start_ms"]<=m["language_end_ms"]<=m["finish_ms"]
        if m["status"]=="limit":assert m["generated_tokens"]==512
        for k in ("image_decode_ms","preprocess_ms","vision_ms","prefill_ms","decode_ms","sample_ms","language_ms","page_latency_ms"):
            assert m[k]>=0
        ref=root/s["reference_folder"]
        row={**m,"sample_id":s["id"],"dataset":s["dataset"],"correctness_scope":s["metric_scope"],
             "text_sha256":sha(f.with_suffix(".md")),"token_sha256":sha(out/f"page-{i}.tokens.json"),
             "first_tokens":tokens[:8], "decode_ms_per_token":m["decode_ms"]/m["generated_tokens"],
             "decode_tps":1000*m["generated_tokens"]/m["decode_ms"]}
        if s["dataset"]=="OmniDocBench":
            row["quality"]=quality.cer(text,(ref/"reference.txt").read_text(encoding="utf8"))
        else:
            fields=dict(flatten_fields(load(ref/"key-fields.json")))
            row["quality"]={"annotated_fields":fields,"value_presence":quality.receipt_fields(text,fields)}
        rows.append(row)
    with (d/"samples.csv").open() as f:sensor=list(csv.DictReader(f))
    temp=[int(x["soc_millic"])/1000 for x in sensor if x["soc_millic"]]
    freq={}
    for r in sensor:
        if r["gpu_hz"]:freq[r["gpu_hz"]]=freq.get(r["gpu_hz"],0)+1
    metrics={k:sum(r[k] for r in rows) for k in ("generated_tokens","decode_ms","sample_ms","prefill_ms","language_ms","preprocess_ms","vision_ms","image_decode_ms")}
    metrics.update(process_wall_ms=process["process_wall_ms"],app_wall_ms=run["app_wall_ms"],
        active_span_ms=rows[-1]["finish_ms"]-rows[0]["prepare_start_ms"],
        decode_tps=1000*metrics["generated_tokens"]/metrics["decode_ms"],
        decode_ms_per_token=metrics["decode_ms"]/metrics["generated_tokens"],
        load_ms=init["language_load_ms"],peak_rss_kib=process["peak_process_rss_kib"],
        min_available_kib=process["minimum_board_mem_available_kib"],
        temperature_max_c=max(temp,default=None),temperature_start_c=temp[0] if temp else None,
        pages_per_min=len(rows)*60000/process["process_wall_ms"],
        limited_pages=[r["sample_id"] for r in rows if r["status"]=="limit"])
    doc=[r["quality"] for r in rows if r["dataset"]=="OmniDocBench"]
    fields=[v for r in rows if r["dataset"]!="OmniDocBench" for v in r["quality"]["value_presence"].values()]
    metrics.update(doc_approx_cer=sum(r["edits"] for r in doc)/sum(r["reference_chars"] for r in doc),
                   doc_edits=sum(r["edits"] for r in doc),doc_reference_chars=sum(r["reference_chars"] for r in doc),
                   receipt_field_hits=sum(fields),receipt_field_count=len(fields))
    metrics["vision_overlap_ms"]=sum(overlap(a["language_start_ms"],a["language_end_ms"],b["vision_start_ms"],b["vision_end_ms"]) for a,b in zip(rows,rows[1:]))
    return {"run":label,"backend":backend,"schedule":schedule,"init":init,"metrics":metrics,"frequency_samples":freq,"pages":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("project",type=Path);a=p.parse_args()
    spec=importlib.util.spec_from_file_location("quality",a.project/"s5/quantization/summarize.py")
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    samples=load(a.root/"manifest.json")["samples"]
    assert len(samples)==5
    for s in samples:
        assert sha(a.root/s["test_image"])==s["test_image_sha256"]==s["sha256"]
    cases={m:[read_case(a.root,f"pipeline-{letter}-{m}",m,samples,q,"pipeline") for letter in "ab"] for m in ("cpu","gpu")}
    stats={m:{k:median(r["metrics"][k] for r in rs) for k in ("process_wall_ms","app_wall_ms","active_span_ms",
                       "generated_tokens","decode_ms","decode_ms_per_token","decode_tps","prefill_ms","sample_ms","language_ms",
                       "load_ms","peak_rss_kib","temperature_max_c","pages_per_min","vision_overlap_ms","doc_approx_cer",
                       "receipt_field_hits")} for m,rs in cases.items()}
    page=[]
    for i,s in enumerate(samples):
        rows={m:[r["pages"][i] for r in rs] for m,rs in cases.items()}
        all_rows=[x for rs in rows.values() for x in rs]
        same_pixels=len({x["rgb_fingerprint"] for x in all_rows})==1
        same_features=len({x["visual_fingerprint"] for x in all_rows})==1
        summary={}
        for m,rs in rows.items():
            quality=[x["quality"] for x in rs]
            summary[m]={"generated_tokens":[x["generated_tokens"] for x in rs],
                "statuses":[x["status"] for x in rs],"repeat_text_exact":len({x["text_sha256"] for x in rs})==1,
                "repeat_token_exact":len({x["token_sha256"] for x in rs})==1,"quality":quality,
                **{k:median(x[k] for x in rs) for k in ("decode_tps","decode_ms_per_token","decode_ms","prefill_ms","language_ms","page_latency_ms","sample_ms")}}
        page.append({"sample_id":s["id"],"dataset":s["dataset"],"same_resized_rgb":same_pixels,"same_visual_embedding":same_features,
                     "both_backends_all_text_exact":len({x["text_sha256"] for x in all_rows})==1,
                     "both_backends_all_tokens_exact":len({x["token_sha256"] for x in all_rows})==1,
                     "paired_round_text_exact":[x["text_sha256"]==y["text_sha256"] for x,y in zip(rows["cpu"],rows["gpu"])],
                     "paired_round_tokens_exact":[x["token_sha256"]==y["token_sha256"] for x,y in zip(rows["cpu"],rows["gpu"])],
                     "medians":summary})
    # Do not pool diagnostic serial results with primary pipeline ABBA.
    result={"samples":samples,"pipeline_cases":cases,"aggregate_medians":stats,
            "gpu_vs_cpu_change_percent":{k:100*(stats["gpu"][k]/stats["cpu"][k]-1) for k in stats["cpu"] if stats["cpu"][k]},
            "pages":page,"all_rgb_features_equal":all(x["same_resized_rgb"] and x["same_visual_embedding"] for x in page)}
    if (a.root/"runs/serial-gpu/result/run.json").exists():
        result["serial_diagnostic"]={m:read_case(a.root,f"serial-{m}",m,samples,q,"serial") for m in ("cpu","gpu")}
    (a.root/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    with (a.root/"comparison.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f);writer.writerow(("sample_id","cpu_tokens_a_b","gpu_tokens_a_b","cpu_decode_tps","gpu_decode_tps",
            "cpu_decode_ms_per_token","gpu_decode_ms_per_token","cpu_language_ms","gpu_language_ms",
            "cpu_status_a_b","gpu_status_a_b","same_rgb","same_visual_embedding","all_four_text_exact","all_four_token_exact"))
        for r in page:
            c,g=r["medians"]["cpu"],r["medians"]["gpu"]
            writer.writerow((r["sample_id"],"/".join(map(str,c["generated_tokens"])),"/".join(map(str,g["generated_tokens"])),
                c["decode_tps"],g["decode_tps"],c["decode_ms_per_token"],g["decode_ms_per_token"],c["language_ms"],g["language_ms"],
                "/".join(c["statuses"]),"/".join(g["statuses"]),r["same_resized_rgb"],r["same_visual_embedding"],
                r["both_backends_all_text_exact"],r["both_backends_all_tokens_exact"]))
    print("MEDIANS",json.dumps(stats,ensure_ascii=False))
    for row in page:
        print(row["sample_id"],"same rgb+features",row["same_resized_rgb"],row["same_visual_embedding"],
              "exact text",row["both_backends_all_text_exact"],
              {m:(round(v["decode_tps"],2),v["generated_tokens"],v["statuses"]) for m,v in row["medians"].items()})


if __name__=="__main__":main()
