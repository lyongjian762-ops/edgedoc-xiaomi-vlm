"""Whole-page quality and time trade-off for the initial annotation-free S6 frontend."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode=True
project=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project/"s5/ocr-quality-diagnostic"))
from summarize import normalize,cer


def load(path):return json.loads(path.read_text(encoding="utf8"))


def split_lines(s):
    return [x for x in re.split(r"(?<=\n)|(?<=<nl>)",s) if normalize(x)]


def merge_tiles(items):
    text="";actions=[]
    for tile,pred in items:
        action={"file":tile["file"],"overlap_above_analysis_px":tile["overlap_above_analysis_px"],"duplicate_lines_removed":0}
        if text and tile["overlap_above_analysis_px"]>0:
            a,b=split_lines(text),split_lines(pred)
            match=0
            for n in range(min(4,len(a),len(b)),0,-1):
                aa=[normalize(x) for x in a[-n:]];bb=[normalize(x) for x in b[:n]]
                if aa==bb and sum(len(x) for x in aa)>=10:
                    match=n;break
            if match:
                # Remove only a confirmed boundary overlap, not globally
                # repeated phrases or numbers. Preserve all raw tile outputs.
                # Locate prefix segments by consuming the original string.
                chunks=re.split(r"(?<=\n)|(?<=<nl>)",pred);n=0;offset=0
                for c in chunks:
                    offset+=len(c)
                    if normalize(c):n+=1
                    if n==match:break
                pred=pred[offset:];action["duplicate_lines_removed"]=match
            else:action["warning"]="no exact boundary overlap match; preserved all text"
        text+=(("\n\n" if text else "")+pred)
        actions.append(action)
    return text,actions


def rows_for(root,mode,files):
    d=root/"runs"/mode;res=d/"result";p=load(d/"process.json");run=load(res/"run.json")
    assert p["returncode"] in (0,2) and not p["timed_out"] and run["completed"]==len(files) and run["invalid"]==0
    data={}
    for i,file in enumerate(files,1):
        m=load(res/f"page-{i}.json")
        assert Path(m["path"]).name==file and m["status"] in ("ok","limit","empty_eog") and m["logical_length_after_reset"]==0
        ts=load(res/f"page-{i}.tokens.json");assert len(ts)==m["generated_tokens"]+(m["status"] in ("ok","empty_eog"))
        data[file]={"text":(res/f"page-{i}.md").read_text(encoding="utf8"),"metrics":m,"token_ids":ts}
    return {"process":p,"run":run,"rows":data}


def total(rows):
    fields=("language_ms","prefill_ms","decode_ms","sample_ms","vision_ms","preprocess_ms","generated_tokens")
    return {**{k:sum(x["metrics"][k] for x in rows) for k in fields},
            "tile_count":len(rows),"limited_tiles":sum(x["metrics"]["status"]=="limit" for x in rows),
            "empty_eog_tiles":sum(x["metrics"]["status"]=="empty_eog" for x in rows)}


def flat(x,prefix=""):
    if isinstance(x,dict):
        for k,v in x.items():yield from flat(v,prefix+"."+k if prefix else k)
    elif isinstance(x,list):
        for i,v in enumerate(x):yield from flat(v,prefix+f"[{i}]")
    elif isinstance(x,str):yield prefix,x


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("holdout",type=Path)
    p.add_argument("--bf16",type=Path);a=p.parse_args()
    root=a.archive;config=load(root/"run-config.json");layout=load(root/config["crop_dir"]/"manifest.json")
    old=load(a.holdout/"manifest.json");meta={x["id"]:x for x in old["samples"]}
    spec=importlib.util.spec_from_file_location("oldquality",project/"s5/quantization/summarize.py")
    oldq=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldq)
    cases={k:rows_for(root,("adaptive-v2" if k=="adaptive" and (root/"runs/adaptive-v2/result/run.json").exists() else k),v) for k,v in config["cases"].items()}
    out=root/"merged";out.mkdir(exist_ok=True);results={}
    for s in layout["samples"]:
        id=s["id"]
        if id=="notice":
            notice=cases["notice-smoke"]["rows"][s["crop"]["file"]]
            results[id]={"layout":s,"smoke":notice};continue
        entry=meta[id];ref_folder=a.holdout/entry["reference_folder"]
        reference=(ref_folder/"reference.txt").read_text(encoding="utf8")
        index=entry["order"];original=a.holdout/"runs/pipeline-a-cpu/result";original_text=(original/f"page-{index}.md").read_text(encoding="utf8")
        original_metrics=load(original/f"page-{index}.json")
        crop=cases["crop-only"]["rows"][s["crop"]["file"]]
        tiles=[cases["adaptive"]["rows"][t["file"]] for t in s["tiles"]]
        merged,actions=merge_tiles([(t,r["text"]) for t,r in zip(s["tiles"],tiles)])
        (out/f"{id}.md").write_text(merged,encoding="utf8")
        pred={"baseline":original_text,"crop":crop["text"],"adaptive":merged}
        quality={}
        for mode,text in pred.items():
            if entry["dataset"]=="OmniDocBench":
                quality[mode]=cer(text,reference)
            else:
                fields=dict(flat(load(ref_folder/"key-fields.json")))
                values=oldq.receipt_fields(text,fields)
                quality[mode]={"fields":fields,"presence":values,"hits":sum(values.values()),"total":len(values),
                               "diagnostic_all_text_cer":cer(text,reference)}
            if id=="omni-zh-single-holdout":
                quality[mode]["correct_negative_formula_count"]=normalize(text).count("y=-x^2-2x+3")
                quality[mode]["reference_formula_count"]=normalize(reference).count("y=-x^2-2x+3")
                quality[mode]["isosceles_correct"]="等腰三角形" in text
        results[id]={"layout":s,"reference":reference,"predictions":pred,"quality":quality,"merge_actions":actions,
            "metrics":{"baseline":total([{"metrics":original_metrics}]),"crop":total([crop]),"adaptive":total(tiles)}}
        print(id, "tiles",len(tiles),{k:(round(v["approx_cer"],4) if "approx_cer" in v else f"{v['hits']}/{v['total']}") for k,v in quality.items()})
    aggregate={}
    for mode in ("baseline","crop","adaptive"):
        rows=[r for k,r in results.items() if k!="notice"]
        docs=[r["quality"][mode] for r in rows if "approx_cer" in r["quality"][mode]]
        receipts=[r["quality"][mode] for r in rows if "hits" in r["quality"][mode]]
        aggregate[mode]={"doc_cer":sum(x["edits"] for x in docs)/sum(x["reference_chars"] for x in docs),
                         "receipt_hits":sum(x["hits"] for x in receipts),"receipt_total":sum(x["total"] for x in receipts),
                         **{k:sum(r["metrics"][mode][k] for r in rows) for k in rows[0]["metrics"][mode]}}
    report={"scope":"first automatic frontend feasibility; same previously diagnosed set, no independent generalization claim",
            "crop_dir":config["crop_dir"],"aggregate":aggregate,"pages":results,
            "process_wall_ms":{k:v["process"]["process_wall_ms"] for k,v in cases.items()}}
    if (root/"runs/adaptive-v2/result/run.json").exists():
        report["initial_adaptive_failure"]=load(root/"runs/adaptive/process.json")
    if a.bf16 and (a.bf16/"summary.json").exists():
        pc=load(a.bf16/"summary.json");outpc=[]
        for m in pc["samples"]:
            pred=(a.bf16/f"{m['sample']}-{m['mode']}"/"page.md").read_text(encoding="utf8")
            id=m["sample"]+"-holdout"
            ref=results[id]["reference"]
            outpc.append({**m,"quality":cer(pred,ref),"negative_formula_count":normalize(pred).count("y=-x^2-2x+3"),"output":pred})
        report["pc_bf16"]=outpc
        if (a.bf16/"run-status.json").exists():report["pc_bf16_run_status"]=load(a.bf16/"run-status.json")
    (root/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print("AGGREGATE",json.dumps(aggregate,ensure_ascii=False))
    print("WALL",report["process_wall_ms"])


if __name__=="__main__":main()
