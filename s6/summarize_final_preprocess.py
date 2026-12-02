"""Audit the final two independent S6 preprocessing cohorts and paired results."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode=True
_spec=importlib.util.spec_from_file_location("s6_summary",Path(__file__).with_name("summarize.py"))
_s6=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_s6)
from PIL import Image, ImageChops


def load(p):return json.loads(p.read_text(encoding="utf8"))
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):return sha_bytes(p.read_bytes())


def validate_inputs(project,archive,plans,source_data):
    out={}
    baseline={s["id"]:s for s in plans["baseline"]}
    historic=project/"s6/results/board-layout-2026-12-01-WoenlES8/crops-v3"
    historic_ids={s["id"] for s in load(historic/"manifest.json")["samples"]}
    for s in plans["variant"]:
        id=s["id"];ref=source_data[id]
        assert sha(project/"data/ocr-eval-mini"/ref["image"])==ref["sha256"]
        old=baseline[id];assert len(old["tiles"])==len(s["tiles"])
        tiles=[]
        for a,b in zip(old["tiles"],s["tiles"]):
            assert a["original_rect_xywh"]==b["original_rect_xywh"] and a["file"]==b["file"]
            var=b["variant"];bp=archive/"baseline"/a["file"];vp=archive/"variant"/b["file"]
            equal=sha(bp)==sha(vp)
            assert (not var["changed"])==equal
            prev_eq=sha(historic/a["file"])==sha(bp) if id in historic_ids else None
            if prev_eq is not None:assert prev_eq
            with Image.open(bp) as ia, Image.open(vp) as ib:
                assert ib.size==(var["canvas_width"],var["canvas_height"])
                _,_,w,h=a["original_rect_xywh"]
                def cut(im):
                    x,y=(im.width-w)//2,(im.height-h)//2
                    return im.convert("RGB").crop((x,y,x+w,y+h))
                same_pixels=ImageChops.difference(cut(ia),cut(ib)).getbbox() is None
                if var["policy"]=="bounded_aspect" or not var["changed"]:assert same_pixels
            tiles.append({"file":b["file"],"old_v3_png_equal":prev_eq,"baseline_sha":sha(bp),"variant_sha":sha(vp),
                         "png_equal":equal,"source_roi_pixels_equal":same_pixels,**var})
        out[id]={"policy":s["variant_policy"],"changed_tiles":s["changed_tiles"],"total_tiles":len(tiles),"tiles":tiles}
    return out


def aggregate(pages):
    if not pages:return None
    m=[p["metrics"] for p in pages];q=[p["diagnostic_flat_cer"] for p in pages]
    ref=sum(x["reference_chars"] for x in q);edits=sum(x["edits"] for x in q)
    out={k:sum(x[k] for x in m) for k in m[0]}
    out.update({"diagnostic_edits":edits,"diagnostic_reference_chars":ref,"diagnostic_micro_cer":edits/ref,
                "limited_pages":sum(p["limited"] for p in pages),"empty_pages":sum(p["empty_page"] for p in pages),
                "formal_cer_text_micro":None,"formal_receipt_field_f1_micro":None,
                "formal_critical_field_exact_rate":None,"formal_formula_exact_rate":None})
    receipts=[p["diagnostic_receipt_value_presence"] for p in pages if "diagnostic_receipt_value_presence" in p]
    if receipts:out["diagnostic_receipt_hits"]=sum(x["hits"] for x in receipts);out["diagnostic_receipt_total"]=sum(x["total"] for x in receipts)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("archive",type=Path);a=p.parse_args()
    root=a.project.resolve();archive=a.archive.resolve();data_manifest=load(root/"data/ocr-eval-mini/manifest.json")
    source_data={s["id"]:s for s in data_manifest["samples"]}
    plans={mode:load(archive/mode/"manifest.json")["samples"] for mode in ("baseline","variant")}
    config=load(archive/"run-config.json")
    for mode in plans:assert sha(archive/mode/"manifest.json")==config["manifest_hashes"][mode]
    validation=validate_inputs(root,archive,plans,source_data)
    # Existing historical evidence is used only to check shared model/config hashes.
    historic_sha={}
    for line in (root/"s6/results/board-layout-2026-12-01-WoenlES8/provenance/shared-artifacts.sha256").read_text().splitlines():
        h,path=line.split("  ",1);historic_sha[path]=h
    model_check={path:(historic_sha[path]==h) for path,h in config["artifacts_sha256"].items() if path in historic_sha}
    assert all(model_check.values());assert len(model_check)>=8
    spec=importlib.util.spec_from_file_location("old_quality",root/"s5/quantization/summarize.py")
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rounds={}
    for label,mode in config["order"]:
        rows=plans[mode];files=[t["file"] for s in rows for t in s["tiles"]]
        result=_s6.rows_for(archive,label,files);pages={}
        for s in rows:
            id=s["id"];ref=source_data[id];reference=(root/"data/ocr-eval-mini"/ref["reference"]).read_text(encoding="utf8")
            tile_rows=[result["rows"][t["file"]] for t in s["tiles"]]
            tile_evidence=[]
            for t,r in zip(s["tiles"],tile_rows):
                m=r["metrics"];v=t.get("variant")
                want=[v["canvas_width"],v["canvas_height"]] if v else [t["canvas_size"]]*2
                assert [m["original_width"],m["original_height"]]==want,(id,t["file"],want,m)
                tile_evidence.append({"file":t["file"],"input_wh":want,"rgb_fingerprint":m["rgb_fingerprint"],
                    "visual_fingerprint":m["visual_fingerprint"],"generated_tokens":m["generated_tokens"],"status":m["status"],
                    "token_ids_sha256":sha_bytes(json.dumps(r["token_ids"],separators=(",",":")).encode("ascii"))})
            pred,merges=_s6.merge_tiles([(t,r["text"]) for t,r in zip(s["tiles"],tile_rows)])
            out=archive/"merged"/label;out.mkdir(parents=True,exist_ok=True);(out/f"{id}.md").write_bytes(pred.encode("utf8"))
            page={"policy":validation[id]["policy"],"dataset":ref["dataset"],"prediction_sha256":sha_bytes(pred.encode("utf8")),
                "reference_sha256":sha_bytes(reference.encode("utf8")),"changed_tiles":validation[id]["changed_tiles"] if mode=="variant" else 0,
                "diagnostic_flat_cer":_s6.cer(pred,reference),"metrics":_s6.total(tile_rows),"merge_actions":merges,
                "roi_evidence":tile_evidence,
                "roi_status":[r["metrics"]["status"] for r in tile_rows],"limited":any(r["metrics"]["status"]=="limit" for r in tile_rows),
                "empty_page":bool(reference.strip()) and not bool(pred.strip())}
            if ref.get("key_fields"):
                fields=dict(_s6.flat(load(root/"data/ocr-eval-mini"/ref["key_fields"])));presence=old.receipt_fields(pred,fields)
                page["diagnostic_receipt_value_presence"]={"hits":sum(presence.values()),"total":len(presence),"fields":presence}
            if id=="omni-zh-single-holdout":
                needle="y=-x^2-2x+3";page["diagnostic_specific_formula_count"]={"correct":_s6.normalize(pred).count(needle),"reference":_s6.normalize(reference).count(needle)}
            pages[id]=page
        groups={policy:aggregate([p for p in pages.values() if p["policy"]==policy]) for policy in ("bounded_aspect","conditional_contrast")}
        temp=[]
        with (archive/"runs"/label/"samples.csv").open(newline="",encoding="utf8") as f:
            for row in csv.DictReader(f):
                if row.get("soc_millic"):temp.append(float(row["soc_millic"])/1000.)
        rounds[label]={"mode":mode,"pages":pages,"groups":groups,"process_wall_ms":result["process"]["process_wall_ms"],
                       "peak_process_rss_kib":result["process"]["peak_process_rss_kib"],"min_soc_temp_c":min(temp,default=None),"max_soc_temp_c":max(temp,default=None),
                       "metrics":_s6.total(result["rows"].values())}
        print(label, "process_wall_ms",rounds[label]["process_wall_ms"])
        for id,page in pages.items():print(id,round(page["diagnostic_flat_cer"]["approx_cer"]*100,2),page.get("diagnostic_receipt_value_presence",{}).get("hits"),page["roi_status"])
    combined={}
    for mode in plans:
        series=[r for r in rounds.values() if r["mode"]==mode]
        def numeric_means(rows):return {k:statistics.mean(r[k] for r in rows) for k in rows[0] if all(isinstance(r[k],(float,int)) for r in rows)}
        combined[mode]={"round_count":len(series),"process_wall_mean_ms":statistics.mean(r["process_wall_ms"] for r in series),
            "repeat_page_equal":{k:len({r["pages"][k]["prediction_sha256"] for r in series})==1 if len(series)>1 else None for k in series[0]["pages"]},
            "repeat_tile_token_equal":{k:len({tuple(t["token_ids_sha256"] for t in r["pages"][k]["roi_evidence"]) for r in series})==1 if len(series)>1 else None for k in series[0]["pages"]},
            "mean_metrics":numeric_means([r["metrics"] for r in series]),
            "groups":{g:numeric_means([r["groups"][g] for r in series]) for g in series[0]["groups"]}}
    unchanged=[]
    first_a=next(r for r in rounds.values() if r["mode"]=="baseline")
    first_b=next(r for r in rounds.values() if r["mode"]=="variant")
    for id,info in validation.items():
        for v,a_tile,b_tile in zip(info["tiles"],first_a["pages"][id]["roi_evidence"],first_b["pages"][id]["roi_evidence"]):
            if v["png_equal"]:
                same={k:a_tile[k]==b_tile[k] for k in ("rgb_fingerprint","visual_fingerprint","token_ids_sha256")}
                unchanged.append({"sample_id":id,"file":v["file"],**same})
    summary={"scope":"development data only; formal v1 quality unavailable until structure and evaluation scope alignment",
             "diagnostic_policy":"fixed historical S5/S6 normalization and same annotation references, report groups separately",
             "shared_model_config_hashes_match":model_check,"input_verification":validation,"unchanged_roi_equivalence_first_pair":unchanged,"rounds":rounds,"combined":combined}
    (archive/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()
