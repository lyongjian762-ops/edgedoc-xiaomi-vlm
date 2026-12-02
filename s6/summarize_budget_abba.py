"""Summarize board-side v3/v4 paired runs without reclassifying legacy CER as formal."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
# S6 summarize.py itself imports the S5 module named summarize; load S6
# under a different name so it can import that module without recursion.
_spec = importlib.util.spec_from_file_location("s6_summary", Path(__file__).with_name("summarize.py"))
_s6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s6)
cer,flat,merge_tiles,normalize,rows_for,total=(_s6.cer,_s6.flat,_s6.merge_tiles,_s6.normalize,_s6.rows_for,_s6.total)


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("previous", type=Path)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("old_quality", a.project / "s5/quantization/summarize.py")
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    config = load(a.archive/"run-config.json")
    plans = {m:load((a.previous if m=="v3" else a.archive)/f"crops-{m}/manifest.json")["samples"]
             for m in {mode for _,mode in config["order"]}}
    result = {}
    for label, mode in config["order"]:
        samples = [s for s in plans[mode] if s["id"] != "notice"]
        files = [t["file"] for s in samples for t in s["tiles"]]
        data = rows_for(a.archive, label, files)
        metrics = total(data["rows"].values())
        pages = {}
        for s in samples:
            id = s["id"]
            folder = a.project/"data/ocr-eval-mini/holdout"/id.removesuffix("-holdout")
            reference = (folder/"reference.txt").read_text(encoding="utf8")
            rows = [data["rows"][t["file"]] for t in s["tiles"]]
            pred, merges = merge_tiles([(t,r["text"]) for t,r in zip(s["tiles"],rows)])
            out = a.archive/"merged"/label
            out.mkdir(parents=True, exist_ok=True)
            # Preserve exact Unicode output as UTF-8; no evaluation normalization here.
            (out/f"{id}.md").write_bytes(pred.encode("utf8"))
            page = {"diagnostic_flat_cer": cer(pred, reference),
                    "prediction_sha256": hashlib.sha256(pred.encode("utf8")).hexdigest(),
                    "reference_sha256": hashlib.sha256(reference.encode("utf8")).hexdigest(),
                    "metrics": total(rows), "merge_actions": merges,
                    "limited": any(r["metrics"]["status"] == "limit" for r in rows),
                    "empty_page": bool(reference.strip()) and not bool(pred.strip()),
                    "roi_status": [r["metrics"]["status"] for r in rows],
                    "formal_cer_text": None, "formal_receipt_field_f1": None,
                    "formal_critical_field_exact_rate": None, "formal_formula_exact_rate": None}
            if id.startswith("cord"):
                fields = dict(flat(load(folder/"key-fields.json")))
                values = old.receipt_fields(pred, fields)
                page["diagnostic_receipt_value_presence"] = {"hits": sum(values.values()), "total": len(values), "fields": values}
            if id == "omni-zh-single-holdout":
                formula = "y=-x^2-2x+3"
                page["diagnostic_specific_formula_count"] = {"correct": normalize(pred).count(formula),
                    "reference_count": normalize(reference).count(formula)}
            pages[id] = page
        docs = [v["diagnostic_flat_cer"] for k,v in pages.items() if k.startswith("omni")]
        receipts = [v["diagnostic_receipt_value_presence"] for k,v in pages.items() if k.startswith("cord")]
        temps = []
        with (a.archive/"runs"/label/"samples.csv").open(newline="",encoding="utf8") as f:
            for row in csv.DictReader(f):
                if row.get("soc_millic"):
                    temps.append(float(row["soc_millic"])/1000.)
        stat = {**metrics,
                "diagnostic_doc_cer": sum(x["edits"] for x in docs)/sum(x["reference_chars"] for x in docs),
                "diagnostic_document_edits": sum(x["edits"] for x in docs),
                "diagnostic_document_reference_chars": sum(x["reference_chars"] for x in docs),
                "diagnostic_receipt_hits": sum(x["hits"] for x in receipts),
                "diagnostic_receipt_total": sum(x["total"] for x in receipts),
                "limited_pages": sum(x["limited"] for x in pages.values()),
                "empty_pages": sum(x["empty_page"] for x in pages.values()),
                "formal_cer_text_micro": None, "formal_receipt_field_f1_micro": None,
                "formal_critical_field_exact_rate": None, "formal_formula_exact_rate": None,
                "process_wall_ms": data["process"]["process_wall_ms"],
                "peak_process_rss_kib": data["process"]["peak_process_rss_kib"],
                "min_soc_temp_c": min(temps,default=None), "max_soc_temp_c": max(temps,default=None)}
        result[label] = {"mode": mode, "aggregate": stat, "pages": pages, "process": data["process"]}
        print(label,stat)
    combined = {}
    for mode in plans:
        series = [r for r in result.values() if r["mode"]==mode]
        if not series:
            continue
        agg = [r["aggregate"] for r in series]
        averages = {k:statistics.mean([r[k] for r in agg]) for k in agg[0] if all(isinstance(r[k],(int,float)) for r in agg)}
        consistency = {page: len({r["pages"][page]["prediction_sha256"] for r in series})==1
                       if len(series)>1 else None for page in series[0]["pages"]}
        combined[mode] = {"round_count":len(series), "mean":averages, "per_page_repeat_byte_equal":consistency}
    report = {"scope":"reused S6 development/diagnostic set, no formal acceptance or generalization claim",
              "evaluation":"legacy S5/S6 diagnostic normalization for historical comparison; formal v1 metrics remain null until scope parser is validated",
              "rounds":result,"combined":combined}
    (a.archive/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
