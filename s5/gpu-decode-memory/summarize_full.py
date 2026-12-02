"""Evaluate the selected shape/WGS policy through real RKNN -> MNN OCR."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gpu-decode-kernels"))
import summarize as previous


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);a=p.parse_args();root=a.root
    summary={"probe":json.loads((root/"probe-summary.json").read_text()),
             "head_sweep":json.loads((root/"selection.json").read_text())}
    summary["live"]={}
    for page in ("notice","mixed"):
        runs={mode:[previous.ocr(root,f"live-{page}-{letter}-{mode}") for letter in "ab"] for mode in ("group","selected")}
        fields=("process_wall_ms","request_ms","prefill_ms","decode_ms","decode_ms_per_token","sample_ms","peak_rss_kib")
        averages={mode:{f:median(r[f] for r in rows) for f in fields} for mode,rows in runs.items()}
        changes={f:100*(averages["selected"][f]/averages["group"][f]-1) for f in fields if averages["group"][f]}
        exact=all(previous.same(r,runs["group"][0]) for rows in runs.values() for r in rows)
        summary["live"][page]={"runs":runs,"medians":averages,"changes_percent":changes,"all_tokens_text_features_equal":exact}
        print(page,"exact",exact,"medians",averages,"changes",changes)
    previous.MODES=("unused","group","selected")
    summary["full_model_device_diagnostic"]=previous.full_profiles(root)
    (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":main()
