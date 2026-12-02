"""Compare same-region OCR after removing known markup (diagnostic, not benchmark)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata


def normalize(s):
    s=s.replace("²","^2").replace("−","-")
    s=unicodedata.normalize("NFKC",s)
    s=re.sub(r"(?m)^\s*#{1,6}\s+","",s)
    for token in ("**","__","\x60","<fcel>","<ecel>","<lcel>","<nl>","<ucel>","<xcel>","\\(","\\)","\\[","\\]","$"):
        s=s.replace(token,"")
    s=s.replace("\\triangle","\\Delta").replace("{","").replace("}","")
    return re.sub(r"\s+","",s)


def cer(pred,ref):
    a,b=normalize(pred),normalize(ref)
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):row.append(min(previous[j]+1,row[-1]+1,previous[j-1]+(x!=y)))
        previous=row
    return {"edits":previous[-1],"reference_chars":len(b),"prediction_chars":len(a),"approx_cer":previous[-1]/len(b)}


def format_diagnostic(holdout,output):
    manifest=json.loads((holdout/"manifest.json").read_text())
    report={}
    for mode in ("cpu","gpu"):
        for letter in ("a","b"):
            pages={}
            for s in manifest["samples"]:
                if s["dataset"]!="OmniDocBench":continue
                ref=(holdout/s["reference_folder"]/"reference.txt").read_text(encoding="utf8")
                text=(holdout/"runs"/f"pipeline-{letter}-{mode}"/"result"/f"page-{s['order']}.md").read_text(encoding="utf8")
                pages[s["id"]]=cer(text,ref)
            report[f"{mode}-{letter}"]={"pages":pages,
                "aggregate":sum(v["edits"] for v in pages.values())/sum(v["reference_chars"] for v in pages.values())}
    output.write_text(json.dumps(report,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    p.add_argument("--holdout",type=Path,help="Optional post-hoc markup-only diagnostic on the previous five-page archive")
    a=p.parse_args();root=a.archive
    manifest=json.loads((root/"inputs/manifest.json").read_text());res=root/"runs/result"
    process=json.loads((root/"runs/process.json").read_text())
    assert not process["timed_out"] and process["returncode"] in (0,2)
    rows=[]
    for i,s in enumerate(manifest["samples"],1):
        assert hashlib.sha256((root/"inputs"/s["file"]).read_bytes()).hexdigest()==s["sha256"]
        text=(res/f"page-{i}.md").read_text(encoding="utf8");m=json.loads((res/f"page-{i}.json").read_text())
        row={**s,"prediction":text,"quality":cer(text,s["reference"]),"metrics":m}
        if s["id"].startswith("math"):row["negative_quadratic_formula_present"]="y=-x^2-2x+3" in normalize(text)
        rows.append(row)
        print(s["id"],row["quality"],repr(text),row.get("negative_quadratic_formula_present"))
    (root/"summary.json").write_text(json.dumps({"process":process,"samples":rows,"method":manifest["method"]},ensure_ascii=False,indent=2)+"\n")
    if a.holdout:format_diagnostic(a.holdout,root/"format-diagnostic.json")


if __name__=="__main__":main()
