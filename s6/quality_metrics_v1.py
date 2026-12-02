"""Strict *scoring core* for docs/ocr-quality-metrics-v1.md.

Consumes already scope-aligned, structure-parsed text, canonical typed fields
and aligned formulas. It deliberately does not guess scope from raw Markdown,
match against reference substrings, or correct recognized characters.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import unicodedata

# Unicode White_Space: explicit set rather than Python's slightly different
# str.isspace() definition. NFC uses the reported Unicode database version.
WHITE_SPACE = frozenset(map(chr, (*range(0x9,0xE),0x20,0x85,0xA0,0x1680,
                                  *range(0x2000,0x200B),0x2028,0x2029,
                                  0x202F,0x205F,0x3000)))


def normalize_text(text):
    return "".join(x for x in unicodedata.normalize("NFC", text) if x not in WHITE_SPACE)


def edit_counts(reference, prediction):
    """Return (S,D,I), with deterministic diagonal > deletion > insertion ties."""
    ref, pred = normalize_text(reference), normalize_text(prediction)
    # Each cell holds (total edits, substitutions, deletions, insertions).
    prev = [(j,0,0,j) for j in range(len(pred)+1)]
    for i,a in enumerate(ref,1):
        row = [(i,0,i,0)]
        for j,b in enumerate(pred,1):
            x = prev[j-1]; diff = int(a!=b)
            diag = (x[0]+diff,x[1]+diff,x[2],x[3])
            x = prev[j]; delete = (x[0]+1,x[1],x[2]+1,x[3])
            x = row[j-1]; insert = (x[0]+1,x[1],x[2],x[3]+1)
            row.append(min((diag,delete,insert),key=lambda c:c[0]))
        prev = row
    edits,s,d,i = prev[-1]
    return {"reference_chars":len(ref),"prediction_chars":len(pred),"substitutions":s,
            "deletions":d,"insertions":i,"edits":edits,"cer":edits/len(ref) if ref else None}


def ratio(num, den):
    return num/den if den else None


def text_micro(rows):
    """Missing evaluation data invalidates the aggregate. Empty prediction is data."""
    if not rows or any(r is None for r in rows):
        return None
    n=sum(r["reference_chars"] for r in rows)
    counts={k:sum(r[k] for r in rows) for k in ("substitutions","deletions","insertions","edits")}
    return {**counts,"reference_chars":n,"cer_text_micro":ratio(counts["edits"],n)}


def key(field):
    # Scope/typed-value parsing must precede this core. JSON encoding of the
    # canonical value preserves type, sign and units; no substring matching.
    return (field["path"],field["group"],json.dumps(field["canonical_value"],sort_keys=True,ensure_ascii=False))


def fields(reference, prediction):
    """One-to-one matching within predeclared field scope, including repetitions."""
    r,p = Counter(map(key,reference)),Counter(map(key,prediction))
    tp=sum((r&p).values()); fp=sum((p-r).values()); fn=sum((r-p).values())
    crit=Counter(key(f) for f in reference if f.get("critical",False))
    correct=sum((crit&p).values()); count=sum(crit.values())
    return {"tp":tp,"fp":fp,"fn":fn,"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),
            "f1":ratio(2*tp,2*tp+fp+fn),"critical_correct":correct,"critical_total":count,
            "critical_exact_rate":ratio(correct,count)}


def field_micro(rows):
    if not rows or any(r is None for r in rows):return None
    counts={k:sum(r[k] for r in rows) for k in ("tp","fp","fn","critical_correct","critical_total")}
    tp,fp,fn=counts["tp"],counts["fp"],counts["fn"]
    return {**counts,"receipt_field_f1_micro":ratio(2*tp,2*tp+fp+fn),
            "critical_field_exact_rate":ratio(counts["critical_correct"],counts["critical_total"])}


def formulas(reference, prediction):
    """Inputs have fixed matched IDs and canonical formula strings; no semantic rewrite."""
    def mapping(items):
        out={}
        for item in items:
            i=item["id"]
            if i in out:raise ValueError(f"duplicate formula id {i}")
            out[i]=unicodedata.normalize("NFC",item["canonical_formula"])
        return out
    r,p = mapping(reference),mapping(prediction)
    correct=sum(i in p and p[i]==v for i,v in r.items())
    return {"correct":correct,"total":len(r),"extra_count":len(p.keys()-r.keys()),
            "formula_exact_rate":ratio(correct,len(r))}


def formula_micro(rows):
    if not rows or any(r is None for r in rows):return None
    counts={k:sum(r[k] for r in rows) for k in ("correct","total","extra_count")}
    return {**counts,"formula_exact_rate":ratio(counts["correct"],counts["total"])}


def score(sample):
    out={"sample_id":sample["sample_id"],"unicode_version":unicodedata.unidata_version,
         "text":None,"fields":None,"formulas":None}
    if sample.get("text_scope_validated") is True:
        a,b=sample.get("reference_text"),sample.get("prediction_text")
        if isinstance(a,str) and isinstance(b,str):out["text"]=edit_counts(a,b)
    if sample.get("field_scope_validated") is True:
        a,b=sample.get("reference_fields"),sample.get("prediction_fields")
        if isinstance(a,list) and isinstance(b,list):out["fields"]=fields(a,b)
    if sample.get("formula_alignment_validated") is True:
        a,b=sample.get("reference_formulas"),sample.get("prediction_formulas")
        if isinstance(a,list) and isinstance(b,list):out["formulas"]=formulas(a,b)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="JSON array of validated structured sample records")
    p.add_argument("output",type=Path)
    a=p.parse_args()
    samples=json.loads(a.input.read_text(encoding="utf8"))
    # Group must be frozen by dataset/benchmark task upstream; do not average
    # receipt text and document text across incompatible annotation scopes.
    results=[{**score(s),"metric_group":s["metric_group"]} for s in samples]
    groups={}
    for g in sorted({r["metric_group"] for r in results}):
        rows=[r for r in results if r["metric_group"]==g]
        groups[g]={"text_micro":text_micro([r["text"] for r in rows]),
                   "field_micro":field_micro([r["fields"] for r in rows]),
                   "formula_micro":formula_micro([r["formulas"] for r in rows])}
    a.output.write_text(json.dumps({"protocol":"v1-core","unicode_version":unicodedata.unidata_version,
         "samples":results,"groups":groups},ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()
