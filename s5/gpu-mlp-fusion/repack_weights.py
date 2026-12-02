"""Create an independent full-size merged Q4 weight file on the target."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from prepare_graph import merged_bytes, MODEL_SHA


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","manifest","destination"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    assert not a.destination.exists() and sha(a.source)==MODEL_SHA
    report=json.loads(a.manifest.read_text());assert len(report["matches"])==24
    shutil.copyfile(a.source,a.destination)
    layers=[]
    with a.source.open("rb") as orig,a.destination.open("r+b") as dst:
        for r in report["matches"]:
            g,u=r["gate"],r["up"]
            orig.seek(g[0]);gate=orig.read(sum(g[1:]))
            orig.seek(u[0]);up=orig.read(sum(u[1:]))
            merged=merged_bytes(gate,up,g[1:])
            dst.seek(g[0]);dst.write(merged)
            layers.append({"layer":r["layer"],"offset":g[0],"bytes":len(merged),
                           "sha256":hashlib.sha256(merged).hexdigest(),"unused_padding_bytes":22})
    assert a.destination.stat().st_size==a.source.stat().st_size and sha(a.source)==MODEL_SHA
    (a.destination.parent/"weight-manifest.json").write_text(json.dumps({
        "source_sha256":MODEL_SHA,"merged_sha256":sha(a.destination),"size_bytes":a.destination.stat().st_size,
        "layers":layers},indent=2)+"\n")


if __name__=="__main__":main()
