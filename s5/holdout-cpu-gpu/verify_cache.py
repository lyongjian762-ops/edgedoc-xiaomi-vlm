"""Check GPU resident runs retained the prior validated WGS32 preference."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gpu-decode-memory"))
from cache_policy import entries


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("schema",type=Path);p.add_argument("root",type=Path);a=p.parse_args()
    sys.path.insert(0,str(a.schema))
    from CLCache.Cache import Cache
    runs=sorted((a.root/"runs").glob("pipeline-*-gpu"))+[a.root/"runs/pilot-gpu"]
    if (a.root/"runs/serial-gpu").exists():runs.append(a.root/"runs/serial-gpu")
    report={}
    for d in runs:
        m=entries((d/"mnn_cachefile.bin").read_bytes(),Cache,1024,248320)
        w=min(m,key=lambda x:m[x]["cost_us"])
        assert w==32 and m[w]["cost_us"]==1,d
        report[d.name]={"head_wgs_preference":w,"program_md5":m[w]["md5"],"synthetic_preference":True}
    (a.root/"cache-verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Verified",len(report),"GPU caches")


if __name__=="__main__":main()
