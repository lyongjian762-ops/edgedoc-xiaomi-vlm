"""Verify both graph comparison routes retained the same chosen lm_head WGS."""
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
    report={}
    for d in sorted((a.root/"runs").glob("live-*"))+sorted((a.root/"runs").glob("full-profile-*")):
        m=entries((d/"mnn_cachefile.bin").read_bytes(),Cache,1024,248320)
        w=min(m,key=lambda x:m[x]["cost_us"])
        assert w==32 and m[w]["cost_us"]==1,d
        report[d.name]={"chosen_head_wgs":w,"program_md5":m[w]["md5"]}
    assert len(report)==10
    (a.root/"cache-verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Verified",len(report),"written caches")


if __name__=="__main__":main()
