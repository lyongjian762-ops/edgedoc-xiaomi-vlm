"""Check MNN's written caches retained the forced test WGS selection."""
import argparse
import json
from pathlib import Path
import sys
from cache_policy import entries


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("schema",type=Path);p.add_argument("root",type=Path);a=p.parse_args()
    sys.path.insert(0,str(a.schema))
    from CLCache.Cache import Cache
    root=a.root;result={}
    selection=json.loads((root/"selection.json").read_text());head_wgs=selection["chosen_head_wgs"]
    for run in sorted((root/"runs").glob("wgs-*")):
        wgs=int(run.name.rsplit("-",1)[1])
        found=entries((run/"mnn_cachefile.bin").read_bytes(),Cache,1024,248320)
        actual=min(found,key=lambda w:found[w]["cost_us"])
        assert actual==wgs and found[wgs]["cost_us"]==1,run
        result[run.name]={"forced_wgs":wgs,"min_cost_wgs_in_written_cache":actual,"md5":found[wgs]["md5"]}
    for run in sorted((root/"runs").glob("live-*-selected"))+[root/"runs/full-profile-selected"]:
        found=entries((run/"mnn_cachefile.bin").read_bytes(),Cache,1024,248320)
        actual=min(found,key=lambda w:found[w]["cost_us"])
        assert actual==head_wgs and found[head_wgs]["cost_us"]==1,run
        result[run.name]={"forced_wgs":head_wgs,"min_cost_wgs_in_written_cache":actual,"md5":found[head_wgs]["md5"]}
    (root/"cache-verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Verified {len(result)} written caches retained intended synthetic WGS preference.")


if __name__=="__main__":main()
