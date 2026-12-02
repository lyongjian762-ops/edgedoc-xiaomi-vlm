"""Inspect MNN's actual autotune cache; create explicitly synthetic test overrides.

Only copies are changed. Override costs are NOT measured performance; they force
the native executor's existing min-cost selection for a controlled WGS test.
The original source cache and its real cost entries remain archived unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

WORKGROUPS=(8,16,32,64,128,256)


def sha(data):return hashlib.sha256(data).hexdigest()


def entries(data,Cache,inc,out):
    root=Cache.GetRootAs(data,0)
    key=f"gemv_conv_c8_buf{inc}_{out}".encode()
    found={}
    for i in range(root.BackendsLength()):
        backend=root.Backends(i)
        for j in range(backend.TuningsLength()):
            t=backend.Tunings(j)
            if t.Key()!=key:continue
            g=list(t.GloablSizeAsNumpy()); l=list(t.LocalSizeAsNumpy())
            wgs=int(g[0])
            assert wgs in WORKGROUPS and g==[wgs,(out+7)//8] and l==[wgs,1]
            assert wgs not in found and t.Name()==b"gemv_conv1x1_buf"
            off=t._tab.Offset(10)
            assert off and t.TimeCost()>0
            found[wgs]={"cost_us":t.TimeCost(),"offset":t._tab.Pos+off,"md5":t.Md5().decode()}
    assert set(found)==set(WORKGROUPS),(key,found)
    assert len({v["md5"] for v in found.values()})==1
    return found


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("schema","source","output"):ap.add_argument(n,type=Path)
    ap.add_argument("--shape",nargs=2,type=int,required=True);ap.add_argument("--wgs",type=int,choices=WORKGROUPS)
    a=ap.parse_args()
    sys.path.insert(0,str(a.schema))
    from CLCache.Cache import Cache
    raw=a.source.read_bytes();found=entries(raw,Cache,*a.shape)
    a.output.mkdir(parents=True,exist_ok=False)
    original={str(w):v["cost_us"] for w,v in found.items()}
    modes=(a.wgs,) if a.wgs else WORKGROUPS
    report={"key":"gemv_conv_c8_buf%d_%d"%tuple(a.shape),"original_sha256":sha(raw),
            "original_measured_tuning_cost_us":original,"original_min_cost_wgs":min(found,key=lambda x:found[x]["cost_us"]),
            "program_md5":next(iter(found.values()))["md5"],"overrides":{}}
    for wgs in modes:
        data=bytearray(raw)
        for w,v in found.items():
            assert struct.unpack_from("<I",data,v["offset"])[0]==v["cost_us"]
            struct.pack_into("<I",data,v["offset"],1 if w==wgs else 1000000000)
        after=entries(data,Cache,*a.shape)
        assert min(after,key=lambda x:after[x]["cost_us"])==wgs
        folder=a.output/str(wgs);folder.mkdir();(folder/"mnn_cachefile.bin").write_bytes(data)
        report["overrides"][str(wgs)]={"sha256":sha(data),"synthetic_cost_override":True}
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
