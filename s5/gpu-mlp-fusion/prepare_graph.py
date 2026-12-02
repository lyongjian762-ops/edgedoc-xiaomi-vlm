"""Fuse exactly matched Q4 Gate/Up projections, preserving all weight codes.

The split control uses MNN's normal Slice + MUL_SILU. The fused candidate uses
one explicit EdgeDoc Extra op that consumes both contiguous output halves.
No change to the original model; weights are rewritten into a separate file.
"""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import sys

MODEL_SHA="603a2025baa1e4c5ae23b88129f398c0fac682a4892ec78d00da960f8b73b8d9"
INC, OUT=1024,3584
EXTRA="EdgedocGateUpSilu"


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def matching(g):
    ops=g["oplists"];use=collections.defaultdict(list)
    for i,o in enumerate(ops):
        for k in o.get("inputIndexes",[]):use[k].append(i)
    matches=[]
    for i,gate in enumerate(ops):
        m=re.fullmatch(r"/layers\.(\d+)/mlp/gate_proj/Linear",gate["name"])
        if not m:continue
        up,mul=ops[i+1:i+3];layer=int(m[1])
        assert up["name"]==f"/layers.{layer}/mlp/up_proj/Linear"
        assert gate["type"]==up["type"]=="Convolution" and gate["inputIndexes"]==up["inputIndexes"]
        assert use[gate["outputIndexes"][0]]==use[up["outputIndexes"][0]]==[i+2]
        assert mul["type"]=="BinaryOp" and mul["main"]["opType"]=="MUL_SILU"
        assert mul["inputIndexes"]==up["outputIndexes"]+gate["outputIndexes"]
        for op in (gate,up):
            q=op["main"]["quanParameter"];c=op["main"]["common"]
            assert (c["inputCount"],c["outputCount"],c["kernelX"],c["kernelY"],c["group"])==(INC,OUT,1,1,1)
            assert not c["relu"] and not c["relu6"]
            assert q["aMaxOrBits"]==4 and not q["shapeInt32"] and q["scaleStorage"]=="FP16" and q["readType"]==OUT*INC//64
            assert op["main"]["external"][1:]==[22+INC*OUT//2,OUT*INC//64*4,0,0]
        assert gate["main"]["quanParameter"]==up["main"]["quanParameter"]
        a=gate["main"]["external"];b=up["main"]["external"]
        assert a[0]+sum(a[1:])==b[0]
        matches.append({"index":i,"layer":layer,"gate":a,"up":b,"names":[gate["name"],up["name"],mul["name"]]})
    assert len(matches)==24 and [x["layer"] for x in matches]==list(range(24))
    return matches


def merged_bytes(gate,up,sizes):
    wl,al,_,_=sizes
    assert len(gate)==len(up)==wl+al
    header=b"\x02"+struct.pack("<hhB",OUT,INC,16)+bytes(range(248,256))+bytes(range(8))
    assert gate[:22]==up[:22]==header
    h=b"\x02"+struct.pack("<hhB",2*OUT,INC,16)+header[6:]
    combined=h+gate[22:wl]+up[22:wl]+gate[wl:]+up[wl:]
    assert len(combined)==2*(wl+al)-22
    # Prove both original compressed code streams and scale/offset bytes are
    # preserved, rather than requantized or approximated.
    w=wl-22
    assert combined[22:22+w]==gate[22:wl] and combined[22+w:22+2*w]==up[22:wl]
    assert combined[22+2*w:22+2*w+al]==gate[wl:] and combined[22+2*w+al:]==up[wl:]
    return combined


def rewrite(g, mode, records):
    result=copy.deepcopy(g);new_ops=[];names=result["tensorName"]
    indices={r["index"]:r for r in records};ops=result["oplists"];skip=set()
    for i,o in enumerate(ops):
        if i in skip:continue
        if i not in indices:new_ops.append(o);continue
        gate,up,mul=ops[i:i+3];skip.update((i+1,i+2))
        fused_name=gate["name"].replace("gate_proj","gate_up_proj")
        combined=len(names);names.append(fused_name)
        conv=copy.deepcopy(gate);conv["name"]=fused_name;conv["outputIndexes"]=[combined]
        c=conv["main"]["common"];q=conv["main"]["quanParameter"]
        c["outputCount"]=2*OUT;q["readType"]*=2
        a=gate["main"]["external"];wl,al=a[1:3]
        conv["main"]["external"]=[a[0],2*wl-22,2*al,0,0]
        new_ops.append(conv)
        if mode=="split":
            new_ops.append({"name":fused_name+"/split","type":"Slice","main_type":"Slice",
                            "inputIndexes":[combined],"outputIndexes":gate["outputIndexes"]+up["outputIndexes"],
                            "main":{"axis":1,"slicePoints":[OUT],"sourceType":"CAFFE"}})
            new_ops.append(mul)
        else:
            assert mode=="extra"
            new_ops.append({"name":mul["name"]+"/EdgedocGateUpSilu","type":"Extra","main_type":"Extra",
                "inputIndexes":[combined],"outputIndexes":mul["outputIndexes"],
                "main":{"type":EXTRA,"engine":"EdgeDoc","vector":False}})
    result["oplists"]=new_ops;result["tensorNumber"]=len(names)
    return result


def convert(graph,path,site):
    path.write_text(json.dumps(graph,indent=2)+"\n")
    sys.path.insert(0,str(site));import _tools
    model=path.with_suffix(".mnn")
    _tools.mnnconvert(["mnnconvert","-f","JSON","--modelFile",str(path),"--MNNModel",str(model)])
    assert model.stat().st_size>0
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("graph","weights","previous_fixtures","mnn_site","output"):p.add_argument(n,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    assert sha(a.weights)==MODEL_SHA
    src=json.loads(a.graph.read_text());records=matching(src)
    report={"source_model_sha256":MODEL_SHA,"original_ops":len(src["oplists"]),"matches":records}
    # Independent layer 0 actual graph (not a synthetic GEMV) and projected weights.
    fixture=a.output/"fixture";fixture.mkdir()
    g=copy.deepcopy(src["oplists"][records[0]["index"]:records[0]["index"]+3])
    for k,op in enumerate(g[:2]):
        op["inputIndexes"]=[0];op["outputIndexes"]=[k+1]
    g[2]["inputIndexes"]=[2,1];g[2]["outputIndexes"]=[3]
    gate=(a.previous_fixtures/"gate/projection.mnn.weight").read_bytes()
    up=(a.previous_fixtures/"up/projection.mnn.weight").read_bytes()
    g[0]["main"]["external"][0]=0;g[1]["main"]["external"][0]=len(gate)
    small={"bizCode":"MNNTest","sourceType":"ONNX","usage":"INFERENCE","tensorNumber":4,
           "tensorName":["input","gate","up","output"],"outputName":["output"],
           "oplists":[{"type":"Input","main_type":"Input","name":"input","outputIndexes":[0],
                       "main":{"dims":[1,INC,1,1],"dtype":"DT_FLOAT","dformat":"NC4HW4"}}]+g}
    merged=merged_bytes(gate,up,g[0]["main"]["external"][1:])
    record=[{"index":1}]
    for mode in ("base","split","extra"):
        folder=fixture/mode;folder.mkdir()
        graph=small if mode=="base" else rewrite(small,mode,record)
        model=convert(graph,folder/"mlp.json",a.mnn_site)
        (folder/"mlp.mnn.weight").write_bytes(gate+up if mode=="base" else merged)
    shutil.copyfile(a.previous_fixtures/"gate/input.f32",fixture/"input.f32")
    assert (fixture/"input.f32").read_bytes()==(a.previous_fixtures/"up/input.f32").read_bytes()
    # Full model graph only; produce merged weights on the board to avoid a
    # 404 MB transfer. All 24 spans use exactly their original offsets.
    for mode in ("split","extra"):
        graph=rewrite(src,mode,records)
        model=convert(graph,a.output/f"llm-{mode}.json",a.mnn_site)
        report[mode]={"ops":len(graph["oplists"]),"graph_sha256":sha(model)}
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print("matched",len(records),"graph ops",report["original_ops"],report["split"]["ops"],report["extra"]["ops"])


if __name__=="__main__":main()
