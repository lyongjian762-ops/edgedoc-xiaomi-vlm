"""Read-only audit of shared-input quantized projections and prior device Events."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
from statistics import median


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("graph","profile","output"):p.add_argument(n,type=Path)
    a=p.parse_args();g=json.loads(a.graph.read_text());ops=g["oplists"]
    consumers=collections.defaultdict(list);shared=collections.defaultdict(list)
    for i,o in enumerate(ops):
        for k in o.get("inputIndexes",[]):consumers[k].append(i)
        if o["type"]=="Convolution" and len(o.get("inputIndexes",[]))==1:
            shared[o["inputIndexes"][0]].append(i)
    classes=collections.defaultdict(list);op_class={}
    for tensor,ids in shared.items():
        if len(ids)<2:continue
        key=tuple(re.sub(r"/layers\.\d+","/layers.N",ops[i]["name"]) for i in ids)
        name="mlp" if "/mlp/" in key[0] else ("linear_attention" if "in_proj_qkv" in key[0] else "full_attention")
        projections=[]
        for i in ids:
            o=ops[i];c=o["main"]["common"];q=o["main"]["quanParameter"]
            projections.append({"index":i,"name":o["name"],"shape":[c["inputCount"],c["outputCount"]],
                "quant_bits":q["aMaxOrBits"],"group":c["inputCount"]*c["outputCount"]//q["readType"],
                "external":o["main"]["external"],
                "consumers":[{"index":j,"name":ops[j]["name"],"type":ops[j]["type"]} for j in consumers[o["outputIndexes"][0]]]})
            op_class[o["name"]]=name
        classes[name].append({"input_tensor":g["tensorName"][tensor],"projections":projections})
    host={int(x["command_id"]):x for x in csv.DictReader((a.profile/"gpu-host.tsv").open(),delimiter="\t")}
    by_class=collections.defaultdict(lambda:collections.defaultdict(float))
    by_projection=collections.defaultdict(lambda:collections.defaultdict(float))
    event_counts=collections.Counter()
    with (a.profile/"gpu-events.tsv").open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            h=host[int(row["command_id"])];name=h["name"];class_=op_class.get(name)
            if class_ is None:continue
            step=int(row["step"]);assert step==int(h["step"]) and int(row["status"])==0
            t=(int(row["end_ns"])-int(row["start_ns"]))/1e6
            by_class[class_][step]+=t
            kind=re.sub(r"/layers\.\d+","/layers.N",name)
            by_projection[kind][step]+=t;event_counts[kind]+=1
    report={"graph_op_count":len(ops),"graph_types":dict(collections.Counter(o["type"] for o in ops)),
            "classes":dict(classes),
            "profile_source":str(a.profile),"profile_class_median_event_ms_per_step":{k:median(x.values()) for k,x in by_class.items()},
            "profile_projection_event_ms_per_step":{k:median(x.values()) for k,x in by_projection.items()},
            "events_per_step_by_projection":{k:event_counts[k]/len(x) for k,x in by_projection.items()},
            "notes":"Graph candidate groups are not verified fusions. Event data comes from previous Selected full-model diagnostic, not predicted savings."}
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    for k,rows in classes.items():
        print(k,len(rows),[x["shape"] for x in rows[0]["projections"]],report["profile_class_median_event_ms_per_step"].get(k))


if __name__=="__main__":main()
