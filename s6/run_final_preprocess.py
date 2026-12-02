"""Run the final two independent preprocessing cohorts as one paired ABBA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):h.update(data)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment",type=Path)
    p.add_argument("--rounds",type=int,choices=(1,2),default=2)
    a=p.parse_args();root=a.experiment.resolve();base=root.parent
    old=base/"s6-layout-2026-12-01.WoenlES8"
    bundle=base/"s5-npu-mnn-2026-11-24.eAgvzp"
    vision=base/"s5-emmc-2026-11-23.ZcXVOr/npu"
    sampler=base/"s5-cpu-q4-prefetch-2026-12-01.XsO9wIU4/lib/sampler"
    resample=base/"s5-resample-quality-2026-11-30.9XVNP3w6/resample.cl"
    runner=old/"edgedoc_pipeline_s6"
    assert digest(runner)=="f7f343e29284f10223692af41d04769c077101cd395ba0c7a9881097cf59cfda"
    paths={mode:root/mode for mode in ("baseline","variant")}
    manifests={mode:json.loads((path/"manifest.json").read_text())["samples"] for mode,path in paths.items()}
    def geometry(rows):
        return [(s["id"],[(t["file"],t["original_rect_xywh"],t["overlap_above_analysis_px"]) for t in s["tiles"]]) for s in rows]
    assert geometry(manifests["baseline"])==geometry(manifests["variant"])
    files={mode:[str(paths[mode]/t["file"]) for s in rows for t in s["tiles"]] for mode,rows in manifests.items()}
    pair=[("a-baseline","baseline"),("a-variant","variant")]
    if a.rounds==2:pair += [("b-variant","variant"),("b-baseline","baseline")]
    common=list(map(str,[runner,"pipeline","gpu-aa-cubic",bundle/"model-replay/cpu.json",bundle/"request.json",
                      vision/"xiaomi_vision_rk3588.rknn",resample,"result"]))
    env=os.environ.copy();env["LD_LIBRARY_PATH"]=":".join(map(str,(sampler,bundle,vision/"lib")))
    evidence=[runner,sampler/"libMNN.so",bundle/"model-replay/llm.mnn",bundle/"model-replay/llm.mnn.weight",
              bundle/"model-replay/cpu.json",bundle/"request.json",bundle/"model-replay/tokenizer.mtok",
              vision/"xiaomi_vision_rk3588.rknn",resample,old/"layout-v3",bundle/"run_board.py"]
    config={"order":pair,"command_prefix":common,"cases":files,
            "manifest_hashes":{mode:digest(path/"manifest.json") for mode,path in paths.items()},
            "artifacts_sha256":{str(x):digest(x) for x in evidence},
            "scope":"previous S6 diagnosis/development samples, not an independent locked holdout"}
    (root/"run-config.json").write_text(json.dumps(config,indent=2)+"\n")
    (root/"ldd.txt").write_text(subprocess.check_output(["ldd",str(runner)],env=env,text=True))
    runs=root/"runs";runs.mkdir()
    for name,mode in pair:
        print("RUN",name,len(files[mode]),flush=True)
        cmd=[sys.executable,str(bundle/"run_board.py"),"--timeout","360",str(runs/name)]+common+files[mode]
        code=subprocess.run(cmd,env=env).returncode
        (runs/name/"exit-status.txt").write_text(str(code)+"\n")
        if code not in (0,2):raise SystemExit(code)
        print("DONE",name,flush=True)


if __name__=="__main__":main()
