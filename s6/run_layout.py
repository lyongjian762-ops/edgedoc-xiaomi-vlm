"""Run the existing verified CPU language pipeline on S6 crop variants."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("existing_root",type=Path);p.add_argument("experiment",type=Path)
    p.add_argument("crop_dir",choices=("crops","crops-v2","crops-v3"))
    p.add_argument("--retry",action="store_true",help="Use isolated empty-EOG runner; keep failed adaptive run")
    a=p.parse_args()
    root=a.experiment.resolve();base=a.existing_root.resolve()
    bundle=base/"s5-npu-mnn-2026-11-24.eAgvzp";vision=base/"s5-emmc-2026-11-23.ZcXVOr/npu"
    r17=base/"s5-resample-quality-2026-11-30.9XVNP3w6"
    runner=root/"edgedoc_pipeline_s6" if a.retry else base/"s5-holdout-cpu-gpu-2026-12-01.I5ckFdWD/edgedoc_pipeline"
    cpu=base/"s5-cpu-q4-prefetch-2026-12-01.XsO9wIU4/lib/sampler"
    env=os.environ.copy();env["LD_LIBRARY_PATH"]=":".join(map(str,(cpu,bundle,vision/"lib")))
    (root/("ldd-retry.txt" if a.retry else "ldd.txt")).write_text(subprocess.check_output(["ldd",str(runner)],env=env,text=True))
    crops=root/a.crop_dir;samples=json.loads((crops/"manifest.json").read_text())["samples"]
    notice=next(s for s in samples if s["id"]=="notice")
    docs=[s for s in samples if s["id"]!="notice"]
    assert len(docs)==5
    cases={"notice-smoke":[notice["crop"]["file"]],
           "crop-only":[s["crop"]["file"] for s in docs],
           "adaptive":[t["file"] for s in docs for t in s["tiles"]]}
    runs=root/"runs"
    if a.retry:
        failed="omni-zh-double-holdout--tile-3.png"
        assert failed in cases["adaptive"]
        cases={"blank-pilot":[failed],"adaptive-v2":cases["adaptive"]}
    else:runs.mkdir(exist_ok=False)
    (root/("retry-config.json" if a.retry else "run-config.json")).write_text(json.dumps({"crop_dir":a.crop_dir,"cases":cases},indent=2)+"\n")
    for mode,images in cases.items():
        print("RUN",mode,len(images),flush=True)
        cmd=["python3",str(bundle/"run_board.py"),"--timeout","420",str(runs/mode),
            str(runner),"pipeline","gpu-aa-cubic",str(bundle/"model-replay/cpu.json"),
            str(bundle/"request.json"),str(vision/"xiaomi_vision_rk3588.rknn"),
            str(r17/"resample.cl"),"result"]+[str(crops/im) for im in images]
        code=subprocess.run(cmd,env=env).returncode
        (runs/mode/"exit-status.txt").write_text(str(code)+"\n")
        if code not in (0,2):raise SystemExit(code)
        print("DONE",mode,flush=True)


if __name__=="__main__":main()
