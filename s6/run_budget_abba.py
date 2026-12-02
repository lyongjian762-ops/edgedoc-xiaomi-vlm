"""Board-side paired experiment. Only crop planning differs; reuse the S6 runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("previous", type=Path, help="S6 v3 board experiment")
    p.add_argument("--rounds", type=int, choices=(1, 2), default=2)
    p.add_argument("--candidate", choices=("v4", "v5"), default="v4")
    p.add_argument("--pilot-only",action="store_true",help="Run candidate once, not an ABBA comparison")
    a = p.parse_args()
    root, previous = a.experiment.resolve(), a.previous.resolve()
    base = root.parent
    bundle = base / "s5-npu-mnn-2026-11-24.eAgvzp"
    vision = base / "s5-emmc-2026-11-23.ZcXVOr/npu"
    sampler = base / "s5-cpu-q4-prefetch-2026-12-01.XsO9wIU4/lib/sampler"
    resample = base / "s5-resample-quality-2026-11-30.9XVNP3w6/resample.cl"
    runner = previous / "edgedoc_pipeline_s6"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(map(str, (sampler, bundle, vision / "lib")))
    assert digest(runner) == "f7f343e29284f10223692af41d04769c077101cd395ba0c7a9881097cf59cfda"
    variant=a.candidate
    paths = {"v3": previous / "crops-v3", variant: root / ("crops-"+variant)}
    inputs = {}
    ids = {}
    for mode, directory in paths.items():
        manifest = json.loads((directory / "manifest.json").read_text())
        samples = [s for s in manifest["samples"] if s["id"] != "notice"]
        ids[mode] = [s["id"] for s in samples]
        inputs[mode] = [directory / t["file"] for s in samples for t in s["tiles"]]
    assert ids["v3"] == ids[variant] and len(ids["v3"]) == 5
    plan = [("a-v3", "v3"), ("a-"+variant, variant)]
    if a.rounds == 2:
        plan += [("b-"+variant, variant), ("b-v3", "v3")]
    if a.pilot_only:plan=[("pilot-"+variant,variant)]
    common = [runner, "pipeline", "gpu-aa-cubic", bundle / "model-replay/cpu.json",
              bundle / "request.json", vision / "xiaomi_vision_rk3588.rknn", resample, "result"]
    config = {"order": plan, "ids": ids, "command_prefix": list(map(str, common)),
              "cases": {k: [str(x) for x in v] for k, v in inputs.items()},
              "manifest_hashes": {k: digest(v / "manifest.json") for k, v in paths.items()},
              "runner_hash": digest(runner), "scope": "diagnostic set reused from S6, not a new holdout"}
    (root / "run-config.json").write_text(json.dumps(config, indent=2) + "\n")
    (root / "ldd.txt").write_text(subprocess.check_output(["ldd", str(runner)], env=env, text=True))
    runs = root / "runs"
    runs.mkdir()
    for label, mode in plan:
        print("RUN", label, len(inputs[mode]), flush=True)
        cmd = [sys.executable, str(bundle / "run_board.py"), "--timeout", "300", str(runs / label)]
        cmd += list(map(str, common + inputs[mode]))
        code = subprocess.run(cmd, env=env).returncode
        (runs / label / "exit-status.txt").write_text(str(code) + "\n")
        if code not in (0, 2):
            raise SystemExit(code)
        print("DONE", label, flush=True)


if __name__ == "__main__":
    main()
