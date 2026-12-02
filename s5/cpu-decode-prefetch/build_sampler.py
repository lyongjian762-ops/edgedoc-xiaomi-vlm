"""Relink MNN, changing only the pure greedy sampler to scan mapped logits."""
import argparse
import difflib
import json
from pathlib import Path
import shlex
import subprocess

from build_variants import BASELINE_SHA, REVISION, checked_run, sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("build", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    source, build, out = (p.resolve() for p in (args.source, args.build, args.output))
    assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == REVISION
    assert sha(build / "libMNN.so") == BASELINE_SHA
    out.mkdir(parents=True, exist_ok=False)
    relative = "transformers/llm/engine/src/sampler.cpp"
    original = (source / relative).read_text()
    assert original == subprocess.check_output(["git", "-C", str(source), "show", REVISION+":"+relative], text=True)
    anchor = "int Sampler::sample(Express::VARP logits) {\n    Timer _t;\n"
    assert original.count(anchor) == 1
    addition = '''    // EdgeDoc: the original pure greedy pipeline contains only stepSelect.
    // Read the same mapped scores directly; no vocabulary-sized vector copy.
    if (mConfig.type == "greedy" && mConfig.select_type == "greedy" && mPipeline.size() == 1) {
        const float* ptr = logits->readMap<float>();
        const int n = logits->getInfo()->dim.back();
        if (ptr != nullptr && n > 0) {
            const int id = edgedoc::greedy_scan(ptr, n);
            mContext->sample_us += _t.durationInUs();
            return id;
        }
    }
'''
    modified = original.replace('#include "sampler.hpp"\n', '#include "sampler.hpp"\n#include "greedy_scan.hpp"\n', 1).replace(anchor, anchor+addition, 1)
    src = out / "sampler.cpp"; src.write_text(modified)
    (out / "greedy_scan.hpp").write_bytes(Path(__file__).with_name("greedy_scan.hpp").read_bytes())
    (out / "sampler.diff").write_text("".join(difflib.unified_diff(original.splitlines(True), modified.splitlines(True), fromfile="a/"+relative, tofile="b/"+relative)))
    link = shlex.split((build / "CMakeFiles/MNN.dir/link.txt").read_text())
    response = next(v[1:] for v in link if v.startswith("@"))
    objects = shlex.split((build / response).read_text())
    sysroot = next(v for v in link if v.startswith("--sysroot="))
    flags = {}
    for line in (build / "CMakeFiles/llm.dir/flags.make").read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
            key, value = line.split("=", 1); flags[key.strip()] = shlex.split(value)
    obj = out / "sampler.cpp.o"
    checked_run([link[0], sysroot, *flags["CXX_DEFINES"], *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"], "-I"+str((source/relative).parent), "-o", obj, "-c", src], build, out/"build.log")
    key = "CMakeFiles/llm.dir/"+relative+".o"
    assert objects.count(key) == 1
    rsp = out / "objects.rsp"
    rsp.write_text(" ".join(shlex.quote(str(obj) if v==key else v) for v in objects)+"\n")
    cmd = ["@"+str(rsp) if v=="@"+response else str(out/"libMNN.so") if v=="libMNN.so" else v for v in link]
    checked_run(cmd, build, out/"build.log")
    report = {"revision": REVISION, "baseline_sha256": BASELINE_SHA, "candidate_sha256": sha(out/"libMNN.so"), "changed_object": key}
    (out/"manifest.json").write_text(json.dumps(report,indent=2)+"\n"); print(report)


if __name__ == "__main__":
    main()
