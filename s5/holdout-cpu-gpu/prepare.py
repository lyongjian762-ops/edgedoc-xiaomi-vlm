"""Prepare an unchanged, annotated 5-page held-out test and isolated runner."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil

ORDER=("cord-024-holdout","omni-en-single-holdout","omni-zh-single-holdout",
       "cord-070-holdout","omni-zh-double-holdout")


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    dataset=a.project/"data/ocr-eval-mini"
    old=json.loads((dataset/"manifest.json").read_text())
    rows={s["id"]:s for s in old["samples"] if s["split"]=="holdout"}
    assert set(rows)==set(ORDER)
    inputs=a.out/"inputs";inputs.mkdir();refs=a.out/"references";refs.mkdir()
    report={"selection":"all five previously designated holdout pages; no tuning or calibration; raw images unchanged",
            "sources":old["sources"],"samples":[]}
    for i,id in enumerate(ORDER,1):
        s=rows[id];img=dataset/s["image"];assert sha(img)==s["sha256"]
        new=inputs/f"{id}.jpg";shutil.copyfile(img,new)
        ref=refs/id;ref.mkdir()
        for field in ("reference","annotation","key_fields"):
            if field in s:
                src=dataset/s[field];shutil.copyfile(src,ref/src.name)
        report["samples"].append({**s,"order":i,"test_image":f"inputs/{new.name}","reference_folder":f"references/{id}",
                                   "test_image_sha256":sha(new)})
    (a.out/"manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    # The only functional change in R17 is allowing its already available MNN
    # runtime to select CPU or OpenCL. Same producer, state reset, buffers and timers.
    src=a.project/"s5/hetero-pipeline/main.cpp";before=src.read_text()
    after=before.replace('config->backend_type() != "cpu" || config->reuse_kv()',
                         '(config->backend_type() != "cpu" && config->backend_type() != "opencl") || config->reuse_kv()')
    after=after.replace("expected the verified CPU-only MNN language config","expected CPU or OpenCL MNN language config")
    after=after.replace('ResidentLanguage language(std::make_shared<LlmConfig>(argv[3]), request);',
                        'auto language_config = std::make_shared<LlmConfig>(argv[3]);\n        ResidentLanguage language(language_config, request);')
    after=after.replace('init["language_load_ms"] = language_load_ms;',
                        'init["language_backend"] = language_config->backend_type();\n            init["language_load_ms"] = language_load_ms;')
    assert after!=before and 'language_backend' in after and 'CPU-only MNN' not in after
    (a.out/"main.cpp").write_text(after)
    (a.out/"runner.diff").write_text("".join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile="R17/main.cpp",tofile="holdout/main.cpp")))
    print("Prepared",len(report["samples"]),"pages",flush=True)


if __name__=="__main__":main()
