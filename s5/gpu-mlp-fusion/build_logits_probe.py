"""Diagnostic only: save logits after the ORIGINAL greedy sampling call."""
import argparse
from pathlib import Path
import shlex
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("replay","mnn","build","sysroot","output"):p.add_argument(k,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    s=a.replay.read_text()
    old="        if (token_trace_enabled_) token_ids_.emplace_back(mContext->gen_seq_len, id);"
    new='''        if (token_trace_enabled_) {
            token_ids_.emplace_back(mContext->gen_seq_len, id);
            const auto* info = logits->getInfo();
            const auto* p = logits->readMap<float>();
            if (!info || !p) throw std::runtime_error("logit diagnostic map");
            const int begin = offset && size ? offset : 0;
            const int count = offset && size ? size : static_cast<int>(info->size);
            if (count != 248320 || begin < 0 || begin + count > static_cast<int>(info->size))
                throw std::runtime_error("unexpected sampled logits shape");
            logit_records_.emplace_back(mContext->gen_seq_len, std::vector<float>(p+begin,p+begin+count));
        }'''
    assert s.count(old)==1;s=s.replace(old,new)
    old="    std::vector<std::pair<int, int>> token_ids_;"
    assert s.count(old)==1;s=s.replace(old,old+"\n    std::vector<std::pair<int, std::vector<float>>> logit_records_;")
    anchor='        if (device_trace_ != nullptr) {\n            device_trace_->save(directory);'
    assert s.count(anchor)==1
    s=s.replace(anchor,'''        for (const auto& row : logit_records_) {
            std::ofstream data(directory / ("logits-step-" + std::to_string(row.first) + ".f32"), std::ios::binary);
            data.exceptions(std::ios::badbit | std::ios::failbit);
            data.write(reinterpret_cast<const char*>(row.second.data()), row.second.size()*sizeof(float));
        }
'''+anchor)
    src=a.output/"replay-logits.cpp";src.write_text(s)
    engine=a.mnn/"transformers/llm/engine"
    cmd=[a.sysroot/"usr/bin/aarch64-linux-gnu-g++-10",f"--sysroot={a.sysroot}","-B/usr/aarch64-linux-gnu/bin/",
        "-std=c++17","-O3","-DNDEBUG","-fno-rtti","-DEDGEDOC_GPU_TRACE_RUNNER",f"-I{a.mnn/'include'}",f"-I{engine/'include'}",
        f"-I{engine/'src'}",f"-I{a.mnn/'3rd_party'}",f"-I{a.mnn/'apps/frameworks/3rd_party/include'}",src,f"-L{a.build}","-lMNN","-ldl","-pthread","-o",a.output/"replay-logits"]
    cmd=list(map(str,cmd))
    with (a.output/"build.log").open("w") as f:
        f.write(shlex.join(cmd)+"\n");f.flush();subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":main()
