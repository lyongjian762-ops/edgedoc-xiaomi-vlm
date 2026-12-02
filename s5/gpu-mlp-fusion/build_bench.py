"""Reuse the old MNN benchmark with single-row and multi-row layout tests."""
import argparse
from pathlib import Path
import shlex
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","mnn_source","mnn_build","sysroot","output"):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    text=a.source.read_text()
    replacements={
        "#include <cmath>":"#include <cmath>\n#include <cstdlib>",
        "std::vector<float> x(inc),answer(outc);":"""const char* env=std::getenv("EDGEDOC_ROWS");
        const int rows=env?std::stoi(env):1;
        if(rows<=0||rows>268)throw std::runtime_error("rows");
        std::vector<float> x(inc*rows),answer(outc*rows);""",
        'throw std::runtime_error("input file");':'''throw std::runtime_error("input file");
        // Multi-row layout test: start from the real Decode row and vary
        // subsequent elements deterministically; not a captured Prefill input.
        for(int r=1;r<rows;++r)for(int c=0;c<inc;++c)
            x[r*inc+c]=x[c]*(0.5f+0.01f*r)+0.003f*(r%7);''',
        '_Input({1,inc,1,1},NC4HW4)':'_Input({rows,inc,1,1},NC4HW4)',
        'const int repeats=trace?5:30;':'const int repeats=trace?10:30;',
        'for(int i=-5;':'for(int i=-10;',
        'static_cast<size_t>(outc)':'static_cast<size_t>(outc*rows)',
        'data+outc,':'data+outc*rows,',
        'std::copy_n(data,outc,':'std::copy_n(data,outc*rows,',
        '4*outc);':'4*outc*rows);'}
    for old,new in replacements.items():
        assert text.count(old)==1,old
        text=text.replace(old,new)
    src=a.output/"bench.cpp";src.write_text(text)
    cmd=[a.sysroot/"usr/bin/aarch64-linux-gnu-g++-10",f"--sysroot={a.sysroot}","-B/usr/aarch64-linux-gnu/bin/",
         "-std=c++17","-O3","-DNDEBUG",f"-I{a.mnn_source/'include'}",src,
         f"-L{a.mnn_build}","-lMNN","-ldl","-pthread","-o",a.output/"bench"]
    cmd=list(map(str,cmd))
    with (a.output/"build.log").open("w") as f:
        f.write(shlex.join(cmd)+"\n");f.flush();subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":main()
