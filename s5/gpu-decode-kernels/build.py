"""Patch native MNN GEMV OpenCL source in a separate relink, including cache MD5."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

REVISION="d407447ed56c4121a11ccbd266dc184ca1ead0c2"
ORIGINAL_SHA="9e1b0e5d97691489e671dcf1f2e9f28d00b815f0815f0538a604357db86e95fa"
PROFILE_SHA="e16b42d2276c86e04bbacb7a9a4717dbe0a12bb3e846b5212cafa4347dcbb932"
CLDIR="source/backend/opencl/execution/cl"
RUNTIME="source/backend/opencl/core/runtime/OpenCLRuntime.cpp"
UTILS="source/backend/opencl/core/OpenCLRunningUtils.cpp"


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write_diff(p,a,b,name):
    p.write_text("".join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile="a/"+name,tofile="b/"+name)))


def run(cmd,cwd,log):
    with log.open("a",encoding="utf8") as f:
        f.write(shlex.join(map(str,cmd))+"\n");f.flush();subprocess.run(list(map(str,cmd)),cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True)


# OpenCL shuffle2 accepts a vector mask, so high/low nibbles are interleaved
# in the exact original channel order. Conversion is the original FLOAT type.
VEC_MACRO=r'''#if QUANT_BIT == 4 && !defined(COMPUTE_BATCH)
#define UCHAR4_TO_CHAR8(b, scale, offset) \
    wei = CONVERT_FLOAT8(shuffle2((uchar4)((b) >> (uchar4)4), (uchar4)((b) & (uchar4)15), (uchar8)(0,4,1,5,2,6,3,7))); \
    wei = wei * scale + offset;
#else
'''

# Alternative compute order. One lane handles 16 consecutive K inputs that
# never cross a 64-element quantization block. Packed weight format unchanged.
# Intermediate dot/qsum FP32 deliberately avoids half overflow. Original
# COMPUTE_FLOAT8 reduction/output remains. Only non-batched Q4/64 aligned GEMV.
GROUP=r'''#if QUANT_BIT == 4 && !defined(COMPUTE_BATCH) && INPUT_CHANNEL_LEAVES_NUM == 0
    if (blockDim == 64 && srcChannel % 64 == 0) {
        float8 accumulated = 0;
        for (int chunk = lid; chunk < srcChannel / 16; chunk += WGS) {
            int j0 = chunk * 4;
            int block = chunk / 4;
            COMPUTE_FLOAT8 scale, offset;
            #ifdef ASYMMETRIC
            COMPUTE_FLOAT16 so = CONVERT_COMPUTE_FLOAT16(convert_float16(vload16(0, dequantScaleOffset + oc8 * 2 + block * dstChannelC4 * 8)) / coef);
            scale = so.s02468ace;
            offset = so.s13579bdf;
            #else
            scale = CONVERT_COMPUTE_FLOAT8(convert_float8(vload8(0, dequantScaleOffset + oc8 + block * dstChannelC4 * 4)) / coef);
            offset = (COMPUTE_FLOAT8)(-8) * scale;
            #endif
            float8 dotq = 0;
            float xsum = 0;
            for (int t = 0; t < 4; ++t) {
                int j = j0 + t;
                #ifdef USE_IMAGE1D_INPUT
                float4 x = convert_float4(RI_F(input, j));
                #else
                float4 x = convert_float4(vload4(j, input));
                #endif
                #ifdef USE_IMAGE
                uchar16 w = as_uchar16(read_imagei(weight, SAMPLER, (int2)(j, oc)));
                #else
                uchar16 w = vload16(j, weight + weight_offset);
                #endif
                #define EDGEDOC_NIBBLE(v) convert_float8(shuffle2((uchar4)((v) >> (uchar4)4), (uchar4)((v) & (uchar4)15), (uchar8)(0,4,1,5,2,6,3,7)))
                dotq = mad((float8)x.s0, EDGEDOC_NIBBLE(w.s0123), dotq);
                dotq = mad((float8)x.s1, EDGEDOC_NIBBLE(w.s4567), dotq);
                dotq = mad((float8)x.s2, EDGEDOC_NIBBLE(w.s89ab), dotq);
                dotq = mad((float8)x.s3, EDGEDOC_NIBBLE(w.scdef), dotq);
                #undef EDGEDOC_NIBBLE
                xsum += x.s0 + x.s1 + x.s2 + x.s3;
            }
            accumulated += dotq * convert_float8(scale) + (float8)xsum * convert_float8(offset);
        }
        out0 = CONVERT_COMPUTE_FLOAT8(accumulated);
    } else
#endif
'''


def modified(text,variant):
    if variant=="vector":
        start=text.index("#define UCHAR4_TO_CHAR8(");end=text.index("\n// 2bit unpack",start)
        return text[:start]+VEC_MACRO+text[start:end]+"#endif\n"+text[end:]
    if variant=="group":
        # Only the WGS>=8 implementation (one group reduces over K). The `else`
        # binds to the original loop, so all unsupported configurations fall back.
        start=text.index("#if WGS >= 8")
        anchor="    for(int j = lid; j < loop; j+=WGS){"
        pos=text.index(anchor,start)
        return text[:pos]+GROUP+text[pos:]
    raise ValueError(variant)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("source","build","output"):ap.add_argument(n,type=Path)
    ap.add_argument("--variants",nargs="+",choices=("vector","group"),default=["vector","group"])
    ap.add_argument("--profile",action="store_true",help="use the separately validated instrumented MNN build, never for normal speed baselines")
    ap.add_argument("--kernel-only",action="store_true",help="diagnostic isolated-cache relink: do not replace runtime/cache-map objects")
    args=ap.parse_args();source,build,out=(p.resolve() for p in (args.source,args.build,args.output))
    assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==REVISION
    expected_sha=PROFILE_SHA if args.profile else ORIGINAL_SHA
    assert sha(build/"libMNN.so")==expected_sha
    out.mkdir(parents=True,exist_ok=False)
    link=shlex.split((build/"CMakeFiles/MNN.dir/link.txt").read_text()); rsp=next(v[1:] for v in link if v.startswith("@")); objects=shlex.split((build/rsp).read_text())
    sysroot=next(v for v in link if v.startswith("--sysroot="))
    group="source/backend/opencl/CMakeFiles/MNN_CL.dir"
    flags={}
    for l in (build/group/"flags.make").read_text().splitlines():
        if l.startswith(("CXX_DEFINES =","CXX_INCLUDES =","CXX_FLAGS =")):
            key,value=l.split("=",1);flags[key.strip()]=shlex.split(value)
    kernel=source/CLDIR/"gemv_conv1x1_buf.cl";original=kernel.read_text();assert original==subprocess.check_output(["git","-C",str(source),"show",REVISION+":"+str(kernel.relative_to(source))],text=True)
    base_header=(source/CLDIR/"opencl_source_map.hpp").read_text();report={"revision":REVISION,"original_sha256":expected_sha,"profile_build":args.profile,"isolated_cache_required":args.kernel_only,"variants":{}}
    # Control: exact original objects + link command; only output changes.
    c=out/"relink";c.mkdir();run([str(c/"libMNN.so") if v=="libMNN.so" else v for v in link],build,c/"build.log")
    assert sha(c/"libMNN.so")==expected_sha
    for variant in args.variants:
        t=out/variant;t.mkdir();log=t/"build.log";cl=t/"gemv_conv1x1_buf.cl";new=modified(original,variant);cl.write_text(new)
        write_diff(t/"kernel.diff",original,new,str(kernel.relative_to(source)))
        run(["python3",str(source/CLDIR/"opencl_codegen.py"),str(t)],t,log)
        one_header=(t/"opencl_source_map.hpp").read_text()
        digest=re.search(r'\{"gemv_conv1x1_buf", "([0-9a-f]{32})"\}',one_header)[1] if re.search(r'\{"gemv_conv1x1_buf", "([0-9a-f]{32})"\}',one_header) else re.search(r'"gemv_conv1x1_buf"\s*,\s*"([0-9a-f]{32})"',one_header)[1]
        old=re.search(r'("gemv_conv1x1_buf"\s*,\s*")([0-9a-f]{32})(")',base_header);assert old and old[2]!=digest
        header=base_header[:old.start(2)]+digest+base_header[old.end(2):];(t/"opencl_source_map.hpp").write_text(header)
        write_diff(t/"cache-md5.diff",base_header,header,CLDIR+"/opencl_source_map.hpp")
        replacements={}
        for original_path in ((CLDIR+"/gemv_conv1x1_buf_mnn_cl.cpp",) if args.kernel_only else (CLDIR+"/gemv_conv1x1_buf_mnn_cl.cpp",RUNTIME,UTILS)):
            src=t/Path(original_path).name
            if original_path in (RUNTIME,UTILS):
                text=(source/original_path).read_text();inc='#include "backend/opencl/execution/cl/opencl_source_map.hpp"';assert text.count(inc)==1
                src.write_text(text.replace(inc,'#include "opencl_source_map.hpp"'))
            obj=t/(src.name+".o");run([link[0],sysroot,*flags["CXX_DEFINES"],*flags["CXX_INCLUDES"],*flags["CXX_FLAGS"],"-I"+str((source/original_path).parent),"-I"+str(t),"-o",obj,"-c",src],build,log)
            rel=original_path.split("source/backend/opencl/",1)[1];key=group+"/"+rel+".o";assert objects.count(key)==1,key;replacements[key]=str(obj)
        custom_rsp=t/"objects.rsp";custom_rsp.write_text(" ".join(shlex.quote(replacements.get(o,o)) for o in objects)+"\n")
        run(["@"+str(custom_rsp) if v=="@"+rsp else str(t/"libMNN.so") if v=="libMNN.so" else v for v in link],build,log)
        report["variants"][variant]={"sha256":sha(t/"libMNN.so"),"kernel_md5":digest,"original_kernel_md5":old[2],"objects":list(replacements)}
        print(variant,report["variants"][variant],flush=True)
    (out/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
