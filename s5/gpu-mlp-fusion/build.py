"""Build isolated native MNN Release library with fused projection + Extra SiLU."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.dont_write_bytecode=True
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"gpu-decode-memory"))
from build_candidates import previous, insert, selected_patch

CLDIR=previous.CLDIR
SHAPE="source/shape/SizeComputer.cpp"
FUSE="source/backend/opencl/execution/buffer/FuseBufExecution.cpp"
GROUP="source/backend/opencl/CMakeFiles/MNN_CL.dir"

# Exact MNN NC4HW4 layout C4-major, all N rows in the same channel block.
# Gate (first half) and Up (second half) therefore occupy contiguous halves.
CL=r'''
// EdgeDoc: read Gate and Up directly, without two Slice/Raster outputs.
__kernel void edgedoc_gateup_silu(__private int global_dim0, __private int global_dim1,
                                 __global const INPUT_TYPE* input,
                                 __global OUTPUT_TYPE* output) {
    int i = get_global_id(0), y = get_global_id(1);
    if (i >= global_dim0 || y >= global_dim1) return;
    float4 gate = convert_float4(vload4(i, input));
    float4 up = convert_float4(vload4(i + global_dim0, input));
    float4 out = up * (gate * native_recip((float4)1 + native_exp(-gate)));
    vstore4(CONVERT_OUTPUT4(out), i, output);
}
'''

SHAPE_BRANCH=r'''
        // EdgeDoc-only shape rule: no changes to ordinary Extra or BinaryOp.
        if (op->type() == OpType_Extra && op->main_as_Extra() &&
            op->main_as_Extra()->type() &&
            op->main_as_Extra()->type()->str() == "EdgedocGateUpSilu") {
            if (inputs.size() != 1 || outputs.size() != 1) return false;
            auto in = inputs[0], out = outputs[0];
            if (in->dimensions() != 4 || in->length(0) <= 0 ||
                in->length(1) != 7168 || in->length(2) != 1 || in->length(3) != 1 ||
                TensorUtils::getDescribe(in)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
                in->getType().code != halide_type_float) return false;
            TensorUtils::copyShape(in, out, true);
            out->buffer().type = in->buffer().type;
            out->setLength(1, 3584);
            return true;
        }
'''

FUSE_CLASS=r'''
class EdgedocGateUpSiluExecution : public CommonExecution {
public:
    EdgedocGateUpSiluExecution(const MNN::Op* op, Backend* backend) : CommonExecution(backend, op) {}
    ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (inputs.size() != 1 || outputs.size() != 1) return NOT_SUPPORT;
        auto in = inputs[0], out = outputs[0];
        auto a = tensorShapeFormat(in), b = tensorShapeFormat(out);
        if (a.size() != 4 || b.size() != 4 || a[0] != b[0] || a[0] <= 0 ||
            a[1] != 1 || a[2] != 1 || b[1] != 1 || b[2] != 1 ||
            a[3] != 7168 || b[3] != 3584 ||
            TensorUtils::getDescribe(in)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
            TensorUtils::getDescribe(out)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
            TensorUtils::getTensorChannelPack(in) != 4 || TensorUtils::getTensorChannelPack(out) != 4)
            return NOT_SUPPORT;
        auto cl = static_cast<OpenCLBackend*>(backend());
        auto runtime = cl->getOpenCLRuntime();
        mUnits.resize(1);
        auto& unit = mUnits[0];
        std::set<std::string> options = {"-DOPERATOR=in0*(in1*native_recip((float4)1+native_exp(-in1)))"};
        unit.kernel = runtime->buildKernel("binary_buf", "edgedoc_gateup_silu", options,
                                           cl->getPrecision(), in, out);
        OPENCL_CHECK_KERNEL(unit.kernel);
        std::vector<uint32_t> gws = {static_cast<uint32_t>(a[0] * 3584 / 4), 1};
        cl_int ret = CL_SUCCESS;
        ret |= unit.kernel->get().setArg(0, static_cast<int>(gws[0]));
        ret |= unit.kernel->get().setArg(1, static_cast<int>(gws[1]));
        ret |= unit.kernel->get().setArg(2, openCLBuffer(in));
        ret |= unit.kernel->get().setArg(3, openCLBuffer(out));
        if (ret != CL_SUCCESS) return NOT_SUPPORT;
        uint32_t maxWGS = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(unit.kernel));
        auto lws = localWS2DDefault(gws, maxWGS, runtime, "edgedoc_gateup_silu",
                                    unit.kernel, cl->getCLTuneLevel(), "binary_buf").first;
        cl->recordKernel2d(unit.kernel, gws, lws);
        unit.globalWorkSize = {gws[0],gws[1]};
        unit.localWorkSize = {lws[0],lws[1]};
        return NO_ERROR;
    }
};
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","build","selection","output"):p.add_argument(n,type=Path)
    p.add_argument("--profile",action="store_true");a=p.parse_args()
    source,build,out=(x.resolve() for x in (a.source,a.build,a.output))
    assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==previous.REVISION
    expected=previous.PROFILE_SHA if a.profile else previous.ORIGINAL_SHA
    assert previous.sha(build/"libMNN.so")==expected
    out.mkdir(parents=True,exist_ok=False)
    log=out/"build.log"
    link=shlex.split((build/"CMakeFiles/MNN.dir/link.txt").read_text());rsp=next(x[1:] for x in link if x.startswith("@"))
    objects=shlex.split((build/rsp).read_text());sysroot=next(x for x in link if x.startswith("--sysroot="))
    # Reproduce original link as a control, and keep it outside candidate.
    previous.run([str(out/"control-libMNN.so") if x=="libMNN.so" else x for x in link],build,log)
    assert previous.sha(out/"control-libMNN.so")==expected
    selected=json.loads(a.selection.read_text())["selection"]
    assert [ [1024,3584], "stripe16" ] in selected
    selected.append([[1024,7168],"stripe16"])
    gemv=source/CLDIR/"gemv_conv1x1_buf.cl";binary=source/CLDIR/"binary_buf.cl"
    edits={str(gemv.relative_to(source)):insert(gemv.read_text(),selected_patch(selected)),
           str(binary.relative_to(source)):binary.read_text()+CL}
    for path,new in edits.items():
        dst=out/Path(path).name;dst.write_text(new)
        previous.write_diff(out/(dst.name+".diff"),(source/path).read_text(),new,path)
    previous.run(["python3",str(source/CLDIR/"opencl_codegen.py"),str(out)],out,log)
    codegen=(out/"opencl_source_map.hpp").read_text()
    original_header=(source/CLDIR/"opencl_source_map.hpp").read_text();header=original_header
    hashes={}
    for program in ("gemv_conv1x1_buf","binary_buf"):
        new=re.search(r'"'+program+r'"\s*,\s*"([0-9a-f]{32})"',codegen)[1]
        m=re.search(r'("'+program+r'"\s*,\s*")([0-9a-f]{32})(")',header);assert m and m[2]!=new
        hashes[program]={"old":m[2],"new":new};header=header[:m.start(2)]+new+header[m.end(2):]
    (out/"opencl_source_map.hpp").write_text(header)
    previous.write_diff(out/"cache-md5.diff",original_header,header,CLDIR+"/opencl_source_map.hpp")
    for path in (previous.RUNTIME,previous.UTILS):
        original=(source/path).read_text()
        inc='#include "backend/opencl/execution/cl/opencl_source_map.hpp"'
        assert original.count(inc)==1
        (out/Path(path).name).write_text(original.replace(inc,'#include "opencl_source_map.hpp"'))
    shape=(source/SHAPE).read_text();anchor="    if (nullptr != op) {"
    pos=shape.index(anchor,shape.index("bool SizeComputer::computeOutputSize"))+len(anchor)
    changed=shape[:pos]+SHAPE_BRANCH+shape[pos:]
    (out/"SizeComputer.cpp").write_text(changed);previous.write_diff(out/"shape.diff",shape,changed,SHAPE)
    fuse=(source/FUSE).read_text();anchor="class FuseBufCreator"
    changed=fuse.replace(anchor,FUSE_CLASS+"\n"+anchor,1)
    anchor="        auto param = op->main_as_Extra();"
    assert changed.count(anchor)==1
    changed=changed.replace(anchor,anchor+'\n        if(param && param->type() && param->type()->str() == "EdgedocGateUpSilu")\n            OPENCL_CREATOR_CHECK(new EdgedocGateUpSiluExecution(op, backend));')
    (out/"FuseBufExecution.cpp").write_text(changed);previous.write_diff(out/"creator.diff",fuse,changed,FUSE)
    paths=[CLDIR+"/gemv_conv1x1_buf_mnn_cl.cpp",CLDIR+"/binary_buf_mnn_cl.cpp",previous.RUNTIME,previous.UTILS,FUSE,SHAPE]
    replacements={}
    for path in paths:
        group="CMakeFiles/MNNTransform.dir" if path==SHAPE else GROUP
        rel=path if path==SHAPE else path.split("source/backend/opencl/",1)[1]
        key=group+"/"+rel+".o";assert objects.count(key)==1,key
        flags={}
        for line in (build/group/"flags.make").read_text().splitlines():
            if line.startswith(("CXX_DEFINES =","CXX_INCLUDES =","CXX_FLAGS =")):
                k,v=line.split("=",1);flags[k.strip()]=shlex.split(v)
        src=out/Path(path).name;obj=out/(src.name+".o")
        previous.run([link[0],sysroot,*flags["CXX_DEFINES"],*flags["CXX_INCLUDES"],*flags["CXX_FLAGS"],
                      "-I"+str((source/path).parent),"-I"+str(out),"-o",obj,"-c",src],build,log)
        replacements[key]=str(obj)
    new_rsp=out/"objects.rsp";new_rsp.write_text(" ".join(shlex.quote(replacements.get(x,x)) for x in objects)+"\n")
    previous.run(["@"+str(new_rsp) if x=="@"+rsp else str(out/"libMNN.so") if x=="libMNN.so" else x for x in link],build,log)
    (out/"manifest.json").write_text(json.dumps({"revision":previous.REVISION,"profile":a.profile,
        "original_sha256":expected,"candidate_sha256":previous.sha(out/"libMNN.so"),"program_md5":hashes,
        "selection":selected,"replaced_objects":list(replacements)},indent=2)+"\n")
    print((out/"manifest.json").read_text())


if __name__=="__main__":main()
