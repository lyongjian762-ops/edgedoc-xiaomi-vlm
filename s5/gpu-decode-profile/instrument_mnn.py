"""Instrument an isolated MNN 3.6.1 worktree; never patch the production checkout."""

import argparse
from pathlib import Path
import shutil
import subprocess

PIN = "d407447ed56c4121a11ccbd266dc184ca1ead0c2"


def replace_exact(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"unexpected match count {text.count(old)}, expected {count}: {old[:90]!r}")
    return text.replace(old, new)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worktree", type=Path)
    args = p.parse_args()
    root = args.worktree.resolve()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if rev != PIN or subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip():
        raise ValueError("expected a clean, pinned, dedicated MNN worktree")
    runtime = root / "source/backend/opencl/core/runtime"
    here = Path(__file__).resolve().parent
    shutil.copyfile(here / "trace_state.hpp", runtime / "EdgeDocTrace.hpp")
    shutil.copyfile(here / "trace_state.cpp", runtime / "EdgeDocTrace.cpp")
    f = runtime / "OpenCLRuntime.hpp"
    text = f.read_text()
    text = replace_exact(text, '#include "core/Macro.h"', '#include "core/Macro.h"\n#include "EdgeDocTrace.hpp"')
    text = replace_exact(text, '        return mEvents.push_back(data);',
                         '        mTraceTags.push_back(edgedoc_event_tag());\n        return mEvents.push_back(data);')
    text = replace_exact(text, '        mEvents.clear();', '        mEvents.clear();\n        mTraceTags.clear();')
    text = replace_exact(text, '    std::vector<std::pair<std::string, cl::Event>> mEvents;',
                         '    std::vector<std::pair<std::string, cl::Event>> mEvents;\n    std::vector<EdgeDocEventTag> mTraceTags;')
    f.write_text(text)

    f = runtime / "OpenCLRuntime.cpp"
    text = f.read_text()
    text = replace_exact(text, '#include <utility>', '#include <utility>\n#include <unordered_map>')
    text = replace_exact(text, 'namespace MNN {\n\nextern const std::map', '''namespace MNN {

// Record the name MNN uses to create each kernel. The Linux OpenCL wrapper
// does not export clGetKernelInfo, so querying it at inference time fails.
static thread_local std::unordered_map<cl_kernel, std::string> edgedoc_kernel_names;
std::string edgedoc_kernel_name(cl_kernel kernel) {
    const auto it = edgedoc_kernel_names.find(kernel);
    return it == edgedoc_kernel_names.end() ? "unknown_kernel" : it->second;
}

extern const std::map''')
    text = replace_exact(text, 'std::shared_ptr<KernelWrap> kw(new KernelWrap(kernel, &kiter->second));',
                         'std::shared_ptr<KernelWrap> kw(new KernelWrap(kernel, &kiter->second));\n    edgedoc_kernel_names[kw->get()()] = kernelName;')
    text = replace_exact(text, 'std::shared_ptr<KernelWrap> kw(new KernelWrap(kernel, nullptr));',
                         'std::shared_ptr<KernelWrap> kw(new KernelWrap(kernel, nullptr));\n    edgedoc_kernel_names[kw->get()()] = kernelName;')
    a = text.index('void OpenCLRuntime::printEventTime(){')
    b = text.index('\n} // namespace MNN', a)
    text = text[:a] + '''void OpenCLRuntime::printEventTime(){
#ifdef ENABLE_OPENCL_TIME_PROFILER
    // Drain at the existing profiler's pipeline/copy boundary, never finish per enqueue.
    MNN_ASSERT(mEvents.size() == mTraceTags.size());
    for (size_t i = 0; i < mEvents.size(); ++i) {
        auto& event = mEvents[i].second;
        cl_int status = event.wait();
        cl_int err = CL_SUCCESS;
        auto read_status = [&](cl_int code) { if (status == CL_SUCCESS && code != CL_SUCCESS) status = code; };
        const auto start = event.getProfilingInfo<CL_PROFILING_COMMAND_START>(&err); read_status(err);
        const auto end = event.getProfilingInfo<CL_PROFILING_COMMAND_END>(&err); read_status(err);
        if (status == CL_SUCCESS && end >= start) mKernelTime += static_cast<unsigned int>((end - start) / 1000);
        if (mTraceTags[i].step > 0) {
            const auto queued = event.getProfilingInfo<CL_PROFILING_COMMAND_QUEUED>(&err); read_status(err);
            const auto submit = event.getProfilingInfo<CL_PROFILING_COMMAND_SUBMIT>(&err); read_status(err);
            const auto queue = event.getInfo<CL_EVENT_COMMAND_QUEUE>(&err); read_status(err);
            edgedoc_event_record(mTraceTags[i], mEvents[i].first, reinterpret_cast<uintptr_t>(queue()),
                                 queued, submit, start, end, status);
        }
    }
    mEvents.clear();
    mTraceTags.clear();
#endif
}''' + text[b:]
    f.write_text(text)

    f = root / "source/core/Pipeline.cpp"
    text = f.read_text()
    text = replace_exact(text, '#include "MNN_generated.h"',
                         '#include "MNN_generated.h"\n#include "backend/opencl/core/runtime/EdgeDocTrace.hpp"')
    a = text.index('ErrorCode Pipeline::execute() {')
    text = text[:a] + '''// Preserve graph execution; attach the model operator to any enqueued GPU events.
static ErrorCode edgedocTraceExecute(const Op* op, Command& cmd, int index) {
    edgedoc_op_begin(op->name() ? op->name()->c_str() : "", EnumNameOpType(op->type()),
                     EnumNameOpType(cmd.op->type()), index, cmd.execution->backend()->type());
    const auto code = cmd.execution->onExecute(cmd.workInputs, cmd.workOutputs);
    edgedoc_op_end();
    return code;
}
''' + text[a:]
    text = replace_exact(text, 'auto code = cmd.execution->onExecute(cmd.workInputs, cmd.workOutputs);\n            if',
                         'auto code = edgedocTraceExecute(info.op, cmd, cmdIndex);\n            if')
    text = replace_exact(text, 'auto code = cmd.execution->onExecute(cmd.workInputs, cmd.workOutputs);\n                if',
                         'auto code = edgedocTraceExecute(info.op, cmd, cmdIndex);\n                if', 2)
    f.write_text(text)

    # Resolve actual kernel function names for Q4 linear projections; other event labels
    # are MNN's existing descriptive labels (not necessarily the OpenCL entry point).
    f = root / "source/backend/opencl/execution/buffer/ConvBufLowMemoryExecution.cpp"
    text = f.read_text()
    text = replace_exact(text, 'namespace MNN {', 'namespace MNN {\nstd::string edgedoc_kernel_name(cl_kernel kernel);')
    text = replace_exact(text, 'runtime->pushEvent({EnumNameOpType(mOpType) + std::to_string(idx++), event});',
                         'runtime->pushEvent({edgedoc_kernel_name(unit.kernel->get()()) + ":" + std::to_string(idx++), event});', 3)
    f.write_text(text)
    print(f"Instrumented pinned worktree: {root}")


if __name__ == "__main__":
    main()
