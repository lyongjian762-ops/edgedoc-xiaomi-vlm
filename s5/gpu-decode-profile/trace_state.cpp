#include "EdgeDocTrace.hpp"

#include <chrono>
#include <fstream>
#include <vector>

namespace MNN {
namespace {
using Clock = std::chrono::steady_clock;
struct CommandRow {
    uint64_t id;
    int step, index, backend;
    std::string name, graph_type, command_type;
    uint64_t host_ns;
};
struct EventRow {
    EdgeDocEventTag tag;
    std::string label;
    uint64_t queue, queued, submitted, start, end;
    int status;
};
// MNN executes this pipeline and submits GPU work on the inference thread.
// Unattributed events are explicitly retained with command_id=0.
struct TraceState {
    int step = 0;
    uint64_t active = 0;
    Clock::time_point start;
    std::vector<CommandRow> commands;
    std::vector<EventRow> events;
};
thread_local TraceState trace;

std::string clean(const char* value) {
    std::string result = value ? value : "";
    for (auto& c : result) if (c == '\t' || c == '\r' || c == '\n') c = ' ';
    return result;
}
} // namespace

extern "C" void edgedoc_trace_step(int step) {
    trace.step = step;
    trace.active = 0;
}

void edgedoc_op_begin(const char* name, const char* graph_type, const char* command_type,
                      int command_index, int backend) {
    if (trace.step <= 0) return;
    trace.active = trace.commands.size() + 1;
    trace.commands.push_back({trace.active, trace.step, command_index, backend,
                              clean(name), clean(graph_type), clean(command_type), 0});
    trace.start = Clock::now();
}

void edgedoc_op_end() {
    if (!trace.active) return;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - trace.start).count();
    trace.commands[trace.active - 1].host_ns = static_cast<uint64_t>(ns);
    trace.active = 0;
}

EdgeDocEventTag edgedoc_event_tag() {
    return {trace.step, trace.active};
}

void edgedoc_event_record(EdgeDocEventTag tag, const std::string& label, uint64_t queue,
                          uint64_t queued, uint64_t submitted, uint64_t start, uint64_t end, int status) {
    if (tag.step <= 0) return;
    trace.events.push_back({tag, clean(label.c_str()), queue, queued, submitted, start, end, status});
}

extern "C" int edgedoc_trace_save(const char* host_path, const char* gpu_path) {
    std::ofstream host(host_path), gpu(gpu_path);
    if (!host || !gpu) return -1;
    host << "command_id\tstep\tcommand_index\tbackend\tname\tgraph_type\tcommand_type\thost_ns\n";
    for (const auto& row : trace.commands) {
        host << row.id << '\t' << row.step << '\t' << row.index << '\t' << row.backend << '\t'
             << row.name << '\t' << row.graph_type << '\t' << row.command_type << '\t' << row.host_ns << '\n';
    }
    gpu << "step\tcommand_id\tlabel\tqueue\tqueued_ns\tsubmit_ns\tstart_ns\tend_ns\tstatus\n";
    for (const auto& row : trace.events) {
        gpu << row.tag.step << '\t' << row.tag.command_id << '\t' << row.label << '\t' << row.queue << '\t'
            << row.queued << '\t' << row.submitted << '\t' << row.start << '\t' << row.end << '\t' << row.status << '\n';
    }
    host.flush();
    gpu.flush();
    return host && gpu ? 0 : -1;
}
} // namespace MNN
