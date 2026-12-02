#pragma once

#include <MNN/MNNDefine.h>
#include <cstdint>
#include <string>

// Only linked into the isolated profiling build of MNN, not the production library.
namespace MNN {
struct EdgeDocEventTag {
    int step;
    uint64_t command_id;
};

EdgeDocEventTag edgedoc_event_tag();
void edgedoc_event_record(EdgeDocEventTag tag, const std::string& label, uint64_t queue,
                          uint64_t queued, uint64_t submitted, uint64_t start, uint64_t end, int status);
void edgedoc_op_begin(const char* name, const char* graph_type, const char* command_type,
                      int command_index, int backend);
void edgedoc_op_end();

extern "C" MNN_PUBLIC void edgedoc_trace_step(int step);
extern "C" MNN_PUBLIC int edgedoc_trace_save(const char* host_path, const char* gpu_path);
} // namespace MNN
