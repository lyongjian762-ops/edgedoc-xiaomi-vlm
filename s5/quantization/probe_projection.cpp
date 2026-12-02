// Diagnostic only: use the previously built, operator-tagged MNN OpenCL profiler.
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace MNN;
using namespace MNN::Express;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: probe_projection MODEL INPUT.f32\n";
        return 2;
    }
    try {
        using Step = void (*)(int);
        using Save = int (*)(const char*, const char*);
        auto step = reinterpret_cast<Step>(dlsym(RTLD_DEFAULT, "edgedoc_trace_step"));
        auto save = reinterpret_cast<Save>(dlsym(RTLD_DEFAULT, "edgedoc_trace_save"));
        if (!step || !save) throw std::runtime_error("requires profiled MNN runtime");
        std::vector<float> input(268 * 1024);
        std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
        if (file.tellg() != static_cast<std::streamsize>(input.size() * sizeof(float)))
            throw std::runtime_error("unexpected input size");
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof(float)))
            throw std::runtime_error("could not read input");
        BackendConfig config;
        config.precision = BackendConfig::Precision_Low;
        config.memory = BackendConfig::Memory_Low;
        const auto executor = Executor::newExecutor(MNN_FORWARD_CPU, config, 4);
        ExecutorScope scope(executor);
        ScheduleConfig schedule;
        schedule.type = MNN_FORWARD_OPENCL;
        schedule.numThread = MNN_GPU_TUNING_WIDE | MNN_GPU_MEMORY_BUFFER | MNN_GPU_RECORD_BATCH;
        schedule.backendConfig = &config;
        using Runtime = Executor::RuntimeManager;
        auto runtime = std::shared_ptr<Runtime>(Runtime::createRuntimeManager(schedule), Runtime::destroy);
        if (!runtime) throw std::runtime_error("no OpenCL runtime");
        runtime->setExternalFile(std::string(argv[1]) + ".weight");
        const std::shared_ptr<Module> model(Module::load({"input"}, {"output"}, argv[1], runtime), Module::destroy);
        if (!model) throw std::runtime_error("could not load isolated projection");
        auto tensor = _Input({1, 1024, 1, 1}, NC4HW4);
        for (int iteration = 0; iteration < 6; ++iteration) {
            auto* ptr = tensor->writeMap<float>();
            if (!ptr) throw std::runtime_error("cannot map input");
            std::copy_n(input.end() - 1024, 1024, ptr);
            if (iteration == 5) step(1);
            auto output = model->onForward({tensor});
            if (output.size() != 1 || !output[0].get() || !output[0]->getInfo() || output[0]->getInfo()->size != 3584)
                throw std::runtime_error("unexpected output shape");
            const auto* values = output[0]->readMap<float>();
            if (!values || !std::all_of(values, values + 3584, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("invalid output");
            if (iteration == 5) {
                step(0);
                std::ofstream out("rows-1.f32", std::ios::binary);
                out.write(reinterpret_cast<const char*>(values), 3584 * sizeof(float));
                if (!out || save("gpu-host.tsv", "gpu-events.tsv") != 0)
                    throw std::runtime_error("could not save probe trace");
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
