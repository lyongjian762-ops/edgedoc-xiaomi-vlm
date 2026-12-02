// Same MNN runtime/precision as the language path, one real Decode activation.
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace MNN;
using namespace MNN::Express;
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}

int main(int argc,char**argv){
    if(argc!=6&&argc!=7){std::cerr<<"usage: bench cpu|opencl MODEL INPUT IN OUT [trace]\n";return 2;}
    try {
        const bool gpu=std::string(argv[1])=="opencl", trace=argc==7&&std::string(argv[6])=="trace";
        if(!gpu&&std::string(argv[1])!="cpu")throw std::runtime_error("backend");
        const int inc=std::stoi(argv[4]),outc=std::stoi(argv[5]);
        if(inc<=0||outc<=0||inc%64||outc%8)throw std::runtime_error("shape");
        std::vector<float> x(inc),answer(outc);
        std::ifstream f(argv[3],std::ios::binary|std::ios::ate);
        if(f.tellg()!=std::streamoff(4*inc))throw std::runtime_error("input length");
        f.seekg(0);if(!f.read(reinterpret_cast<char*>(x.data()),4*inc))throw std::runtime_error("input file");
        using Step=void(*)(int);using Save=int(*)(const char*,const char*);
        Step step=nullptr;Save save=nullptr;
        if(trace){step=reinterpret_cast<Step>(dlsym(RTLD_DEFAULT,"edgedoc_trace_step"));save=reinterpret_cast<Save>(dlsym(RTLD_DEFAULT,"edgedoc_trace_save"));if(!gpu||!step||!save)throw std::runtime_error("profiling runtime required");}
        BackendConfig cfg;cfg.precision=BackendConfig::Precision_Low;cfg.memory=BackendConfig::Memory_Low;
        auto exec=Executor::newExecutor(MNN_FORWARD_CPU,cfg,4);ExecutorScope scope(exec);
        ScheduleConfig sched;sched.type=gpu?MNN_FORWARD_OPENCL:MNN_FORWARD_CPU;sched.numThread=4;sched.backendConfig=&cfg;
        if(gpu)sched.numThread=MNN_GPU_TUNING_WIDE|MNN_GPU_MEMORY_BUFFER|MNN_GPU_RECORD_BATCH;
        using Runtime=Executor::RuntimeManager;
        const auto begin=Clock::now();auto runtime=std::shared_ptr<Runtime>(Runtime::createRuntimeManager(sched),Runtime::destroy);
        if(!runtime)throw std::runtime_error("runtime");
        if(gpu)runtime->setCache("mnn_cachefile.bin");
        runtime->setExternalFile(std::string(argv[2])+".weight");
        const auto model=std::shared_ptr<Module>(Module::load({"input"},{"output"},argv[2],runtime),Module::destroy);
        if(!model)throw std::runtime_error("model");
        auto tensor=_Input({1,inc,1,1},NC4HW4);
        std::cerr<<"model_load_ms="<<ms(begin)<<'\n';
        std::ofstream csv("timing.csv");csv.exceptions(std::ios::badbit|std::ios::failbit);csv<<"iteration,wall_ms,forward_ms,readmap_residual_ms\n"<<std::fixed<<std::setprecision(6);
        const int repeats=trace?5:30;
        for(int i=-5;i<repeats;++i){
            auto* ptr=tensor->writeMap<float>();if(!ptr)throw std::runtime_error("writeMap");std::copy(x.begin(),x.end(),ptr);
            if(trace&&i>=0)step(i+1);
            const auto start=Clock::now();auto ys=model->onForward({tensor});const double forward=ms(start);
            if(ys.size()!=1||!ys[0].get())throw std::runtime_error("forward");
            const auto* data=ys[0]->readMap<float>();const double wall=ms(start);
            if(trace&&i>=0)step(0);
            if(!data||!ys[0]->getInfo()||ys[0]->getInfo()->size!=static_cast<size_t>(outc))throw std::runtime_error("output shape");
            if(!std::all_of(data,data+outc,[](float v){return std::isfinite(v);}))throw std::runtime_error("nonfinite output");
            if(i>=0)csv<<i+1<<','<<wall<<','<<forward<<','<<wall-forward<<'\n';
            if(i==repeats-1)std::copy_n(data,outc,answer.begin());
        }
        if(gpu)runtime->updateCache();
        if(trace&&save("gpu-host.tsv","gpu-events.tsv")!=0)throw std::runtime_error("save events");
        std::ofstream out("output.f32",std::ios::binary);out.exceptions(std::ios::badbit|std::ios::failbit);out.write(reinterpret_cast<const char*>(answer.data()),4*outc);
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
