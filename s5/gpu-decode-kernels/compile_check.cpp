#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
static void check(cl_int e,const char* s){if(e!=CL_SUCCESS)throw std::runtime_error(std::string(s)+": "+std::to_string(e));}
int main(int argc,char**argv){
    if(argc!=3){std::cerr<<"usage: compile_check SOURCE OPTIONS_FILE\n";return 2;}
    try{
        std::ifstream f(argv[1]),o(argv[2]);std::string source((std::istreambuf_iterator<char>(f)),{}),options((std::istreambuf_iterator<char>(o)),{});
        if(source.empty()||options.empty())throw std::runtime_error("empty input");
        cl_uint n=0;check(clGetPlatformIDs(0,nullptr,&n),"platform count");std::vector<cl_platform_id> platforms(n);check(clGetPlatformIDs(n,platforms.data(),nullptr),"platforms");
        cl_device_id device=nullptr;for(auto p:platforms)if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&device,nullptr)==CL_SUCCESS)break;if(!device)throw std::runtime_error("GPU missing");
        cl_bool little=0;check(clGetDeviceInfo(device,CL_DEVICE_ENDIAN_LITTLE,sizeof(little),&little,nullptr),"device endian");std::cout<<"little_endian="<<little<<std::endl;
        cl_int e=0;auto ctx=clCreateContext(nullptr,1,&device,nullptr,nullptr,&e);check(e,"context");const char* text=source.c_str();auto prog=clCreateProgramWithSource(ctx,1,&text,nullptr,&e);check(e,"program");
        std::cerr<<"BUILD_BEGIN"<<std::endl;e=clBuildProgram(prog,1,&device,options.c_str(),nullptr,nullptr);std::cerr<<"BUILD_RETURN="<<e<<std::endl;
        size_t len=0;clGetProgramBuildInfo(prog,device,CL_PROGRAM_BUILD_LOG,0,nullptr,&len);std::vector<char> log(len+1,0);if(len)clGetProgramBuildInfo(prog,device,CL_PROGRAM_BUILD_LOG,len,log.data(),nullptr);std::cerr<<log.data();check(e,"build");
        auto k=clCreateKernel(prog,"gemv_conv_c8_buf",&e);check(e,"kernel");clReleaseKernel(k);clReleaseProgram(prog);clReleaseContext(ctx);std::cout<<"COMPILE_OK\n";
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
