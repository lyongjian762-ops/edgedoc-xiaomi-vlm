#pragma once

// Adapted from the validated S5 gpu-preprocess/compare.cpp. The OpenCL kernel
// is unchanged; the resident worker reuses its context, queue and buffers.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace edgedoc {
constexpr int kImageSize = 448;
using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point from) {
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

inline void check_cl(cl_int code, const char* action) {
    if (code != CL_SUCCESS) throw std::runtime_error(std::string(action) + ": " + std::to_string(code));
}
struct ClRelease {
    void operator()(cl_context p) const noexcept { clReleaseContext(p); }
    void operator()(cl_command_queue p) const noexcept { clReleaseCommandQueue(p); }
    void operator()(cl_program p) const noexcept { clReleaseProgram(p); }
    void operator()(cl_kernel p) const noexcept { clReleaseKernel(p); }
    void operator()(cl_mem p) const noexcept { clReleaseMemObject(p); }
    void operator()(cl_event p) const noexcept { clReleaseEvent(p); }
};
template <class T>
using ClPtr = std::unique_ptr<std::remove_pointer_t<T>, ClRelease>;

inline std::vector<int32_t> sampling_map(int length) {
    if (length <= 0 || length > 16384) throw std::runtime_error("unsupported decoded image dimension");
    static_assert(sizeof(int32_t) == sizeof(cl_int), "OpenCL sampling map requires 32-bit integers");
    std::vector<int32_t> result;
    result.reserve(kImageSize * 3);
    const int denominator = 2 * kImageSize;
    for (int i = 0; i < kImageSize; ++i) {
        const int center = (2 * i + 1) * length - kImageSize;
        const int clamped = std::clamp(center, 0, denominator * (length - 1));
        const int first = clamped / denominator;
        const int fraction = clamped % denominator;
        result.push_back(first);
        result.push_back(std::min(first + 1, length - 1));
        result.push_back((fraction * 256 + denominator / 2) / denominator);
    }
    return result;
}

class MaliResize {
public:
    explicit MaliResize(const std::string& kernel_path) {
        std::ifstream file(kernel_path);
        const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (source.empty()) throw std::runtime_error("cannot read resize kernel");
        cl_uint count = 0;
        check_cl(clGetPlatformIDs(0, nullptr, &count), "enumerate platforms");
        std::vector<cl_platform_id> platforms(count);
        check_cl(clGetPlatformIDs(count, platforms.data(), nullptr), "list platforms");
        for (const auto p : platforms) {
            const auto status = clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &device_, nullptr);
            if (status != CL_DEVICE_NOT_FOUND) { check_cl(status, "select GPU"); break; }
        }
        if (!device_) throw std::runtime_error("no OpenCL GPU found");
        std::array<char, 128> name{};
        check_cl(clGetDeviceInfo(device_, CL_DEVICE_NAME, name.size(), name.data(), nullptr), "GPU name");
        std::cerr << "preprocess GPU: " << name.data() << '\n';
        cl_int status = 0;
        context_.reset(clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &status));
        check_cl(status, "create context");
        queue_.reset(clCreateCommandQueue(context_.get(), device_, CL_QUEUE_PROFILING_ENABLE, &status));
        check_cl(status, "create queue");
        const char* text = source.c_str();
        program_.reset(clCreateProgramWithSource(context_.get(), 1, &text, nullptr, &status));
        check_cl(status, "create program");
        status = clBuildProgram(program_.get(), 1, &device_, "-cl-std=CL1.2", nullptr, nullptr);
        if (status != CL_SUCCESS) {
            size_t len = 0;
            clGetProgramBuildInfo(program_.get(), device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
            std::vector<char> log(len);
            if (len) clGetProgramBuildInfo(program_.get(), device_, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
            std::cerr << std::string(log.begin(), log.end());
            check_cl(status, "build resize kernel");
        }
        kernel_.reset(clCreateKernel(program_.get(), "resize_rgb", &status));
        check_cl(status, "create resize kernel");
        output_.reset(buffer(CL_MEM_WRITE_ONLY, kImageSize * kImageSize * 3, nullptr));
        set_buffer(4, output_.get());
    }

    // Only create a new coordinate map / input buffer if the source resolution changes.
    double configure(const cv::Mat& image) {
        if (width_ == image.cols && height_ == image.rows) return 0;
        const auto start = Clock::now();
        auto xs = sampling_map(image.cols);
        auto ys = sampling_map(image.rows);
        const size_t bytes = image.total() * image.elemSize();
        if (bytes > capacity_) {
            source_.reset(buffer(CL_MEM_READ_ONLY, bytes, nullptr));
            capacity_ = bytes;
        }
        xs_.reset(buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, xs.size() * sizeof(int32_t), xs.data()));
        ys_.reset(buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, ys.size() * sizeof(int32_t), ys.data()));
        set_buffer(0, source_.get());
        const cl_int w = image.cols;
        check_cl(clSetKernelArg(kernel_.get(), 1, sizeof(w), &w), "set width");
        set_buffer(2, xs_.get()); set_buffer(3, ys_.get());
        width_ = image.cols; height_ = image.rows;
        return elapsed_ms(start);
    }

    double run(const cv::Mat& image, cv::Mat& rgb) {
        if (!image.isContinuous() || image.type() != CV_8UC3 || image.cols != width_ || image.rows != height_)
            throw std::runtime_error("GPU resize input must be contiguous BGR and configured");
        rgb.create(kImageSize, kImageSize, CV_8UC3);
        check_cl(clEnqueueWriteBuffer(queue_.get(), source_.get(), CL_FALSE, 0,
            image.total() * image.elemSize(), image.data, 0, nullptr, nullptr), "upload pixels");
        const size_t global[] = {kImageSize, kImageSize};
        ClPtr<cl_event> event;
        try {
            cl_event raw = nullptr;
            check_cl(clEnqueueNDRangeKernel(queue_.get(), kernel_.get(), 2, nullptr, global, nullptr, 0, nullptr, &raw), "submit resize");
            event.reset(raw);
            check_cl(clEnqueueReadBuffer(queue_.get(), output_.get(), CL_TRUE, 0,
                rgb.total() * rgb.elemSize(), rgb.data, 0, nullptr, nullptr), "download RGB");
        } catch (...) {
            clFinish(queue_.get()); // outstanding nonblocking upload must not outlive image.data
            throw;
        }
        cl_ulong begin = 0, end = 0;
        check_cl(clGetEventProfilingInfo(event.get(), CL_PROFILING_COMMAND_START, sizeof(begin), &begin, nullptr), "event start");
        check_cl(clGetEventProfilingInfo(event.get(), CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr), "event end");
        return (end - begin) / 1e6;
    }

private:
    cl_mem buffer(cl_mem_flags flags, size_t bytes, void* data) {
        cl_int status = 0;
        auto result = clCreateBuffer(context_.get(), flags, bytes, data, &status);
        check_cl(status, "allocate GPU buffer");
        return result;
    }
    void set_buffer(cl_uint index, cl_mem value) {
        check_cl(clSetKernelArg(kernel_.get(), index, sizeof(value), &value), "set kernel buffer");
    }
    cl_device_id device_ = nullptr;
    ClPtr<cl_context> context_;
    ClPtr<cl_command_queue> queue_;
    ClPtr<cl_program> program_;
    ClPtr<cl_kernel> kernel_;
    ClPtr<cl_mem> source_, output_, xs_, ys_;
    int width_ = 0, height_ = 0;
    size_t capacity_ = 0;
};
} // namespace edgedoc
