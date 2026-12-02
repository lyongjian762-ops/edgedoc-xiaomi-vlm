#pragma once
#include "preprocess.hpp"
#include <cmath>
#include <limits>

namespace edgedoc {
enum class ResizeFilter { Cubic, Lanczos };
constexpr int kWeightBits = 22;
constexpr int kRound = 1 << (kWeightBits - 1);

// Widen the reconstruction filter when shrinking an image. The table is shared
// by CPU and GPU so neither backend recomputes floating-point weights per pixel.
inline double filter_value(ResizeFilter filter, double x) {
    x = std::abs(x);
    if (filter == ResizeFilter::Cubic) {
        if (x < 1) return ((1.5 * x - 2.5) * x) * x + 1;
        if (x < 2) return (((-0.5 * x + 2.5) * x - 4) * x) + 2;
        return 0;
    }
    if (x >= 3) return 0;
    if (x == 0) return 1;
    constexpr double pi = 3.14159265358979323846;
    const double p = pi * x, q = p / 3;
    return std::sin(p) / p * (std::sin(q) / q);
}

struct AxisWeights {
    int stride = 0;
    std::vector<int32_t> bounds, weights;
    explicit AxisWeights(int length, ResizeFilter filter) {
        if (length <= 0 || length > 16384) throw std::runtime_error("unsupported resize dimension");
        const double scale = double(length) / kImageSize;
        const double spread = std::max(1.0, scale);
        const double radius = (filter == ResizeFilter::Cubic ? 2 : 3) * spread;
        stride = 2 * int(std::ceil(radius)) + 1;
        bounds.resize(2 * kImageSize);
        weights.resize(size_t(kImageSize) * stride);
        std::vector<double> temporary(stride);
        for (int i = 0; i < kImageSize; ++i) {
            const double center = (i + 0.5) * scale;
            const int first = std::max(0, int(center - radius + 0.5));
            const int last = std::min(length, int(center + radius + 0.5));
            const int count = last - first;
            bounds[2*i] = first; bounds[2*i+1] = count;
            double total = 0;
            for (int j = 0; j < count; ++j) {
                temporary[j] = filter_value(filter, (first + j + 0.5 - center) / spread);
                total += temporary[j];
            }
            if (total == 0 || count <= 0 || count > stride) throw std::runtime_error("invalid resampling table");
            int64_t absolute_sum = 0;
            for (int j = 0; j < count; ++j) {
                const auto w = int32_t(std::lround(temporary[j] / total * (1 << kWeightBits)));
                weights[size_t(i)*stride+j] = w;
                absolute_sum += std::abs(int64_t(w));
            }
            // A separate bound for each row protects the signed 32-bit accumulator.
            if (absolute_sum * 255 + kRound > std::numeric_limits<int32_t>::max())
                throw std::runtime_error("resampling accumulator overflow");
        }
    }
};

inline uint8_t rounded_channel(int value) {
    return uint8_t(std::clamp(value / (1 << kWeightBits), 0, 255));
}

class CpuAntialiasResize {
public:
    explicit CpuAntialiasResize(ResizeFilter filter) : filter_(filter) {}
    double configure(const cv::Mat& image) {
        if (image.cols == width_ && image.rows == height_) return 0;
        const auto start = Clock::now();
        xs_ = std::make_unique<AxisWeights>(image.cols, filter_);
        ys_ = std::make_unique<AxisWeights>(image.rows, filter_);
        intermediate_.create(image.rows, kImageSize, CV_8UC3);
        width_ = image.cols; height_ = image.rows;
        return elapsed_ms(start);
    }
    void run(const cv::Mat& image, cv::Mat& rgb) {
        if (image.type() != CV_8UC3 || image.cols != width_ || image.rows != height_)
            throw std::runtime_error("CPU AA resize input must be configured BGR");
        rgb.create(kImageSize, kImageSize, CV_8UC3);
        for (int y = 0; y < height_; ++y) {
            const auto* source = image.ptr<cv::Vec3b>(y);
            auto* dest = intermediate_.ptr<cv::Vec3b>(y);
            for (int x = 0; x < kImageSize; ++x) {
                int sums[3] = {kRound, kRound, kRound};
                const int first = xs_->bounds[2*x], count = xs_->bounds[2*x+1];
                const auto* weights = xs_->weights.data() + size_t(x)*xs_->stride;
                for (int j = 0; j < count; ++j) {
                    const auto p = source[first+j]; const int w = weights[j];
                    for (int c = 0; c < 3; ++c) sums[c] += p[c] * w;
                }
                for (int c = 0; c < 3; ++c) dest[x][c] = rounded_channel(sums[c]);
            }
        }
        for (int y = 0; y < kImageSize; ++y) {
            auto* dest = rgb.ptr<cv::Vec3b>(y);
            const int first = ys_->bounds[2*y], count = ys_->bounds[2*y+1];
            const auto* weights = ys_->weights.data() + size_t(y)*ys_->stride;
            for (int x = 0; x < kImageSize; ++x) {
                int sums[3] = {kRound, kRound, kRound};
                for (int j = 0; j < count; ++j) {
                    const auto p = intermediate_.ptr<cv::Vec3b>(first+j)[x]; const int w = weights[j];
                    for (int c = 0; c < 3; ++c) sums[c] += p[c] * w;
                }
                for (int c = 0; c < 3; ++c) dest[x][2-c] = rounded_channel(sums[c]);
            }
        }
    }
private:
    ResizeFilter filter_;
    int width_ = 0, height_ = 0;
    std::unique_ptr<AxisWeights> xs_, ys_;
    cv::Mat intermediate_;
};

class GpuAntialiasResize {
public:
    GpuAntialiasResize(const std::string& kernel_path, ResizeFilter filter) : filter_(filter) {
        std::ifstream file(kernel_path);
        const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (source.empty()) throw std::runtime_error("cannot read AA resize kernels");
        cl_uint count = 0;
        check_cl(clGetPlatformIDs(0, nullptr, &count), "enumerate platforms");
        std::vector<cl_platform_id> platforms(count);
        check_cl(clGetPlatformIDs(count, platforms.data(), nullptr), "list platforms");
        for (auto p : platforms) {
            auto status = clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &device_, nullptr);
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
        const char* src = source.c_str();
        program_.reset(clCreateProgramWithSource(context_.get(), 1, &src, nullptr, &status));
        check_cl(status, "create program");
        status = clBuildProgram(program_.get(), 1, &device_, "-cl-std=CL1.2", nullptr, nullptr);
        if (status != CL_SUCCESS) {
            size_t len = 0;
            clGetProgramBuildInfo(program_.get(), device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
            std::vector<char> log(len);
            if (len) clGetProgramBuildInfo(program_.get(), device_, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
            std::cerr << std::string(log.begin(), log.end());
            check_cl(status, "build AA kernels");
        }
        horizontal_.reset(clCreateKernel(program_.get(), "resample_horizontal", &status));
        check_cl(status, "create horizontal kernel");
        vertical_.reset(clCreateKernel(program_.get(), "resample_vertical", &status));
        check_cl(status, "create vertical kernel");
        output_.reset(buffer(CL_MEM_WRITE_ONLY, kImageSize * kImageSize * 3, nullptr));
    }
    double configure(const cv::Mat& image) {
        if (width_ == image.cols && height_ == image.rows) return 0;
        const auto start = Clock::now();
        AxisWeights xs(image.cols, filter_), ys(image.rows, filter_);
        const size_t bytes = image.total() * image.elemSize(), mid_bytes = size_t(image.rows)*kImageSize*3;
        if (bytes > source_capacity_) {
            source_.reset(buffer(CL_MEM_READ_ONLY, bytes, nullptr)); source_capacity_ = bytes;
        }
        if (mid_bytes > mid_capacity_) {
            intermediate_.reset(buffer(CL_MEM_READ_WRITE, mid_bytes, nullptr)); mid_capacity_ = mid_bytes;
        }
        xb_.reset(table(xs.bounds)); xw_.reset(table(xs.weights));
        yb_.reset(table(ys.bounds)); yw_.reset(table(ys.weights));
        set_args(horizontal_.get(), source_.get(), intermediate_.get(), xb_.get(), xw_.get(), xs.stride, image.cols);
        set_args(vertical_.get(), intermediate_.get(), output_.get(), yb_.get(), yw_.get(), ys.stride, kImageSize);
        width_ = image.cols; height_ = image.rows;
        return elapsed_ms(start);
    }
    double run(const cv::Mat& image, cv::Mat& rgb) {
        if (!image.isContinuous() || image.type() != CV_8UC3 || image.cols != width_ || image.rows != height_)
            throw std::runtime_error("GPU AA resize input must be contiguous configured BGR");
        rgb.create(kImageSize, kImageSize, CV_8UC3);
        ClPtr<cl_event> h, v;
        try {
            check_cl(clEnqueueWriteBuffer(queue_.get(), source_.get(), CL_FALSE, 0,
                image.total()*image.elemSize(), image.data, 0, nullptr, nullptr), "upload pixels");
            const size_t h_size[] = {kImageSize, size_t(height_)}, v_size[] = {kImageSize, kImageSize};
            cl_event event = nullptr;
            check_cl(clEnqueueNDRangeKernel(queue_.get(), horizontal_.get(), 2, nullptr, h_size, nullptr, 0, nullptr, &event), "horizontal resample");
            h.reset(event); event = nullptr;
            check_cl(clEnqueueNDRangeKernel(queue_.get(), vertical_.get(), 2, nullptr, v_size, nullptr, 0, nullptr, &event), "vertical resample");
            v.reset(event);
            check_cl(clEnqueueReadBuffer(queue_.get(), output_.get(), CL_TRUE, 0,
                rgb.total()*rgb.elemSize(), rgb.data, 0, nullptr, nullptr), "download RGB");
        } catch (...) { clFinish(queue_.get()); throw; }
        return event_ms(h.get()) + event_ms(v.get());
    }
private:
    cl_mem buffer(cl_mem_flags flags, size_t size, void* data) {
        cl_int status = 0;
        auto result = clCreateBuffer(context_.get(), flags, size, data, &status);
        check_cl(status, "allocate AA buffer"); return result;
    }
    cl_mem table(std::vector<int32_t>& data) {
        return buffer(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, data.size()*sizeof(int32_t), data.data());
    }
    static void set_args(cl_kernel kernel, cl_mem source, cl_mem dest, cl_mem bounds, cl_mem weights, int stride, int width) {
        check_cl(clSetKernelArg(kernel, 0, sizeof(source), &source), "set source");
        check_cl(clSetKernelArg(kernel, 1, sizeof(dest), &dest), "set destination");
        check_cl(clSetKernelArg(kernel, 2, sizeof(bounds), &bounds), "set bounds");
        check_cl(clSetKernelArg(kernel, 3, sizeof(weights), &weights), "set weights");
        check_cl(clSetKernelArg(kernel, 4, sizeof(stride), &stride), "set stride");
        check_cl(clSetKernelArg(kernel, 5, sizeof(width), &width), "set width");
    }
    static double event_ms(cl_event event) {
        cl_ulong first = 0, last = 0;
        check_cl(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(first), &first, nullptr), "event start");
        check_cl(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(last), &last, nullptr), "event end");
        return (last-first)/1e6;
    }
    ResizeFilter filter_;
    cl_device_id device_ = nullptr;
    ClPtr<cl_context> context_; ClPtr<cl_command_queue> queue_; ClPtr<cl_program> program_;
    ClPtr<cl_kernel> horizontal_, vertical_;
    ClPtr<cl_mem> source_, intermediate_, output_, xb_, xw_, yb_, yw_;
    int width_ = 0, height_ = 0;
    size_t source_capacity_ = 0, mid_capacity_ = 0;
};
} // namespace edgedoc
