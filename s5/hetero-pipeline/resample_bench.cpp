// Isolate preprocessing latency and require pixel equality before timing.
#include "resample.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cstring>
#include <iomanip>

using namespace edgedoc;

double median(std::vector<double> data) {
    std::sort(data.begin(), data.end());
    const size_t i = data.size()/2;
    return data.size()%2 ? data[i] : (data[i-1]+data[i])/2;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: resample_bench KERNEL OUTPUT_DIR IMAGE...\n"; return 2; }
    try {
        cv::setNumThreads(1);
        std::cout << "image,filter,width,height,cpu_configure_ms,gpu_configure_ms,cpu_ms,gpu_wall_ms,gpu_kernel_ms,max_abs_diff,pixel_values_different\n";
        for (const auto filter : {ResizeFilter::Cubic, ResizeFilter::Lanczos}) {
            const std::string kind = filter == ResizeFilter::Cubic ? "aa-cubic" : "aa-lanczos";
            CpuAntialiasResize cpu(filter);
            GpuAntialiasResize gpu(argv[1], filter);
            for (int i = 3; i < argc; ++i) {
                const cv::Mat raw = cv::imread(argv[i], cv::IMREAD_COLOR);
                if (raw.empty()) throw std::runtime_error("cannot decode image");
                const double cc = cpu.configure(raw), gc = gpu.configure(raw);
                cv::Mat a, b;
                cpu.run(raw, a); gpu.run(raw, b);
                const size_t n = a.total()*a.elemSize();
                size_t different = 0; int largest = 0;
                for (size_t j = 0; j < n; ++j) {
                    const int error = std::abs(int(a.data[j])-int(b.data[j]));
                    largest = std::max(largest, error); different += error != 0;
                }
                if (different) throw std::runtime_error("CPU/GPU pixel mismatch");
                const std::string path = argv[i], name = path.substr(path.find_last_of('/')+1);
                std::ofstream result(std::string(argv[2])+"/"+name+"."+kind+".rgb", std::ios::binary);
                result.exceptions(std::ios::badbit | std::ios::failbit);
                result.write(reinterpret_cast<const char*>(a.data), std::streamsize(n));
                std::vector<double> ct, gt, kt;
                // Five warmups and twenty paired trials; alternate ordering to
                // mitigate temperature and frequency drift. No JPEG decode timed.
                for (int trial = -5; trial < 20; ++trial) {
                    auto run_cpu = [&] { auto t = Clock::now(); cpu.run(raw, a); if (trial >= 0) ct.push_back(elapsed_ms(t)); };
                    auto run_gpu = [&] { auto t = Clock::now(); const auto k = gpu.run(raw, b); if (trial >= 0) { gt.push_back(elapsed_ms(t)); kt.push_back(k); } };
                    if (trial%2 == 0) { run_cpu(); run_gpu(); } else { run_gpu(); run_cpu(); }
                    if (std::memcmp(a.data, b.data, n)) throw std::runtime_error("timed CPU/GPU pixel mismatch");
                }
                std::cout << std::fixed << std::setprecision(4) << name << ',' << kind << ',' << raw.cols << ',' << raw.rows << ','
                          << cc << ',' << gc << ',' << median(ct) << ',' << median(gt) << ',' << median(kt) << ',' << largest << ',' << different << std::endl;
            }
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
