#include "preprocess.hpp"
#include "resample.hpp"
#include <rknn_api.h>
#include <llm/llm.hpp>
#include "llmconfig.hpp"
#include "nlohmann/json.hpp"
#include <opencv2/imgcodecs.hpp>
#include <sched.h>

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

namespace {
namespace fs = std::filesystem;
using nlohmann::json;
using namespace MNN::Express;
using namespace MNN::Transformer;
using edgedoc::Clock;
using edgedoc::elapsed_ms;
constexpr int kVisualRows = 196;
constexpr int kHidden = 1024;
constexpr size_t kFeatureCount = kVisualRows * kHidden;
constexpr int kImageSize = edgedoc::kImageSize;

void save_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}
void save_json(const fs::path& path, const json& data) { save_text(path, data.dump(2) + "\n"); }

// Pin each calling thread, not the whole process: the MNN worker threads
// inherit the A76 mask from the consumer. Both modes use identical affinity.
std::vector<int> bind_current(int first, int last) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int core = first; core <= last; ++core) CPU_SET(core, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0 || sched_getaffinity(0, sizeof(mask), &mask) != 0)
        throw std::runtime_error("could not set thread CPU affinity");
    std::vector<int> actual;
    for (int core = 0; core < CPU_SETSIZE; ++core) if (CPU_ISSET(core, &mask)) actual.push_back(core);
    if (actual.size() != static_cast<size_t>(last - first + 1) || actual.front() != first || actual.back() != last)
        throw std::runtime_error("unexpected thread affinity mask");
    return actual;
}

// A cheap byte fingerprint for regression logging, not a cryptographic hash.
std::string fingerprint(const void* data, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < bytes; ++i) { hash ^= p[i]; hash *= 1099511628211ULL; }
    std::ostringstream s; s << std::hex << std::setw(16) << std::setfill('0') << hash;
    return s.str();
}

struct Request {
    std::vector<int> prefix, suffix;
    std::vector<std::array<int, 3>> positions;
    int next_position, max_tokens;
};

// Same fixed 448px M-RoPE request as mnn-hybrid/replay.cpp.
Request read_request(const fs::path& path) {
    std::ifstream file(path);
    const auto trace = json::parse(file);
    const auto& chunks = trace.at("chunks");
    if (chunks.size() != 3 || chunks[0].at("type") != "text" || chunks[1].at("type") != "image" ||
        chunks[2].at("type") != "text" || !trace.at("mrope").get<bool>() ||
        chunks[1].at("embedding_shape") != json::array({kVisualRows, kHidden}))
        throw std::runtime_error("expected the verified fixed-size M-RoPE request");
    Request r{chunks[0].at("token_ids").get<std::vector<int>>(), chunks[2].at("token_ids").get<std::vector<int>>(), {},
              trace.at("next_position_after_prefill").get<int>(), trace.at("max_tokens").get<int>()};
    const auto& positions = chunks[1].at("thw_positions");
    const size_t rows = r.prefix.size() + positions.size() + r.suffix.size();
    if (r.prefix.empty() || r.suffix.empty() || positions.size() != kVisualRows || rows != trace.at("prompt_tokens").get<size_t>() ||
        r.max_tokens < 1 || rows + static_cast<size_t>(r.max_tokens) > 4096)
        throw std::runtime_error("invalid prompt geometry or token limit");
    for (size_t i : {size_t(0), size_t(2)}) {
        const int begin = chunks[i].at("start_position").get<int>();
        for (size_t j = 0; j < chunks[i].at("token_ids").size(); ++j) {
            const int pos = begin + static_cast<int>(j);
            r.positions.push_back({pos, pos, pos});
        }
        if (i == 0) for (const auto& p : positions) r.positions.push_back(p.get<std::array<int, 3>>());
    }
    return r;
}

class VisionEncoder {
public:
    explicit VisionEncoder(const char* path) {
        check(rknn_init(&ctx_, const_cast<char*>(path), 0, 0, nullptr), "rknn_init");
        try {
            check(rknn_set_core_mask(ctx_, RKNN_NPU_CORE_0_1_2), "rknn_set_core_mask");
            rknn_input_output_num count{};
            check(rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "query IO count");
            if (count.n_input != 1 || count.n_output != 1) throw std::runtime_error("expected one vision input and output");
            rknn_tensor_attr in{}, out{};
            check(rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &in, sizeof(in)), "query vision input");
            check(rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &out, sizeof(out)), "query vision output");
            std::vector<uint32_t> shape;
            for (uint32_t i = 0; i < out.n_dims; ++i) if (out.dims[i] != 1) shape.push_back(out.dims[i]);
            if (in.n_elems != kImageSize * kImageSize * 3 || out.n_elems != kFeatureCount ||
                shape != std::vector<uint32_t>{kVisualRows, kHidden})
                throw std::runtime_error("unexpected vision tensor geometry");
            if (in.n_dims != 4 || (in.fmt != RKNN_TENSOR_NCHW && in.fmt != RKNN_TENSOR_NHWC))
                throw std::runtime_error("unexpected vision input layout");
            const bool nhwc = in.fmt == RKNN_TENSOR_NHWC;
            if (in.dims[0] != 1 || in.dims[nhwc ? 1 : 2] != kImageSize ||
                in.dims[nhwc ? 2 : 3] != kImageSize || in.dims[nhwc ? 3 : 1] != 3)
                throw std::runtime_error("unexpected vision input dimensions");
        } catch (...) { rknn_destroy(ctx_); ctx_ = 0; throw; }
    }
    ~VisionEncoder() { if (ctx_) rknn_destroy(ctx_); }
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    void encode(cv::Mat& rgb, std::vector<float>& features) {
        if (!rgb.isContinuous() || rgb.type() != CV_8UC3 || rgb.rows != kImageSize || rgb.cols != kImageSize || features.size() != kFeatureCount)
            throw std::runtime_error("invalid vision input buffer");
        rknn_input input{};
        input.index = 0; input.type = RKNN_TENSOR_UINT8; input.fmt = RKNN_TENSOR_NHWC;
        input.size = kImageSize * kImageSize * 3; input.buf = rgb.data;
        check(rknn_inputs_set(ctx_, 1, &input), "rknn_inputs_set");
        check(rknn_run(ctx_, nullptr), "rknn_run");
        rknn_output output{}; output.index = 0; output.want_float = 1;
        check(rknn_outputs_get(ctx_, 1, &output, nullptr), "rknn_outputs_get");
        if (!output.buf || output.size != features.size() * sizeof(float)) {
            rknn_outputs_release(ctx_, 1, &output);
            throw std::runtime_error("unexpected FP32 vision output size");
        }
        // One explicit host copy from RKNN-owned output to a reusable slot.
        std::memcpy(features.data(), output.buf, output.size);
        check(rknn_outputs_release(ctx_, 1, &output), "rknn_outputs_release");
        if (!std::all_of(features.begin(), features.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite vision features");
    }
private:
    static void check(int rc, const char* action) {
        if (rc != RKNN_SUCC) throw std::runtime_error(std::string(action) + ": " + std::to_string(rc));
    }
    rknn_context ctx_ = 0;
};

class TextSink : public std::streambuf {
public:
    explicit TextSink(Clock::time_point start) : start_(start) {}
    double first_ms = -1;
    std::string text;
protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        if (count > 0) {
            if (first_ms < 0) first_ms = elapsed_ms(start_);
            text.append(data, static_cast<size_t>(count));
        }
        return count;
    }
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) return traits_type::not_eof(ch);
        const char value = traits_type::to_char_type(ch); xsputn(&value, 1); return ch;
    }
private:
    Clock::time_point start_;
};

struct LanguageResult { std::string text; std::vector<int> tokens; json metrics; };

class ResidentLanguage : public Llm {
public:
    ResidentLanguage(std::shared_ptr<LlmConfig> config, const Request& request) : Llm(config), request_(request) {
        if (config->backend_type() != "cpu" || config->reuse_kv() || config->prompt_cache() ||
            !config->is_mrope() || config->is_visual() || config->hidden_size() != kHidden || config->sampler_type() != "greedy")
            throw std::runtime_error("expected the verified CPU-only MNN language config without cross-page KV/prompt reuse");
        if (!load()) throw std::runtime_error("MNN load failed");
        // Reuse the fixed prompt embeddings and input tensor. Every page rebuilds
        // the image section and resets the model's sequence/history state.
        ExecutorScope scope(mExecutor);
        prefix_ = copy_embedding(request_.prefix);
        suffix_ = copy_embedding(request_.suffix);
        combined_ = _Input({static_cast<int>(request_.positions.size()), 1, kHidden}, NCHW);
    }

    int sample(VARP logits, int offset = 0, int size = 0) override {
        const int token = Llm::sample(logits, offset, size);
        tokens_.push_back(token);
        return token;
    }

    VARP gen_position_ids(int length) override {
        ExecutorScope scope(mExecutor);
        if (!positionIds.get() || positionIds->getInfo()->dim[1] != length)
            positionIds = _Input({3, length}, NCHW, halide_type_of<int>());
        auto* output = positionIds->writeMap<int>();
        if (!output) throw std::runtime_error("cannot map position IDs");
        const int first = mContext->all_seq_len;
        const int rows = static_cast<int>(request_.positions.size());
        for (int i = 0; i < length; ++i) for (int axis = 0; axis < 3; ++axis) {
            const int row = first + i;
            output[axis * length + i] = row < rows ? request_.positions[row][axis] : request_.next_position + row - rows;
        }
        return positionIds;
    }

    LanguageResult recognize(const std::vector<float>& visual) {
        if (visual.size() != kFeatureCount) throw std::runtime_error("invalid visual rows");
        const auto start = Clock::now();
        const auto previous = getCurrentHistory();
        reset();
        if (mContext->all_seq_len != 0 || !mContext->history_tokens.empty()) throw std::runtime_error("language reset failed");
        const auto logical_reset_length = mContext->all_seq_len;
        tokens_.clear();
        TextSink sink(start);
        std::ostream stream(&sink);
        generate_init(&stream, "");
        try { generate(prompt(visual), request_.max_tokens); }
        catch (...) { mContext->os = nullptr; throw; }
        mContext->os = nullptr;
        const auto elapsed = elapsed_ms(start);
        const auto* context = getContext();
        if (sink.text.empty() || (context->status != LlmStatus::NORMAL_FINISHED && context->status != LlmStatus::MAX_TOKENS_FINISHED))
            throw std::runtime_error("MNN generation did not return a valid result");
        const bool ended = context->status == LlmStatus::NORMAL_FINISHED;
        const int count = context->gen_seq_len - (ended ? 1 : 0);
        if (context->prompt_len != static_cast<int>(request_.positions.size()) || count <= 0 ||
            tokens_.size() != static_cast<size_t>(count + (ended ? 1 : 0)))
            throw std::runtime_error("unexpected token trace or prompt size");
        return {std::move(sink.text), tokens_, json{{"status", ended ? "ok" : "limit"},
            {"prompt_tokens", context->prompt_len}, {"generated_tokens", count}, {"language_ms", elapsed},
            {"first_text_ms", sink.first_ms}, {"prefill_ms", context->prefill_us / 1000.0},
            {"decode_ms", context->decode_us / 1000.0}, {"sample_ms", context->sample_us / 1000.0},
            {"history_before_reset", previous}, {"logical_length_after_reset", logical_reset_length}}};
    }
private:
    std::vector<float> copy_embedding(const std::vector<int>& ids) {
        const auto value = embedding(ids);
        if (!value.get() || !value->getInfo() || value->getInfo()->size != ids.size() * kHidden)
            throw std::runtime_error("unexpected text embedding shape");
        const auto* ptr = value->readMap<float>();
        if (!ptr) throw std::runtime_error("could not map text embedding");
        return std::vector<float>(ptr, ptr + ids.size() * kHidden);
    }
    VARP prompt(const std::vector<float>& visual) {
        ExecutorScope scope(mExecutor);
        auto* out = combined_->writeMap<float>();
        if (!out) throw std::runtime_error("cannot map fused prompt");
        out = std::copy(prefix_.begin(), prefix_.end(), out);
        out = std::copy(visual.begin(), visual.end(), out);
        std::copy(suffix_.begin(), suffix_.end(), out);
        return combined_;
    }
    const Request& request_;
    std::vector<float> prefix_, suffix_;
    VARP combined_;
    std::vector<int> tokens_;
};

struct Slot {
    size_t page = 0;
    std::vector<float> features = std::vector<float>(kFeatureCount);
    json metrics;
};

// A slot's owner is either the free queue, producer, ready queue, or consumer.
// The consumer returns it only after finishing the language stage.
class SlotPool {
public:
    explicit SlotPool(size_t capacity) : slots_(capacity) {
        for (size_t i = 0; i < capacity; ++i) free_.push_back(i);
    }
    std::optional<size_t> acquire() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return cancelled_ || !free_.empty(); });
        if (cancelled_) return std::nullopt;
        const auto id = free_.front(); free_.pop_front();
        peak_ = std::max(peak_, slots_.size() - free_.size());
        return id;
    }
    Slot& at(size_t id) { return slots_.at(id); }
    void publish(size_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!cancelled_) ready_.push_back(id);
        cv_.notify_all();
    }
    std::optional<size_t> take() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return cancelled_ || done_ || !ready_.empty(); });
        if (failure_) std::rethrow_exception(failure_);
        if (cancelled_ || ready_.empty()) return std::nullopt;
        const size_t id = ready_.front(); ready_.pop_front(); return id;
    }
    void release(size_t id) {
        std::lock_guard<std::mutex> lock(mutex_); free_.push_back(id); cv_.notify_all();
    }
    void finish() { std::lock_guard<std::mutex> lock(mutex_); done_ = true; cv_.notify_all(); }
    void cancel() { std::lock_guard<std::mutex> lock(mutex_); cancelled_ = true; cv_.notify_all(); }
    void fail(std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(mutex_); failure_ = error; done_ = true; cancelled_ = true; cv_.notify_all();
    }
    size_t peak() const { return peak_; } // read only after producer has joined
private:
    std::vector<Slot> slots_;
    std::deque<size_t> free_, ready_;
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t peak_ = 0;
    bool done_ = false, cancelled_ = false;
    std::exception_ptr failure_;
};

void prepare_page(Slot& slot, const std::string& path, size_t page, VisionEncoder& vision,
                  const std::string& preprocess, edgedoc::MaliResize* gpu,
                  edgedoc::CpuAntialiasResize* aa_cpu, edgedoc::GpuAntialiasResize* aa_gpu,
                  cv::Mat& rgb, cv::Mat& resized, Clock::time_point origin) {
    slot.page = page;
    slot.metrics = {{"path", path}, {"page", page}, {"prepare_start_ms", elapsed_ms(origin)}};
    const auto decode_start = Clock::now();
    cv::Mat raw;
    try { raw = cv::imread(path, cv::IMREAD_COLOR); }
    catch (const cv::Exception&) { /* invalid or unreadable input is a per-page error */ }
    slot.metrics["image_decode_ms"] = elapsed_ms(decode_start);
    if (raw.empty() || raw.cols > 16384 || raw.rows > 16384) {
        slot.metrics["status"] = "invalid_image";
        slot.metrics["ready_ms"] = elapsed_ms(origin);
        return;
    }
    slot.metrics["original_width"] = raw.cols; slot.metrics["original_height"] = raw.rows;
    if (!raw.isContinuous()) raw = raw.clone();
    const auto resize_start = Clock::now();
    if (aa_gpu) {
        slot.metrics["gpu_configure_ms"] = aa_gpu->configure(raw);
        slot.metrics["gpu_kernel_ms"] = aa_gpu->run(raw, rgb);
    } else if (aa_cpu) {
        slot.metrics["cpu_configure_ms"] = aa_cpu->configure(raw);
        aa_cpu->run(raw, rgb);
    } else if (gpu) {
        slot.metrics["gpu_configure_ms"] = gpu->configure(raw);
        slot.metrics["gpu_kernel_ms"] = gpu->run(raw, rgb);
    } else {
        int interpolation = cv::INTER_LINEAR_EXACT;
        if (preprocess == "cpu-area") interpolation = cv::INTER_AREA;
        if (preprocess == "cpu-cubic") interpolation = cv::INTER_CUBIC;
        if (preprocess == "cpu-lanczos") interpolation = cv::INTER_LANCZOS4;
        cv::resize(raw, resized, cv::Size(kImageSize, kImageSize), 0, 0, interpolation);
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    }
    slot.metrics["preprocess_ms"] = elapsed_ms(resize_start);
    const auto hash_begin = Clock::now();
    slot.metrics["rgb_fingerprint"] = fingerprint(rgb.data, rgb.total() * rgb.elemSize());
    const double rgb_hash_ms = elapsed_ms(hash_begin);
    slot.metrics["vision_start_ms"] = elapsed_ms(origin);
    const auto vision_start = Clock::now();
    vision.encode(rgb, slot.features);
    slot.metrics["vision_ms"] = elapsed_ms(vision_start);
    slot.metrics["vision_end_ms"] = elapsed_ms(origin);
    const auto features_hash_start = Clock::now();
    slot.metrics["visual_fingerprint"] = fingerprint(slot.features.data(), slot.features.size() * sizeof(float));
    slot.metrics["fingerprint_ms"] = rgb_hash_ms + elapsed_ms(features_hash_start);
    slot.metrics["status"] = "prepared";
    slot.metrics["ready_ms"] = elapsed_ms(origin);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 9) {
        std::cerr << "Usage: edgedoc_pipeline serial|pipeline cpu|gpu|cpu-area|cpu-cubic|cpu-lanczos|cpu-aa-cubic|gpu-aa-cubic|cpu-aa-lanczos|gpu-aa-lanczos MODEL_CONFIG REQUEST_JSON VISION_RKNN RESIZE_CL NEW_OUTPUT_DIR IMAGE...\n";
        return 2;
    }
    try {
        const std::string mode = argv[1], preprocess = argv[2];
        const std::array<std::string, 9> valid_preprocess = {"cpu", "gpu", "cpu-area", "cpu-cubic", "cpu-lanczos",
            "cpu-aa-cubic", "gpu-aa-cubic", "cpu-aa-lanczos", "gpu-aa-lanczos"};
        if ((mode != "serial" && mode != "pipeline") ||
            std::find(valid_preprocess.begin(), valid_preprocess.end(), preprocess) == valid_preprocess.end())
            throw std::runtime_error("invalid pipeline or preprocessing mode");
        const auto origin = Clock::now();
        const fs::path out = argv[7];
        if (!fs::create_directory(out)) throw std::runtime_error("output directory must be new");
        const auto consumer_cores = bind_current(4, 7);
        const auto request = read_request(argv[4]);
        const auto model_start = Clock::now();
        ResidentLanguage language(std::make_shared<LlmConfig>(argv[3]), request);
        const double language_load_ms = elapsed_ms(model_start);
        std::vector<std::string> images(argv + 8, argv + argc);
        SlotPool slots(mode == "serial" ? 1 : 2);
        std::promise<json> init_promise;
        auto init_future = init_promise.get_future();
        std::thread producer([&] {
            bool initialized = false;
            try {
                const auto cores = bind_current(0, 3);
                cv::setNumThreads(1);
                const auto before_vision = Clock::now();
                VisionEncoder vision(argv[5]);
                const double vision_load_ms = elapsed_ms(before_vision);
                const auto before_gpu = Clock::now();
                std::unique_ptr<edgedoc::MaliResize> gpu;
                std::unique_ptr<edgedoc::CpuAntialiasResize> aa_cpu;
                std::unique_ptr<edgedoc::GpuAntialiasResize> aa_gpu;
                const auto filter = preprocess.find("lanczos") != std::string::npos ?
                    edgedoc::ResizeFilter::Lanczos : edgedoc::ResizeFilter::Cubic;
                if (preprocess == "gpu") gpu = std::make_unique<edgedoc::MaliResize>(argv[6]);
                if (preprocess.rfind("cpu-aa-", 0) == 0) aa_cpu = std::make_unique<edgedoc::CpuAntialiasResize>(filter);
                if (preprocess.rfind("gpu-aa-", 0) == 0) aa_gpu = std::make_unique<edgedoc::GpuAntialiasResize>(argv[6], filter);
                init_promise.set_value({{"vision_load_ms", vision_load_ms}, {"preprocessor_load_ms", elapsed_ms(before_gpu)},
                    {"producer_cores", cores}, {"opencv_threads", cv::getNumThreads()}});
                initialized = true;
                cv::Mat rgb, resized;
                for (size_t i = 0; i < images.size(); ++i) {
                    const auto id = slots.acquire();
                    if (!id) break;
                    prepare_page(slots.at(*id), images[i], i + 1, vision, preprocess, gpu.get(), aa_cpu.get(), aa_gpu.get(), rgb, resized, origin);
                    slots.publish(*id);
                }
                slots.finish();
            } catch (...) {
                const auto error = std::current_exception();
                if (!initialized) init_promise.set_exception(error);
                slots.fail(error);
            }
        });
        int exit_status = 0;
        size_t next = 1, completed = 0, invalid = 0;
        try {
            auto init = init_future.get();
            init["language_load_ms"] = language_load_ms; init["consumer_cores"] = consumer_cores;
            init["mode"] = mode; init["preprocess"] = preprocess; init["slot_count"] = mode == "serial" ? 1 : 2;
            save_json(out / "init.json", init);
            while (const auto id = slots.take()) {
                auto& slot = slots.at(*id);
                if (slot.page != next++) throw std::runtime_error("pipeline output order mismatch");
                auto& row = slot.metrics;
                const auto base = out / ("page-" + std::to_string(slot.page));
                if (row["status"] == "invalid_image") {
                    ++invalid; exit_status = std::max(exit_status, 3);
                } else {
                    row["language_start_ms"] = elapsed_ms(origin);
                    auto result = language.recognize(slot.features);
                    row["language_end_ms"] = elapsed_ms(origin);
                    row.update(result.metrics);
                    if (row["status"] == "limit") exit_status = std::max(exit_status, 2);
                    save_text(base.string() + ".md", result.text);
                    save_json(base.string() + ".tokens.json", result.tokens);
                    ++completed;
                }
                row["finish_ms"] = elapsed_ms(origin);
                row["page_latency_ms"] = row["finish_ms"].get<double>() - row["prepare_start_ms"].get<double>();
                save_json(base.string() + ".json", row);
                std::cout << "PAGE " << slot.page << " " << row["status"] << std::endl;
                slots.release(*id);
            }
        } catch (...) {
            slots.cancel(); producer.join(); throw;
        }
        producer.join();
        if (next != images.size() + 1) throw std::runtime_error("missing pipeline output");
        save_json(out / "run.json", {{"mode", mode}, {"preprocess", preprocess}, {"completed", completed}, {"invalid", invalid},
            {"slot_peak", slots.peak()}, {"app_wall_ms", elapsed_ms(origin)}});
        return exit_status;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
