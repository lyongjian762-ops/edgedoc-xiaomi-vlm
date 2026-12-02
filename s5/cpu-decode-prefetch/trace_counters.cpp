// Diagnostic library only; never use this library for speed measurements.
#include <cstdint>
#include <cstdio>
extern "C" {
__attribute__((visibility("hidden"))) uint64_t edgedoc_fp32_single = 0;
__attribute__((visibility("hidden"))) uint64_t edgedoc_fp32_many = 0;
__attribute__((visibility("hidden"))) uint64_t edgedoc_fp16_single = 0;
__attribute__((visibility("hidden"))) uint64_t edgedoc_fp16_many = 0;
}

__attribute__((destructor)) static void report_counters() {
    std::fprintf(stderr, "EDGEDOC_Q4_TRACE fp32_single=%llu fp32_many=%llu fp16_single=%llu fp16_many=%llu\n",
                 static_cast<unsigned long long>(edgedoc_fp32_single), static_cast<unsigned long long>(edgedoc_fp32_many),
                 static_cast<unsigned long long>(edgedoc_fp16_single), static_cast<unsigned long long>(edgedoc_fp16_many));
}
