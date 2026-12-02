#pragma once
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace edgedoc {
// Identical to MNN greedy's strict > scan: ties select the lowest ID;
// an initial NaN keeps index 0, subsequent NaNs never replace a best score.
// Caller must provide at least one readable float, as the original sampler does.
inline int greedy_scalar(const float* logits, int n) {
    int best_id = 0;
    float best = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > best) { best = logits[i]; best_id = i; }
    }
    return best_id;
}

inline int greedy_scan(const float* logits, int n) {
#if defined(__aarch64__)
    // Four independent dependency chains. Each lane tracks its earliest max.
    // Ordered vector comparisons (not vmax) preserve the scalar NaN semantics.
    float best = logits[0];
    int best_id = 0;
    float32x4_t scores[4] = {vdupq_n_f32(best), vdupq_n_f32(best), vdupq_n_f32(best), vdupq_n_f32(best)};
    uint32x4_t ids[4] = {vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0)};
    const uint32_t lane_ids[] = {1, 2, 3, 4};
    uint32x4_t positions = vld1q_u32(lane_ids);
    int i = 1;
    for (; i <= n - 16; i += 16) {
        for (int k = 0; k < 4; ++k) {
            const float32x4_t values = vld1q_f32(logits + i + 4*k);
            const uint32x4_t indices = vaddq_u32(positions, vdupq_n_u32(4*k));
            const uint32x4_t greater = vcgtq_f32(values, scores[k]);
            scores[k] = vbslq_f32(greater, values, scores[k]);
            ids[k] = vbslq_u32(greater, indices, ids[k]);
        }
        positions = vaddq_u32(positions, vdupq_n_u32(16));
    }
    for (int k = 0; k < 4; ++k) {
        float candidates[4]; uint32_t indices[4];
        vst1q_f32(candidates, scores[k]); vst1q_u32(indices, ids[k]);
        for (int j = 0; j < 4; ++j) {
            const int id = static_cast<int>(indices[j]);
            if (candidates[j] > best || (candidates[j] == best && id < best_id)) {
                best = candidates[j]; best_id = id;
            }
        }
    }
    for (; i < n; ++i) if (logits[i] > best) { best = logits[i]; best_id = i; }
    return best_id;
#else
    return greedy_scalar(logits, n);
#endif
}
} // namespace edgedoc
