// ---------------------------------------------------------------------------
// Vector metrics
// Sum of squares, L2 norm, cosine similarity, largest difference.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

/**
 * ============================================================================
 * SECTION 8: Vector Metrics (Euclidean L2 Norm & Cosine Similarity)
 * ============================================================================
 */
double sum_squares(const float* v, size_t n) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) sum_sq += double(v[i]) * double(v[i]);
    return sum_sq;
}

float l2_norm(const float* v, size_t n) {
    return static_cast<float>(std::sqrt(sum_squares(v, n)));
}

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return float(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}
