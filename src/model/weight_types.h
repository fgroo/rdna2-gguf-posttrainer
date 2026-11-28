// ---------------------------------------------------------------------------
// Weight and layer enums
// Frozen-weight dtype and layer-schedule enums.
//
// Part of one translation unit: include via "rdna2_posttrainer.h".
// ---------------------------------------------------------------------------
#pragma once

enum FrozenWeightDtype : int {
    FROZEN_Q4_0 = 0,
    FROZEN_Q8_0 = 1
};

enum LayerScheduleType : int {
    LAYER_ATTN_GLOBAL = 0,
    LAYER_ATTN_LOCAL  = 1,
    LAYER_ATTN_GQA    = 2,
    LAYER_GDN         = 3
};

inline FrozenWeightDtype parse_frozen_dtype_str(const std::string& s) {
    if (s == "Q8_0" || s == "q8_0" || s == "INT8") return FROZEN_Q8_0;
    return FROZEN_Q4_0;
}

inline const char* frozen_dtype_name(FrozenWeightDtype dt) {
    return (dt == FROZEN_Q8_0) ? "Q8_0" : "Q4_0";
}
