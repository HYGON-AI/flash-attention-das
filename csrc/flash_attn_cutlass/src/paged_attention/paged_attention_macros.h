// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_MACROS_H
#define PAGED_ATTENTION_MACROS_H

#include "paged_attention.h"

#define PAGED_ATTENTION_DISPATCHER(launcher_name) launcher_name<Kernel_traits>(kernel_params);

#define PA_DTYPE_BF16 0
#define PA_DTYPE_FP16 1
#define PA_DTYPE_E5M2 2
#define PA_DTYPE_E4M3 3
#define PA_DTYPE_INVALID -1

#define PA_LAYOUT_CUSTOM 0
#define PA_LAYOUT_BHSD 1
#define PA_LAYOUT_BSHD 2
#define PA_LAYOUT_INVALID -1

#define PA_USE_FIXED_PAGE_PARTITIONS 0

#define Data_Type_SWITCH(dtype, t, e, ...)                                                                             \
    [&] {                                                                                                              \
        if (dtype == torch::kBFloat16)                                                                                 \
        {                                                                                                              \
            using t = uint16_t;                                                                                        \
            constexpr int e = PA_DTYPE_BF16;                                                                           \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (dtype == torch::kFloat16)                                                                             \
        {                                                                                                              \
            using t = _Float16;                                                                                        \
            constexpr int e = PA_DTYPE_FP16;                                                                           \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (dtype == torch::kFloat8_e5m2)                                                                         \
        {                                                                                                              \
            using t = uint8_t;                                                                                         \
            constexpr int e = PA_DTYPE_E5M2;                                                                           \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (dtype == torch::kFloat8_e4m3fn)                                                                       \
        {                                                                                                              \
            using t = uint8_t;                                                                                         \
            constexpr int e = PA_DTYPE_E4M3;                                                                           \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TORCH_CHECK(false, "Data_Type_SWITCH: invalid dtype");                                                     \
        }                                                                                                              \
    }()

#define HEADSIZE_V_SWITCH(headsize, ...)                                                                               \
    [&] {                                                                                                              \
        if (headsize == 64)                                                                                            \
        {                                                                                                              \
            constexpr static int HEAD_SIZE_V = 64;                                                                     \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (headsize == 128)                                                                                      \
        {                                                                                                              \
            constexpr static int HEAD_SIZE_V = 128;                                                                    \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (headsize == 192)                                                                                      \
        {                                                                                                              \
            constexpr static int HEAD_SIZE_V = 192;                                                                    \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (headsize == 256)                                                                                      \
        {                                                                                                              \
            constexpr static int HEAD_SIZE_V = 256;                                                                    \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TORCH_CHECK(false, "HEADSIZE_V_SWITCH: invalid headsize");                                                 \
        }                                                                                                              \
    }()

#define LAYOUT_SWITCH(layout, LAYOUT, ...)                                                                             \
    [&] {                                                                                                              \
        if (layout == 0)                                                                                               \
        {                                                                                                              \
            constexpr int LAYOUT = 0;                                                                                  \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (layout == 1)                                                                                          \
        {                                                                                                              \
            constexpr int LAYOUT = 1;                                                                                  \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else if (layout == 2)                                                                                          \
        {                                                                                                              \
            constexpr int LAYOUT = 2;                                                                                  \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            TORCH_CHECK(false, "LAYOUT_SWITCH: invalid layout");                                                       \
        }                                                                                                              \
    }()

#endif // PAGED_ATTENTION_MACROS_H
