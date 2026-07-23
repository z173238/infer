#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#ifndef MAIR_DEFAULT_GDAL_LIB
#define MAIR_DEFAULT_GDAL_LIB "libgdal.so"
#endif

using GDALDatasetH = void*;
using GDALRasterBandH = void*;
using CPLErr = int;
static constexpr int GA_ReadOnly = 0;
static constexpr int GF_Read = 0;
static constexpr int GDT_Byte = 1;
static constexpr int GDT_Float32 = 6;
static constexpr int CE_None = 0;
static constexpr int GMF_ALL_VALID = 0x01;

struct SourceView {
    bool is_ram = false;
    const uint8_t* data = nullptr;
    int64_t h = 0;
    int64_t w = 0;
    int64_t stride0 = 0;
    int64_t stride1 = 0;
    const uint8_t* mask_data = nullptr;
    int64_t mask_stride0 = 0;
    int64_t mask_stride1 = 0;
    std::string path;
    bool has_nodata = false;
    double nodata = 0.0;
    bool use_mask = false;
    int mask_flags = 0;
};

struct Stats {
    bool has = false;
    double mn = 0.0;
    double mx = 1.0;
};

struct GdalApi {
    using GDALAllRegisterFn = void (*)();
    using GDALOpenFn = GDALDatasetH (*)(const char*, int);
    using GDALCloseFn = void (*)(GDALDatasetH);
    using GDALGetRasterBandFn = GDALRasterBandH (*)(GDALDatasetH, int);
    using GDALGetMaskFlagsFn = int (*)(GDALRasterBandH);
    using GDALGetMaskBandFn = GDALRasterBandH (*)(GDALRasterBandH);
    using GDALRasterIOFn = CPLErr (*)(GDALRasterBandH, int, int, int, int, int, void*, int, int, int, int, int);

    void* handle = nullptr;
    GDALAllRegisterFn GDALAllRegister = nullptr;
    GDALOpenFn GDALOpen = nullptr;
    GDALCloseFn GDALClose = nullptr;
    GDALGetRasterBandFn GDALGetRasterBand = nullptr;
    GDALGetMaskFlagsFn GDALGetMaskFlags = nullptr;
    GDALGetMaskBandFn GDALGetMaskBand = nullptr;
    GDALRasterIOFn GDALRasterIO = nullptr;

    ~GdalApi() {
#if defined(__linux__) || defined(__APPLE__)
        if (handle) dlclose(handle);
#endif
    }

    template <typename T>
    T sym(const char* name) {
#if defined(__linux__) || defined(__APPLE__)
        void* p = dlsym(handle, name);
        if (!p) throw std::runtime_error(std::string("Missing GDAL symbol: ") + name);
        return reinterpret_cast<T>(p);
#else
        (void)name;
        throw std::runtime_error("Dynamic GDAL loading is only implemented for Unix-like platforms");
#endif
    }

    static std::string dl_error() {
#if defined(__linux__) || defined(__APPLE__)
        const char* e = dlerror();
        return e ? std::string(e) : std::string();
#else
        return std::string();
#endif
    }

    static GdalApi& instance() {
        static GdalApi api;
        static std::once_flag once;
        static std::exception_ptr eptr;
        std::call_once(once, [&]() {
            try {
                api.open();
            } catch (...) {
                eptr = std::current_exception();
            }
        });
        if (eptr) std::rethrow_exception(eptr);
        return api;
    }

    void open() {
#if defined(__linux__) || defined(__APPLE__)
        std::vector<std::string> names;
        const char* env = std::getenv("MAIR_GDAL_LIBRARY_PATH");
        if (env && env[0]) names.emplace_back(env);
        names.emplace_back(MAIR_DEFAULT_GDAL_LIB);
        names.emplace_back("libgdal.so");
        names.emplace_back("libgdal.so.36");
        names.emplace_back("libgdal.so.35");
        names.emplace_back("libgdal.so.34");
        names.emplace_back("libgdal.so.33");
        names.emplace_back("libgdal.so.32");
        names.emplace_back("libgdal.so.31");
        names.emplace_back("libgdal.so.30");
        names.emplace_back("libgdal.so.29");
        names.emplace_back("libgdal.so.28");

        std::string last_error;
        for (const auto& n : names) {
            if (n.empty()) continue;
            handle = dlopen(n.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (handle) break;
            last_error = dl_error();
        }
        if (!handle) {
            throw std::runtime_error(
                "Cannot dlopen GDAL runtime library. Set MAIR_GDAL_LIBRARY_PATH to libgdal.so path. Last error: " + last_error
            );
        }
        GDALAllRegister = sym<GDALAllRegisterFn>("GDALAllRegister");
        GDALOpen = sym<GDALOpenFn>("GDALOpen");
        GDALClose = sym<GDALCloseFn>("GDALClose");
        GDALGetRasterBand = sym<GDALGetRasterBandFn>("GDALGetRasterBand");
        GDALGetMaskFlags = sym<GDALGetMaskFlagsFn>("GDALGetMaskFlags");
        GDALGetMaskBand = sym<GDALGetMaskBandFn>("GDALGetMaskBand");
        GDALRasterIO = sym<GDALRasterIOFn>("GDALRasterIO");
        GDALAllRegister();
#else
        throw std::runtime_error("Dynamic GDAL loading is only implemented for Unix-like platforms");
#endif
    }
};

struct GdalDatasetDeleter {
    void operator()(GDALDatasetH ds) const {
        if (ds) GdalApi::instance().GDALClose(ds);
    }
};

static void set_error(char* errbuf, int errbuf_size, const std::string& msg) {
    if (!errbuf || errbuf_size <= 0) return;
    std::snprintf(errbuf, static_cast<size_t>(errbuf_size), "%s", msg.c_str());
}

static inline bool is_nodata(double value, const SourceView& source) {
    if (!std::isfinite(value)) return true;
    if (!source.has_nodata) return false;
    const double tolerance = std::max(1e-12, std::abs(source.nodata) * 1e-12);
    return std::abs(value - source.nodata) <= tolerance;
}

static inline uint8_t normalize_value(float value, const Stats& stats, float local_min, float local_max) {
    float mn = stats.has ? static_cast<float>(stats.mn) : local_min;
    float mx = stats.has ? static_cast<float>(stats.mx) : local_max;
    float denom = mx - mn;
    if (denom < 1e-6f) denom = 1.0f;
    float out = (value - mn) / denom * 255.0f;
    if (out < 0.0f) out = 0.0f;
    if (out > 255.0f) out = 255.0f;
    return static_cast<uint8_t>(out + 0.5f);
}

static void reset_patch(std::vector<uint8_t>& patch, std::vector<uint8_t>& valid_mask) {
    std::fill(patch.begin(), patch.end(), static_cast<uint8_t>(0));
    std::fill(valid_mask.begin(), valid_mask.end(), static_cast<uint8_t>(0));
}

static void resize_area_ram_to_tile(
    const uint8_t* src,
    int64_t src_w,
    int64_t src_h,
    int64_t src_stride,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& patch,
    std::vector<uint8_t>& valid_mask,
    int tile_size,
    int paste_x,
    int paste_y,
    const SourceView& source
) {
    if (!src || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    const double scale_x = static_cast<double>(src_w) / static_cast<double>(dst_w);
    const double scale_y = static_cast<double>(src_h) / static_cast<double>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        const int ty = paste_y + dy;
        if (ty < 0 || ty >= tile_size) continue;
        const double sy0 = dy * scale_y;
        const double sy1 = (dy + 1) * scale_y;
        const int iy0 = std::max(0, static_cast<int>(std::floor(sy0)));
        const int iy1 = std::min(static_cast<int>(src_h), static_cast<int>(std::ceil(sy1)));

        for (int dx = 0; dx < dst_w; ++dx) {
            const int tx = paste_x + dx;
            if (tx < 0 || tx >= tile_size) continue;
            const double sx0 = dx * scale_x;
            const double sx1 = (dx + 1) * scale_x;
            const int ix0 = std::max(0, static_cast<int>(std::floor(sx0)));
            const int ix1 = std::min(static_cast<int>(src_w), static_cast<int>(std::ceil(sx1)));

            double weighted_sum = 0.0;
            double valid_area = 0.0;
            for (int yy = iy0; yy < iy1; ++yy) {
                const double wy = std::max(0.0, std::min(sy1, static_cast<double>(yy + 1)) - std::max(sy0, static_cast<double>(yy)));
                if (wy <= 0.0) continue;
                const uint8_t* row = src + static_cast<int64_t>(yy) * src_stride;
                for (int xx = ix0; xx < ix1; ++xx) {
                    const double wx = std::max(0.0, std::min(sx1, static_cast<double>(xx + 1)) - std::max(sx0, static_cast<double>(xx)));
                    const double weight = wx * wy;
                    if (weight <= 0.0 || is_nodata(static_cast<double>(row[xx]), source)) continue;
                    weighted_sum += static_cast<double>(row[xx]) * weight;
                    valid_area += weight;
                }
            }
            if (valid_area > 1e-12) {
                double value = weighted_sum / valid_area;
                value = std::max(0.0, std::min(255.0, value));
                const size_t offset = static_cast<size_t>(ty) * tile_size + tx;
                patch[offset] = static_cast<uint8_t>(value + 0.5);
                valid_mask[offset] = 1;
            }
        }
    }
}

static void resize_area_masked_ram_to_tile(
    const uint8_t* src,
    const uint8_t* src_mask,
    int64_t src_w,
    int64_t src_h,
    int64_t src_stride,
    int64_t mask_stride,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& patch,
    std::vector<uint8_t>& valid_mask,
    int tile_size,
    int paste_x,
    int paste_y,
    const SourceView& source
) {
    if (!src || !src_mask || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    const double scale_x = static_cast<double>(src_w) / static_cast<double>(dst_w);
    const double scale_y = static_cast<double>(src_h) / static_cast<double>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        const int ty = paste_y + dy;
        if (ty < 0 || ty >= tile_size) continue;
        const double sy0 = dy * scale_y;
        const double sy1 = (dy + 1) * scale_y;
        const int iy0 = std::max(0, static_cast<int>(std::floor(sy0)));
        const int iy1 = std::min(static_cast<int>(src_h), static_cast<int>(std::ceil(sy1)));

        for (int dx = 0; dx < dst_w; ++dx) {
            const int tx = paste_x + dx;
            if (tx < 0 || tx >= tile_size) continue;
            const double sx0 = dx * scale_x;
            const double sx1 = (dx + 1) * scale_x;
            const int ix0 = std::max(0, static_cast<int>(std::floor(sx0)));
            const int ix1 = std::min(static_cast<int>(src_w), static_cast<int>(std::ceil(sx1)));

            double weighted_sum = 0.0;
            double valid_area = 0.0;
            for (int yy = iy0; yy < iy1; ++yy) {
                const double wy = std::max(0.0, std::min(sy1, static_cast<double>(yy + 1)) - std::max(sy0, static_cast<double>(yy)));
                if (wy <= 0.0) continue;
                const uint8_t* row = src + static_cast<int64_t>(yy) * src_stride;
                const uint8_t* mask_row = src_mask + static_cast<int64_t>(yy) * mask_stride;
                for (int xx = ix0; xx < ix1; ++xx) {
                    const double wx = std::max(0.0, std::min(sx1, static_cast<double>(xx + 1)) - std::max(sx0, static_cast<double>(xx)));
                    const double weight = wx * wy;
                    if (
                        weight <= 0.0 ||
                        mask_row[xx] == 0 ||
                        is_nodata(static_cast<double>(row[xx]), source)
                    ) continue;
                    weighted_sum += static_cast<double>(row[xx]) * weight;
                    valid_area += weight;
                }
            }
            if (valid_area > 1e-12) {
                double value = weighted_sum / valid_area;
                value = std::max(0.0, std::min(255.0, value));
                const size_t offset = static_cast<size_t>(ty) * tile_size + tx;
                patch[offset] = static_cast<uint8_t>(value + 0.5);
                valid_mask[offset] = 1;
            }
        }
    }
}

static bool read_ram_window_to_u8(
    const SourceView& source,
    int64_t req_x,
    int64_t req_y,
    int64_t req_w,
    int64_t req_h,
    int tile_size,
    std::vector<uint8_t>& patch,
    std::vector<uint8_t>& valid_mask
) {
    reset_patch(patch, valid_mask);
    if (!source.data || source.h <= 0 || source.w <= 0 || req_w <= 0 || req_h <= 0) return false;
    if (source.stride1 != 1) {
        throw std::runtime_error("RAM source must be a contiguous uint8 grayscale array with pixel stride 1");
    }

    const int64_t act_x1 = std::max<int64_t>(0, std::min<int64_t>(req_x, source.w));
    const int64_t act_y1 = std::max<int64_t>(0, std::min<int64_t>(req_y, source.h));
    const int64_t act_x2 = std::max<int64_t>(0, std::min<int64_t>(req_x + req_w, source.w));
    const int64_t act_y2 = std::max<int64_t>(0, std::min<int64_t>(req_y + req_h, source.h));
    const int64_t act_w = act_x2 - act_x1;
    const int64_t act_h = act_y2 - act_y1;
    if (act_w <= 0 || act_h <= 0) return false;

    const double scale_x = static_cast<double>(tile_size) / static_cast<double>(req_w);
    const double scale_y = static_cast<double>(tile_size) / static_cast<double>(req_h);
    const int buf_w = std::max(1, static_cast<int>(act_w * scale_x));
    const int buf_h = std::max(1, static_cast<int>(act_h * scale_y));
    const int paste_x = std::max(0, static_cast<int>(std::round((act_x1 - req_x) * scale_x)));
    const int paste_y = std::max(0, static_cast<int>(std::round((act_y1 - req_y) * scale_y)));
    const uint8_t* src = source.data + act_y1 * source.stride0 + act_x1;

    if (source.use_mask) {
        if (!source.mask_data || source.mask_stride1 != 1) {
            throw std::runtime_error(
                "RAM source declares a mask but its mask buffer is unavailable"
            );
        }
        const uint8_t* src_mask =
            source.mask_data + act_y1 * source.mask_stride0 + act_x1;
        if (act_w == buf_w && act_h == buf_h) {
            for (int yy = 0; yy < buf_h; ++yy) {
                const int dst_y = paste_y + yy;
                if (dst_y < 0 || dst_y >= tile_size) continue;
                const uint8_t* row = src + static_cast<int64_t>(yy) * source.stride0;
                const uint8_t* mask_row =
                    src_mask + static_cast<int64_t>(yy) * source.mask_stride0;
                for (int xx = 0; xx < buf_w; ++xx) {
                    const int dst_x = paste_x + xx;
                    if (dst_x < 0 || dst_x >= tile_size) continue;
                    const uint8_t value = row[xx];
                    if (
                        mask_row[xx] == 0 ||
                        is_nodata(static_cast<double>(value), source)
                    ) continue;
                    const size_t offset =
                        static_cast<size_t>(dst_y) * tile_size + dst_x;
                    patch[offset] = value;
                    valid_mask[offset] = 1;
                }
            }
        } else {
            resize_area_masked_ram_to_tile(
                src, src_mask, act_w, act_h,
                source.stride0, source.mask_stride0,
                buf_w, buf_h, patch, valid_mask,
                tile_size, paste_x, paste_y, source
            );
        }
        return true;
    }

    // 无 mask RAM common path 保持原有循环，不增加 per-pixel 分支。
    if (act_w == buf_w && act_h == buf_h) {
        for (int yy = 0; yy < buf_h; ++yy) {
            const int dst_y = paste_y + yy;
            if (dst_y < 0 || dst_y >= tile_size) continue;
            const uint8_t* row = src + static_cast<int64_t>(yy) * source.stride0;
            for (int xx = 0; xx < buf_w; ++xx) {
                const int dst_x = paste_x + xx;
                if (dst_x < 0 || dst_x >= tile_size) continue;
                const uint8_t value = row[xx];
                if (is_nodata(static_cast<double>(value), source)) continue;
                const size_t offset = static_cast<size_t>(dst_y) * tile_size + dst_x;
                patch[offset] = value;
                valid_mask[offset] = 1;
            }
        }
    } else {
        resize_area_ram_to_tile(
            src, act_w, act_h, source.stride0, buf_w, buf_h,
            patch, valid_mask, tile_size, paste_x, paste_y, source
        );
    }
    return true;
}

static bool read_disk_window_to_u8(
    GDALRasterBandH band,
    GDALRasterBandH mask_band,
    const SourceView& source,
    const Stats& stats,
    int64_t req_x,
    int64_t req_y,
    int64_t req_w,
    int64_t req_h,
    int tile_size,
    std::vector<uint8_t>& patch,
    std::vector<uint8_t>& valid_mask,
    std::vector<float>& raw,
    std::vector<uint8_t>& raw_mask
) {
    reset_patch(patch, valid_mask);
    if (!band || req_w <= 0 || req_h <= 0) return false;

    const int64_t act_x1 = std::max<int64_t>(0, std::min<int64_t>(req_x, source.w));
    const int64_t act_y1 = std::max<int64_t>(0, std::min<int64_t>(req_y, source.h));
    const int64_t act_x2 = std::max<int64_t>(0, std::min<int64_t>(req_x + req_w, source.w));
    const int64_t act_y2 = std::max<int64_t>(0, std::min<int64_t>(req_y + req_h, source.h));
    const int64_t act_w = act_x2 - act_x1;
    const int64_t act_h = act_y2 - act_y1;
    if (act_w <= 0 || act_h <= 0) return false;

    const double scale_x = static_cast<double>(tile_size) / static_cast<double>(req_w);
    const double scale_y = static_cast<double>(tile_size) / static_cast<double>(req_h);
    const int buf_w = std::max(1, static_cast<int>(act_w * scale_x));
    const int buf_h = std::max(1, static_cast<int>(act_h * scale_y));
    const int paste_x = std::max(0, static_cast<int>(std::round((act_x1 - req_x) * scale_x)));
    const int paste_y = std::max(0, static_cast<int>(std::round((act_y1 - req_y) * scale_y)));

    raw.resize(static_cast<size_t>(buf_w) * static_cast<size_t>(buf_h));
    const CPLErr err = GdalApi::instance().GDALRasterIO(
        band, GF_Read,
        static_cast<int>(act_x1), static_cast<int>(act_y1),
        static_cast<int>(act_w), static_cast<int>(act_h),
        raw.data(), buf_w, buf_h, GDT_Float32, 0, 0
    );
    if (err != CE_None) return false;

    if (source.use_mask) {
        if (!mask_band) {
            throw std::runtime_error(
                "Source declares a non-trivial mask but its mask band is unavailable: " +
                source.path
            );
        }
        raw_mask.resize(static_cast<size_t>(buf_w) * static_cast<size_t>(buf_h));
        // C API 的尺寸转换默认使用最近邻，适合二值有效性 mask。
        const CPLErr mask_err = GdalApi::instance().GDALRasterIO(
            mask_band, GF_Read,
            static_cast<int>(act_x1), static_cast<int>(act_y1),
            static_cast<int>(act_w), static_cast<int>(act_h),
            raw_mask.data(), buf_w, buf_h, GDT_Byte, 0, 0
        );
        if (mask_err != CE_None) {
            throw std::runtime_error(
                "Failed to read source validity mask: " + source.path
            );
        }

        bool have_valid = false;
        float local_min = 0.0f;
        float local_max = 1.0f;
        if (!stats.has) {
            for (size_t index = 0; index < raw.size(); ++index) {
                if (raw_mask[index] == 0) continue;
                const float value = raw[index];
                if (is_nodata(static_cast<double>(value), source)) continue;
                if (!have_valid) {
                    local_min = local_max = value;
                    have_valid = true;
                } else {
                    local_min = std::min(local_min, value);
                    local_max = std::max(local_max, value);
                }
            }
            if (!have_valid) return true;
            if (!(local_max > local_min)) local_max = local_min + 1.0f;
        }

        for (int yy = 0; yy < buf_h; ++yy) {
            const int dst_y = paste_y + yy;
            if (dst_y < 0 || dst_y >= tile_size) continue;
            for (int xx = 0; xx < buf_w; ++xx) {
                const int dst_x = paste_x + xx;
                if (dst_x < 0 || dst_x >= tile_size) continue;
                const size_t source_offset = static_cast<size_t>(yy) * buf_w + xx;
                if (raw_mask[source_offset] == 0) continue;
                const float value = raw[source_offset];
                if (is_nodata(static_cast<double>(value), source)) continue;
                const size_t output_offset = static_cast<size_t>(dst_y) * tile_size + dst_x;
                patch[output_offset] = normalize_value(value, stats, local_min, local_max);
                valid_mask[output_offset] = 1;
            }
        }
        return true;
    }

    // GMF_ALL_VALID common path：不分配 mask buffer，不读取 mask，并保持原有
    // 归一化与像素循环，避免给普通输入增加 per-pixel 分支。
    bool have_valid = false;
    float local_min = 0.0f;
    float local_max = 1.0f;
    if (!stats.has) {
        for (float value : raw) {
            if (is_nodata(static_cast<double>(value), source)) continue;
            if (!have_valid) {
                local_min = local_max = value;
                have_valid = true;
            } else {
                local_min = std::min(local_min, value);
                local_max = std::max(local_max, value);
            }
        }
        if (!have_valid) return true;
        if (!(local_max > local_min)) local_max = local_min + 1.0f;
    }

    for (int yy = 0; yy < buf_h; ++yy) {
        const int dst_y = paste_y + yy;
        if (dst_y < 0 || dst_y >= tile_size) continue;
        for (int xx = 0; xx < buf_w; ++xx) {
            const int dst_x = paste_x + xx;
            if (dst_x < 0 || dst_x >= tile_size) continue;
            const float value = raw[static_cast<size_t>(yy) * buf_w + xx];
            if (is_nodata(static_cast<double>(value), source)) continue;
            const size_t offset = static_cast<size_t>(dst_y) * tile_size + dst_x;
            patch[offset] = normalize_value(value, stats, local_min, local_max);
            valid_mask[offset] = 1;
        }
    }
    return true;
}

struct PatchQuality {
    double coverage = 0.0;
    double stddev = 0.0;
};

static PatchQuality patch_quality(const std::vector<uint8_t>& patch, const std::vector<uint8_t>& valid_mask) {
    uint64_t count = 0;
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < patch.size(); ++i) {
        // 只有显式有效性掩膜决定覆盖范围；未声明 NoData 时 0 是合法像元。
        if (!valid_mask[i]) continue;
        const double value = static_cast<double>(patch[i]);
        ++count;
        sum += value;
        sum_sq += value * value;
    }
    PatchQuality result;
    result.coverage = patch.empty() ? 0.0 : static_cast<double>(count) / static_cast<double>(patch.size());
    if (count > 0) {
        const double mean = sum / static_cast<double>(count);
        result.stddev = std::sqrt(std::max(0.0, sum_sq / static_cast<double>(count) - mean * mean));
    }
    return result;
}

static void patch_to_float_tensor(const std::vector<uint8_t>& patch, float* dst) {
    constexpr float inv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < patch.size(); ++i) {
        dst[i] = static_cast<float>(patch[i]) * inv255;
    }
}

struct BatchView {
    const int64_t* tasks = nullptr;
    int64_t tasks_len = 0;
    const int64_t* indices = nullptr;
    int64_t batch_size = 0;
    float* image0 = nullptr;
    float* image1 = nullptr;
    int64_t* x_A = nullptr;
    int64_t* y_A = nullptr;
    uint8_t* valid = nullptr;
    int64_t* x_B = nullptr;
    int64_t* y_B = nullptr;
};

class FastTileContext {
public:
    FastTileContext(
        SourceView source0,
        SourceView source1,
        Stats stats0,
        Stats stats1,
        int tile_size,
        double resize_factor0,
        double resize_factor1,
        int num_threads,
        double min_coverage,
        double min_std
    )
        : source0_(std::move(source0)),
          source1_(std::move(source1)),
          stats0_(stats0),
          stats1_(stats1),
          tile_size_(tile_size),
          resize_factor0_(resize_factor0),
          resize_factor1_(resize_factor1),
          num_threads_(std::max(1, num_threads)),
          min_coverage_(std::max(0.0, std::min(1.0, min_coverage))),
          min_std_(std::max(0.0, min_std)) {
        if (tile_size_ <= 0) throw std::runtime_error("tile_size must be positive");
        if (resize_factor0_ <= 0.0 || resize_factor1_ <= 0.0) {
            throw std::runtime_error("resize factors must be positive");
        }
        if ((!source0_.is_ram || !source1_.is_ram)) {
            (void)GdalApi::instance();
        }

        threads_.reserve(static_cast<size_t>(num_threads_));
        try {
            for (int worker_id = 0; worker_id < num_threads_; ++worker_id) {
                threads_.emplace_back(&FastTileContext::worker_loop, this, worker_id);
            }
        } catch (...) {
            // std::thread 创建到一半失败时，必须先 join 已启动线程；否则
            // joinable thread 的析构会直接 std::terminate。
            shutdown();
            throw;
        }

        std::unique_lock<std::mutex> lock(state_mutex_);
        init_cv_.wait(lock, [&]() { return initialized_workers_ == num_threads_; });
        if (!worker_init_error_.empty()) {
            const std::string error = worker_init_error_;
            lock.unlock();
            shutdown();
            throw std::runtime_error(error);
        }
    }

    ~FastTileContext() {
        shutdown();
    }

    FastTileContext(const FastTileContext&) = delete;
    FastTileContext& operator=(const FastTileContext&) = delete;

    void make_batch(const BatchView& batch) {
        std::lock_guard<std::mutex> submit_guard(submit_mutex_);
        if (batch.batch_size < 0) throw std::runtime_error("batch size must be non-negative");
        if (batch.batch_size == 0) return;
        if (!batch.tasks || !batch.indices || !batch.image0 || !batch.image1 ||
            !batch.x_A || !batch.y_A || !batch.valid || !batch.x_B || !batch.y_B) {
            throw std::runtime_error("null pointer passed to mair_fast_tile_make_batch_ctx");
        }

        std::unique_lock<std::mutex> lock(state_mutex_);
        if (stopping_) throw std::runtime_error("native tile context is already stopping");
        batch_ = batch;
        next_index_.store(0, std::memory_order_relaxed);
        workers_remaining_ = num_threads_;
        batch_error_.clear();
        ++generation_;
        work_cv_.notify_all();
        done_cv_.wait(lock, [&]() { return workers_remaining_ == 0; });
        if (!batch_error_.empty()) throw std::runtime_error(batch_error_);
    }

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (!stopping_) {
                stopping_ = true;
                work_cv_.notify_all();
            }
        }
        for (auto& thread : threads_) {
            if (thread.joinable()) thread.join();
        }
        threads_.clear();
    }

private:
    struct WorkerResources {
        std::unique_ptr<void, GdalDatasetDeleter> dataset0{nullptr};
        std::unique_ptr<void, GdalDatasetDeleter> dataset1{nullptr};
        GDALRasterBandH band0 = nullptr;
        GDALRasterBandH band1 = nullptr;
        GDALRasterBandH mask_band0 = nullptr;
        GDALRasterBandH mask_band1 = nullptr;
        std::vector<uint8_t> patch0;
        std::vector<uint8_t> patch1;
        std::vector<uint8_t> valid0;
        std::vector<uint8_t> valid1;
        std::vector<float> raw0;
        std::vector<float> raw1;
        std::vector<uint8_t> raw_mask0;
        std::vector<uint8_t> raw_mask1;

        WorkerResources(const SourceView& source0, const SourceView& source1, int tile_size)
            : patch0(static_cast<size_t>(tile_size) * tile_size),
              patch1(static_cast<size_t>(tile_size) * tile_size),
              valid0(static_cast<size_t>(tile_size) * tile_size),
              valid1(static_cast<size_t>(tile_size) * tile_size) {
            if (!source0.is_ram) {
                GdalApi& gdal = GdalApi::instance();
                if (source0.path.empty()) throw std::runtime_error("source0 path is empty in DISK mode");
                dataset0.reset(gdal.GDALOpen(source0.path.c_str(), GA_ReadOnly));
                if (!dataset0) throw std::runtime_error("Cannot open source0: " + source0.path);
                band0 = gdal.GDALGetRasterBand(dataset0.get(), 1);
                if (!band0) throw std::runtime_error("Cannot get band 1 of source0: " + source0.path);
                const int actual_mask_flags = gdal.GDALGetMaskFlags(band0);
                const bool actual_use_mask = (actual_mask_flags & GMF_ALL_VALID) == 0;
                if (actual_mask_flags != source0.mask_flags || actual_use_mask != source0.use_mask) {
                    throw std::runtime_error("source0 mask metadata changed before native context initialization");
                }
                if (source0.use_mask) {
                    mask_band0 = gdal.GDALGetMaskBand(band0);
                    if (!mask_band0) throw std::runtime_error("Cannot get mask band of source0: " + source0.path);
                }
            }
            if (!source1.is_ram) {
                GdalApi& gdal = GdalApi::instance();
                if (source1.path.empty()) throw std::runtime_error("source1 path is empty in DISK mode");
                dataset1.reset(gdal.GDALOpen(source1.path.c_str(), GA_ReadOnly));
                if (!dataset1) throw std::runtime_error("Cannot open source1: " + source1.path);
                band1 = gdal.GDALGetRasterBand(dataset1.get(), 1);
                if (!band1) throw std::runtime_error("Cannot get band 1 of source1: " + source1.path);
                const int actual_mask_flags = gdal.GDALGetMaskFlags(band1);
                const bool actual_use_mask = (actual_mask_flags & GMF_ALL_VALID) == 0;
                if (actual_mask_flags != source1.mask_flags || actual_use_mask != source1.use_mask) {
                    throw std::runtime_error("source1 mask metadata changed before native context initialization");
                }
                if (source1.use_mask) {
                    mask_band1 = gdal.GDALGetMaskBand(band1);
                    if (!mask_band1) throw std::runtime_error("Cannot get mask band of source1: " + source1.path);
                }
            }
        }
    };

    void record_batch_error(const std::string& error) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (batch_error_.empty()) batch_error_ = error;
    }

    void process_one(WorkerResources& resources, int64_t output_index) {
        const int64_t task_index = batch_.indices[output_index];
        if (task_index < 0 || task_index >= batch_.tasks_len) {
            throw std::runtime_error("task index out of range");
        }

        // 四列任务已由 Python 的 CRS 层生成：y_A, x_A, y_B, x_B。
        // native 热路径不解释投影，也不再把 A 的坐标数值直接套入 B。
        const size_t task_offset = static_cast<size_t>(task_index) * 4;
        const int64_t y_A = batch_.tasks[task_offset + 0];
        const int64_t x_A = batch_.tasks[task_offset + 1];
        const int64_t y_B = batch_.tasks[task_offset + 2];
        const int64_t x_B = batch_.tasks[task_offset + 3];
        const int64_t read_w_A = std::max<int64_t>(1, static_cast<int64_t>(tile_size_ * resize_factor0_));
        const int64_t read_w_B = std::max<int64_t>(1, static_cast<int64_t>(tile_size_ * resize_factor1_));

        const bool read_ok0 = source0_.is_ram
            ? read_ram_window_to_u8(source0_, x_A, y_A, read_w_A, read_w_A, tile_size_, resources.patch0, resources.valid0)
            : read_disk_window_to_u8(resources.band0, resources.mask_band0, source0_, stats0_, x_A, y_A, read_w_A, read_w_A, tile_size_, resources.patch0, resources.valid0, resources.raw0, resources.raw_mask0);
        const bool read_ok1 = source1_.is_ram
            ? read_ram_window_to_u8(source1_, x_B, y_B, read_w_B, read_w_B, tile_size_, resources.patch1, resources.valid1)
            : read_disk_window_to_u8(resources.band1, resources.mask_band1, source1_, stats1_, x_B, y_B, read_w_B, read_w_B, tile_size_, resources.patch1, resources.valid1, resources.raw1, resources.raw_mask1);

        const size_t patch_size = static_cast<size_t>(tile_size_) * tile_size_;
        patch_to_float_tensor(resources.patch0, batch_.image0 + static_cast<size_t>(output_index) * patch_size);
        patch_to_float_tensor(resources.patch1, batch_.image1 + static_cast<size_t>(output_index) * patch_size);

        const PatchQuality quality0 = patch_quality(resources.patch0, resources.valid0);
        const PatchQuality quality1 = patch_quality(resources.patch1, resources.valid1);
        const bool quality_ok =
            quality0.coverage >= min_coverage_ && quality1.coverage >= min_coverage_ &&
            quality0.stddev >= min_std_ && quality1.stddev >= min_std_;

        batch_.x_A[output_index] = x_A;
        batch_.y_A[output_index] = y_A;
        batch_.x_B[output_index] = x_B;
        batch_.y_B[output_index] = y_B;
        batch_.valid[output_index] = (read_ok0 && read_ok1 && quality_ok) ? 1 : 0;
    }

    void worker_loop(int /*worker_id*/) noexcept {
        std::unique_ptr<WorkerResources> resources;
        std::string init_error;
        try {
            resources = std::make_unique<WorkerResources>(source0_, source1_, tile_size_);
        } catch (const std::exception& error) {
            init_error = error.what();
        } catch (...) {
            init_error = "Unknown native worker initialization error";
        }

        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (!init_error.empty() && worker_init_error_.empty()) worker_init_error_ = init_error;
            ++initialized_workers_;
            init_cv_.notify_all();
        }
        if (!resources) return;

        uint64_t seen_generation = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(state_mutex_);
                work_cv_.wait(lock, [&]() { return stopping_ || generation_ != seen_generation; });
                if (stopping_) return;
                seen_generation = generation_;
            }

            try {
                while (true) {
                    const int64_t output_index = next_index_.fetch_add(1, std::memory_order_relaxed);
                    if (output_index >= batch_.batch_size) break;
                    process_one(*resources, output_index);
                }
            } catch (const std::exception& error) {
                record_batch_error(error.what());
            } catch (...) {
                record_batch_error("Unknown native fast tile batch error");
            }

            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                --workers_remaining_;
                if (workers_remaining_ == 0) done_cv_.notify_one();
            }
        }
    }

    SourceView source0_;
    SourceView source1_;
    Stats stats0_;
    Stats stats1_;
    int tile_size_ = 0;
    double resize_factor0_ = 1.0;
    double resize_factor1_ = 1.0;
    int num_threads_ = 1;
    double min_coverage_ = 0.05;
    double min_std_ = 2.0;

    std::vector<std::thread> threads_;
    std::mutex submit_mutex_;
    std::mutex state_mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::condition_variable init_cv_;
    bool stopping_ = false;
    int initialized_workers_ = 0;
    int workers_remaining_ = 0;
    uint64_t generation_ = 0;
    std::atomic<int64_t> next_index_{0};
    BatchView batch_;
    std::string worker_init_error_;
    std::string batch_error_;
};

static SourceView make_source(
    const uint8_t* ram,
    int64_t h,
    int64_t w,
    int64_t stride0,
    int64_t stride1,
    int is_ram,
    const char* path,
    const uint8_t* ram_mask,
    int64_t mask_stride0,
    int64_t mask_stride1,
    int has_nodata,
    double nodata,
    int has_mask,
    int mask_flags
) {
    SourceView source;
    source.is_ram = is_ram != 0;
    source.data = ram;
    source.h = h;
    source.w = w;
    source.stride0 = stride0;
    source.stride1 = stride1;
    source.mask_data = ram_mask;
    source.mask_stride0 = mask_stride0;
    source.mask_stride1 = mask_stride1;
    source.path = path ? std::string(path) : std::string();
    source.has_nodata = has_nodata != 0;
    source.nodata = nodata;
    source.use_mask = has_mask != 0;
    source.mask_flags = source.is_ram ? 0 : mask_flags;
    if (source.is_ram && source.use_mask && !source.mask_data) {
        throw std::runtime_error(
            "RAM source mask metadata is present but its buffer is null"
        );
    }
    return source;
}

extern "C" void* mair_fast_tile_create_context(
    const uint8_t* src0_ram, int64_t src0_h, int64_t src0_w, int64_t src0_stride0, int64_t src0_stride1,
    int is_ram0, const char* path0,
    const uint8_t* src0_mask, int64_t src0_mask_stride0, int64_t src0_mask_stride1,
    const uint8_t* src1_ram, int64_t src1_h, int64_t src1_w, int64_t src1_stride0, int64_t src1_stride1,
    int is_ram1, const char* path1,
    const uint8_t* src1_mask, int64_t src1_mask_stride0, int64_t src1_mask_stride1,
    int tile_size,
    double resize_factor0, double resize_factor1,
    int64_t w_A, int64_t h_A, int64_t w_B, int64_t h_B,
    int has_stats0, double stats0_min, double stats0_max,
    int has_stats1, double stats1_min, double stats1_max,
    int has_nodata0, double nodata0,
    int has_nodata1, double nodata1,
    int has_mask0, int mask_flags0,
    int has_mask1, int mask_flags1,
    int num_threads,
    double min_coverage,
    double min_std,
    char* errbuf,
    int errbuf_size
) {
    try {
        if (errbuf && errbuf_size > 0) errbuf[0] = '\0';
        SourceView source0 = make_source(
            src0_ram, src0_h > 0 ? src0_h : h_A, src0_w > 0 ? src0_w : w_A,
            src0_stride0, src0_stride1, is_ram0, path0,
            src0_mask, src0_mask_stride0, src0_mask_stride1,
            has_nodata0, nodata0,
            has_mask0, mask_flags0
        );
        SourceView source1 = make_source(
            src1_ram, src1_h > 0 ? src1_h : h_B, src1_w > 0 ? src1_w : w_B,
            src1_stride0, src1_stride1, is_ram1, path1,
            src1_mask, src1_mask_stride0, src1_mask_stride1,
            has_nodata1, nodata1,
            has_mask1, mask_flags1
        );
        Stats stats0{has_stats0 != 0, stats0_min, stats0_max};
        Stats stats1{has_stats1 != 0, stats1_min, stats1_max};
        return new FastTileContext(
            std::move(source0), std::move(source1), stats0, stats1,
            tile_size, resize_factor0, resize_factor1, num_threads,
            min_coverage, min_std
        );
    } catch (const std::exception& error) {
        set_error(errbuf, errbuf_size, error.what());
        return nullptr;
    } catch (...) {
        set_error(errbuf, errbuf_size, "Unknown native fast tile context creation error");
        return nullptr;
    }
}

extern "C" int mair_fast_tile_make_batch_ctx(
    void* context,
    const int64_t* tasks,
    int64_t tasks_len,
    const int64_t* indices,
    int64_t batch_size,
    float* image0,
    float* image1,
    int64_t* x_A,
    int64_t* y_A,
    uint8_t* valid,
    int64_t* x_B,
    int64_t* y_B,
    char* errbuf,
    int errbuf_size
) {
    try {
        if (errbuf && errbuf_size > 0) errbuf[0] = '\0';
        if (!context) throw std::runtime_error("null native tile context");
        BatchView batch;
        batch.tasks = tasks;
        batch.tasks_len = tasks_len;
        batch.indices = indices;
        batch.batch_size = batch_size;
        batch.image0 = image0;
        batch.image1 = image1;
        batch.x_A = x_A;
        batch.y_A = y_A;
        batch.valid = valid;
        batch.x_B = x_B;
        batch.y_B = y_B;
        static_cast<FastTileContext*>(context)->make_batch(batch);
        return 0;
    } catch (const std::exception& error) {
        set_error(errbuf, errbuf_size, error.what());
        return 1;
    } catch (...) {
        set_error(errbuf, errbuf_size, "Unknown native fast tile batch error");
        return 2;
    }
}

extern "C" void mair_fast_tile_destroy_context(void* context) {
    delete static_cast<FastTileContext*>(context);
}
