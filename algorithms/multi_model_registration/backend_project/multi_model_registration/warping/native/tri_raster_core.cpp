// -*- coding: utf-8 -*-
// Native TRI rasterization core for multi-modal-registration.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

static inline bool inside_triangle(
    double qx, double qy,
    double x0, double y0,
    double x1, double y1,
    double x2, double y2,
    double inv_den
) {
    const double l1 = ((y1 - y2) * (qx - x2) + (x2 - x1) * (qy - y2)) * inv_den;
    const double l2 = ((y2 - y0) * (qx - x2) + (x0 - x2) * (qy - y2)) * inv_den;
    const double l3 = 1.0 - l1 - l2;
    const double eps = -1e-9;
    return (l1 >= eps && l2 >= eps && l3 >= eps);
}

static inline void set_error(char* errbuf, int errbuf_size, const char* msg) {
    if (errbuf != nullptr && errbuf_size > 0) {
        std::snprintf(errbuf, static_cast<size_t>(errbuf_size), "%s", msg);
    }
}

extern "C" int mair_tri_rasterize_block(
    int bw,
    int bh,
    int block_x,
    int block_y,
    double scale_x,
    double scale_y,
    double min_rx,
    double min_ry,
    const double* triangles,   // [T, 3, 2]
    const double* transforms,  // [T, 2, 3]
    int triangle_count,
    const double* H,           // [3, 3], optional
    int has_H,
    int src_w,
    int src_h,
    float* map_x,              // [bh, bw]
    float* map_y,              // [bh, bw]
    char* errbuf,
    int errbuf_size
) {
    (void)src_w;
    (void)src_h;

    try {
        if (bw <= 0 || bh <= 0) {
            set_error(errbuf, errbuf_size, "Invalid block size");
            return 1;
        }
        if (map_x == nullptr || map_y == nullptr) {
            set_error(errbuf, errbuf_size, "Null output map pointer");
            return 2;
        }
        if (triangle_count > 0 && (triangles == nullptr || transforms == nullptr)) {
            set_error(errbuf, errbuf_size, "Null triangle or transform pointer");
            return 3;
        }
        if (std::abs(scale_x) < 1e-20 || std::abs(scale_y) < 1e-20) {
            set_error(errbuf, errbuf_size, "Invalid scale value");
            return 4;
        }

        const int total = bw * bh;
        for (int i = 0; i < total; ++i) {
            map_x[i] = -1.0f;
            map_y[i] = -1.0f;
        }

        for (int t = 0; t < triangle_count; ++t) {
            const double* tri = triangles + static_cast<size_t>(t) * 6;
            const double* trs = transforms + static_cast<size_t>(t) * 6;

            const double x0 = tri[0];
            const double y0 = tri[1];
            const double x1 = tri[2];
            const double y1 = tri[3];
            const double x2 = tri[4];
            const double y2 = tri[5];

            const double den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
            if (std::abs(den) < 1e-20) {
                continue;
            }
            const double inv_den = 1.0 / den;

            const double min_tx = std::floor(std::min(x0, std::min(x1, x2)));
            const double max_tx = std::ceil (std::max(x0, std::max(x1, x2)));
            const double min_ty = std::floor(std::min(y0, std::min(y1, y2)));
            const double max_ty = std::ceil (std::max(y0, std::max(y1, y2)));

            const double ox_a = (min_tx - min_rx) / scale_x - block_x;
            const double ox_b = (max_tx - min_rx) / scale_x - block_x;
            const double oy_a = (min_ty - min_ry) / scale_y - block_y;
            const double oy_b = (max_ty - min_ry) / scale_y - block_y;

            int lx0 = static_cast<int>(std::floor(std::min(ox_a, ox_b))) - 1;
            int lx1 = static_cast<int>(std::ceil (std::max(ox_a, ox_b))) + 1;
            int ly0 = static_cast<int>(std::floor(std::min(oy_a, oy_b))) - 1;
            int ly1 = static_cast<int>(std::ceil (std::max(oy_a, oy_b))) + 1;

            if (lx1 < 0 || ly1 < 0 || lx0 >= bw || ly0 >= bh) {
                continue;
            }

            lx0 = std::max(lx0, 0);
            ly0 = std::max(ly0, 0);
            lx1 = std::min(lx1, bw - 1);
            ly1 = std::min(ly1, bh - 1);

            const double m00 = trs[0];
            const double m01 = trs[1];
            const double m02 = trs[2];
            const double m10 = trs[3];
            const double m11 = trs[4];
            const double m12 = trs[5];

            for (int yy = ly0; yy <= ly1; ++yy) {
                const double qy = (static_cast<double>(block_y + yy) * scale_y) + min_ry;
                const int row_off = yy * bw;
                for (int xx = lx0; xx <= lx1; ++xx) {
                    const double qx = (static_cast<double>(block_x + xx) * scale_x) + min_rx;
                    if (!inside_triangle(qx, qy, x0, y0, x1, y1, x2, y2, inv_den)) {
                        continue;
                    }
                    const int idx = row_off + xx;
                    const double sx = m00 * qx + m01 * qy + m02;
                    const double sy = m10 * qx + m11 * qy + m12;
                    map_x[idx] = static_cast<float>(sx);
                    map_y[idx] = static_cast<float>(sy);
                }
            }
        }

        if (has_H && H != nullptr) {
            for (int yy = 0; yy < bh; ++yy) {
                const double qy = (static_cast<double>(block_y + yy) * scale_y) + min_ry;
                const int row_off = yy * bw;
                for (int xx = 0; xx < bw; ++xx) {
                    const int idx = row_off + xx;
                    if (map_x[idx] != -1.0f) {
                        continue;
                    }
                    const double qx = (static_cast<double>(block_x + xx) * scale_x) + min_rx;
                    const double w = H[6] * qx + H[7] * qy + H[8];
                    if (std::abs(w) < 1e-20) {
                        continue;
                    }
                    const double sx = (H[0] * qx + H[1] * qy + H[2]) / w;
                    const double sy = (H[3] * qx + H[4] * qy + H[5]) / w;
                    map_x[idx] = static_cast<float>(sx);
                    map_y[idx] = static_cast<float>(sy);
                }
            }
        }

        if (errbuf != nullptr && errbuf_size > 0) {
            errbuf[0] = '\0';
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(errbuf, errbuf_size, e.what());
        return 100;
    } catch (...) {
        set_error(errbuf, errbuf_size, "Unknown native TRI rasterizer error");
        return 101;
    }
}
