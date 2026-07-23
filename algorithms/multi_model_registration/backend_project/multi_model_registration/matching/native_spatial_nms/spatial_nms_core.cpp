#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <unordered_map>

extern "C" {

int mair_spatial_nms_presorted(
    const double* kpts0,
    int64_t* keep_indices,
    int64_t n,
    int grid_size,
    int max_pts_per_grid,
    int64_t* kept_count_out
) {
    try {
        if (!kpts0 || !keep_indices || !kept_count_out) return -1;
        if (n < 0 || grid_size <= 0 || max_pts_per_grid <= 0) return -2;

        kept_count_out[0] = 0;
        if (n == 0) return 0;

        // Match the legacy Python key definition:
        // grid_cols = floor(x / grid_size)
        // max_col = max(grid_cols) + 1
        // grid_id = grid_rows * max_col + grid_cols
        int64_t max_col = std::numeric_limits<int64_t>::min();
        for (int64_t i = 0; i < n; ++i) {
            const double x = kpts0[i * 2 + 0];
            if (!std::isfinite(x)) continue;
            const int64_t col = static_cast<int64_t>(std::floor(x / static_cast<double>(grid_size)));
            if (col > max_col) max_col = col;
        }
        if (max_col == std::numeric_limits<int64_t>::min()) return 0;
        max_col += 1;

        std::unordered_map<int64_t, int> grid_counts;
        grid_counts.reserve(static_cast<size_t>(n / 2 + 1024));

        int64_t kept = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double x = kpts0[i * 2 + 0];
            const double y = kpts0[i * 2 + 1];
            if (!std::isfinite(x) || !std::isfinite(y)) continue;

            const int64_t col = static_cast<int64_t>(std::floor(x / static_cast<double>(grid_size)));
            const int64_t row = static_cast<int64_t>(std::floor(y / static_cast<double>(grid_size)));
            const int64_t gid = row * max_col + col;

            auto it = grid_counts.find(gid);
            if (it == grid_counts.end()) {
                grid_counts.emplace(gid, 1);
                keep_indices[kept++] = i;
            } else {
                if (it->second < max_pts_per_grid) {
                    keep_indices[kept++] = i;
                }
                it->second += 1;
            }
        }

        kept_count_out[0] = kept;
        return 0;
    } catch (const std::exception&) {
        return -100;
    } catch (...) {
        return -101;
    }
}

} // extern "C"
