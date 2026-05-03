#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>



namespace rmi {

class RMI_Dedup {
public:
    // Build from a sorted array that may contain duplicates.
    // Internally compresses to distinct keys + counts, trains on distinct only.
    void build(const std::vector<int64_t>& sorted_keys, int num_leaf_models = 0) {
=        distinct_keys_.clear();
        counts_.clear();
        for (size_t i = 0; i < sorted_keys.size(); ) {
            size_t j = i;
            while (j < sorted_keys.size() && sorted_keys[j] == sorted_keys[i]) ++j;
            distinct_keys_.push_back(sorted_keys[i]);
            counts_.push_back(static_cast<int32_t>(j - i));
            i = j;
        }
        n_ = static_cast<int>(distinct_keys_.size());
        if (n_ == 0) return;


        int nl = (num_leaf_models > 0) ? num_leaf_models : choose_leaves(n_);
        train(nl);
    }

    // Returns the number of times key appears (0 if absent).
    int count_key(int64_t key) const {
        if (n_ == 0) return 0;
        int p  = clamp(static_cast<int>(std::round(predict_pos(key))));
        int lo = std::max(0, p - max_error_);
        int hi = std::min(n_ - 1, p + max_error_);
        auto it = std::lower_bound(distinct_keys_.begin() + lo,
                                   distinct_keys_.begin() + hi + 1, key);
        if (it == distinct_keys_.begin() + hi + 1 || *it != key) return 0;
        return counts_[static_cast<size_t>(it - distinct_keys_.begin())];
    }

    bool find(int64_t key) const { return count_key(key) > 0; }

    // Total records (including duplicates) for all keys in [lo_key, hi_key].
    // Uses prefix sum for O(1) scan cost after two bounded model lookups.
    int64_t range_count(int64_t lo_key, int64_t hi_key) const {
        if (n_ == 0) return 0;

        // Find first distinct key >= lo_key
        int p_lo = clamp(static_cast<int>(std::round(predict_pos(lo_key))));
        int s_lo = std::max(0, p_lo - max_error_);
        int s_hi = std::min(n_ - 1, p_lo + max_error_);
        auto it_lo = std::lower_bound(distinct_keys_.begin() + s_lo,
                                      distinct_keys_.begin() + s_hi + 1, lo_key);
        if (it_lo == distinct_keys_.begin() + s_hi + 1)
            return 0; // lo_key is beyond the correction window — no keys in range
        int idx_lo = static_cast<int>(it_lo - distinct_keys_.begin());

        // Find first distinct key > hi_key
        int p_hi  = clamp(static_cast<int>(std::round(predict_pos(hi_key))));
        int s_lo2 = std::max(0, p_hi - max_error_);
        int s_hi2 = std::min(n_ - 1, p_hi + max_error_);
        auto it_hi = std::upper_bound(distinct_keys_.begin() + s_lo2,
                                      distinct_keys_.begin() + s_hi2 + 1, hi_key);
        int idx_hi = static_cast<int>(it_hi - distinct_keys_.begin());

        if (idx_hi <= idx_lo) return 0;

        // O(1) via prefix sum: total records in [idx_lo, idx_hi)
        return prefix_[idx_hi] - prefix_[idx_lo];
    }

    int  max_error()   const { return max_error_; }
    int  n_distinct()  const { return n_; }
    int  num_leaves()  const { return num_leaves_; }

    long model_bytes() const {
        return static_cast<long>(sizeof(LinearModel)) * (1 + num_leaves_)
             + static_cast<long>(n_) * sizeof(int64_t)        // distinct_keys_
             + static_cast<long>(n_) * sizeof(int32_t)        // counts_
             + static_cast<long>(n_ + 1) * sizeof(int64_t);   // prefix_
    }

private:
    struct LinearModel {
        double slope = 0.0, intercept = 0.0;
        inline double predict(int64_t key) const {
            return slope * static_cast<double>(key) + intercept;
        }
    };

    std::vector<int64_t>     distinct_keys_;
    std::vector<int32_t>     counts_;
    std::vector<int64_t>     prefix_;     // prefix_[i] = sum of counts_[0..i-1]
    int                      n_          = 0;
    int                      num_leaves_ = 0;
    int                      max_error_  = 0;
    LinearModel              root_;
    std::vector<LinearModel> leaf_models_;

    // Same heuristic as rmi.hpp: sqrt(n) floored to nearest 100, clamped.
    static int choose_leaves(int n) {
        int nl = static_cast<int>(std::sqrt(static_cast<double>(n)));
        return std::max(100, std::min(10000, (nl / 100) * 100));
    }

    // OLS fit mapping distinct_keys_[start..end) → [y0, y1].
    static LinearModel fit(const int64_t* keys, int n, double y0, double y1) {
        if (n <= 1) return {0.0, y0};
        double sum_x = 0, sum_y = 0, sum_xx = 0, sum_xy = 0;
        double N = static_cast<double>(n);
        for (int i = 0; i < n; ++i) {
            double x = static_cast<double>(keys[i]);
            double y = y0 + (y1 - y0) * (i / (N - 1.0));
            sum_x  += x;  sum_y  += y;
            sum_xx += x * x;  sum_xy += x * y;
        }
        double denom = N * sum_xx - sum_x * sum_x;
        if (std::abs(denom) < 1e-12) return {0.0, sum_y / N};
        double sl  = (N * sum_xy - sum_x * sum_y) / denom;
        double ic  = (sum_y - sl * sum_x) / N;
        return {sl, ic};
    }

    int root_predict_leaf(int64_t key) const {
        double pos  = root_.predict(key);
        int    leaf = static_cast<int>(pos / n_ * num_leaves_);
        return std::max(0, std::min(num_leaves_ - 1, leaf));
    }

    double predict_pos(int64_t key) const {
        return leaf_models_[root_predict_leaf(key)].predict(key);
    }

    inline int clamp(int p) const {
        return std::max(0, std::min(n_ - 1, p));
    }

    void train(int nl) {
        num_leaves_ = nl;
        leaf_models_.resize(nl);

        // Root model: maps key → position in [0, n_-1]
        root_ = fit(distinct_keys_.data(), n_, 0.0, static_cast<double>(n_ - 1));

        // Assign each distinct key to a leaf, fit leaf models
        std::vector<std::vector<int>> leaf_indices(nl);
        for (int i = 0; i < n_; ++i)
            leaf_indices[root_predict_leaf(distinct_keys_[i])].push_back(i);

        for (int l = 0; l < nl; ++l) {
            const auto& idx = leaf_indices[l];
            if (idx.empty()) { leaf_models_[l] = {0.0, 0.0}; continue; }
            int first = idx.front(), last = idx.back();
            leaf_models_[l] = fit(distinct_keys_.data() + first,
                                  static_cast<int>(idx.size()),
                                  static_cast<double>(first),
                                  static_cast<double>(last));
        }

        // Compute max_error over all distinct keys
        max_error_ = 0;
        for (int i = 0; i < n_; ++i) {
            int p   = clamp(static_cast<int>(std::round(predict_pos(distinct_keys_[i]))));
            int err = std::abs(p - i);
            if (err > max_error_) max_error_ = err;
        }

        // Build prefix sum: prefix_[i] = total records in distinct_keys_[0..i-1]
        prefix_.resize(n_ + 1);
        prefix_[0] = 0;
        for (int i = 0; i < n_; ++i)
            prefix_[i + 1] = prefix_[i] + counts_[i];
    }
};

} // namespace rmi
