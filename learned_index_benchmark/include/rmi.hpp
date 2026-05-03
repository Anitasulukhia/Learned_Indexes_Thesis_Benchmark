#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>


namespace rmi {

struct LinearModel {
    double slope     = 0.0;
    double intercept = 0.0;
    inline double predict(int64_t key) const {
        return slope * static_cast<double>(key) + intercept;
    }
};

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
    double slope     = (N * sum_xy - sum_x * sum_y) / denom;
    double intercept = (sum_y - slope * sum_x) / N;
    return {slope, intercept};
}

class RMI {
public:
    // Default buffer capacity: merge + retrain after this many buffered inserts.
    // Chosen as sqrt(n) at build time (see build()), but can be overridden.
    static constexpr int DEFAULT_BUFFER_CAPACITY = 1000;

    // Trains the two-level model on a sorted key set.
    // Makes an owned copy of sorted_keys so the caller's vector can go out of
    // scope without affecting the index.
    void build(const std::vector<int64_t>& sorted_keys,
               int num_leaf_models,
               int buffer_capacity = DEFAULT_BUFFER_CAPACITY) {
        keys_            = sorted_keys;   // owned copy
        buffer_capacity_ = buffer_capacity;
        merge_count_     = 0;
        insert_buffer_.clear();
        delete_buffer_.clear();
        train(num_leaf_models);
    }

    // Inserts key into the sorted insert buffer.
    // When the buffer reaches buffer_capacity_, a flush() is triggered:
    // the buffer is merged into the main sorted array and the model is
    // retrained.  This amortises retraining cost over many inserts.
    void insert(int64_t key) {
        auto pos = std::lower_bound(insert_buffer_.begin(),
                                    insert_buffer_.end(), key);
        insert_buffer_.insert(pos, key);

        if (static_cast<int>(insert_buffer_.size()) >= buffer_capacity_)
            flush();
    }

    // Marks key as deleted via a tombstone in the delete buffer.
    // The key becomes immediately invisible to find() / range_count().
    // If the key is still in the insert buffer it is cancelled there instead.
    // Physical removal from the main array happens during the next flush().
    void remove(int64_t key) {
        // Cancel a buffered insert if present (net effect: key was never here)
        auto it = std::lower_bound(insert_buffer_.begin(),
                                   insert_buffer_.end(), key);
        if (it != insert_buffer_.end() && *it == key) {
            insert_buffer_.erase(it);
            return;
        }
        // Otherwise record a tombstone in the delete buffer
        auto pos = std::lower_bound(delete_buffer_.begin(),
                                    delete_buffer_.end(), key);
        if (pos == delete_buffer_.end() || *pos != key)
            delete_buffer_.insert(pos, key);
    }

    // Three-layer lookup: delete buffer → insert buffer → learned index.
    bool find(int64_t key) const {
        // 1. Tombstone check — key has been deleted
        if (std::binary_search(delete_buffer_.begin(),
                                delete_buffer_.end(), key))
            return false;

        // 2. Insert buffer check — key arrived but not yet merged into index
        if (std::binary_search(insert_buffer_.begin(),
                                insert_buffer_.end(), key))
            return true;

        // 3. Learned index on the main sorted array
        if (n_ == 0) return false;
        int p  = clamp(static_cast<int>(std::round(predict_pos(key))));
        int lo = std::max(0, p - max_error_);
        int hi = std::min(n_ - 1, p + max_error_);
        auto it = std::lower_bound(keys_.begin() + lo,
                                   keys_.begin() + hi + 1, key);
        return it != keys_.begin() + hi + 1 && *it == key;
    }

    // Returns the total number of times key appears (>1 when duplicates are stored).
    // Uses predict_pos to find the window, so the search is bounded by max_error —
    // which grows with duplication factor, making this the key cost driver.
    int count_key(int64_t key) const {
        if (std::binary_search(delete_buffer_.begin(),
                                delete_buffer_.end(), key))
            return 0;

        int count = 0;

        // Insert buffer (sorted, may contain duplicates)
        {
            auto lo = std::lower_bound(insert_buffer_.begin(),
                                       insert_buffer_.end(), key);
            auto hi = std::upper_bound(insert_buffer_.begin(),
                                       insert_buffer_.end(), key);
            count += static_cast<int>(hi - lo);
        }

        // Main sorted array: predict position, search ±max_error for all copies.
        // max_error is computed to span from the first to last occurrence of every
        // key, so this window is guaranteed to contain ALL duplicates.
        if (n_ > 0) {
            int p  = clamp(static_cast<int>(std::round(predict_pos(key))));
            int lo = std::max(0, p - max_error_);
            int hi = std::min(n_ - 1, p + max_error_);
            auto it_lo = std::lower_bound(keys_.begin() + lo,
                                          keys_.begin() + hi + 1, key);
            auto it_hi = std::upper_bound(keys_.begin() + lo,
                                          keys_.begin() + hi + 1, key);
            count += static_cast<int>(it_hi - it_lo);
        }

        return count;
    }

    // Counts keys in [lo_key, hi_key] across main index + insert buffer,
    // subtracting any tombstoned keys in that range.
    int range_count(int64_t lo_key, int64_t hi_key) const {
        int count = 0;

        // Count from main learned index
        if (n_ > 0) {
            int p_lo      = clamp(static_cast<int>(std::round(predict_pos(lo_key))));
            int search_lo = std::max(0, p_lo - max_error_);
            int search_hi = std::min(n_ - 1, p_lo + max_error_);
            auto it_lo = std::lower_bound(keys_.begin() + search_lo,
                                          keys_.begin() + search_hi + 1, lo_key);
            if (it_lo != keys_.begin() + search_hi + 1) {
                int p_hi       = clamp(static_cast<int>(std::round(predict_pos(hi_key))));
                int search_lo2 = std::max(0, p_hi - max_error_);
                int search_hi2 = std::min(n_ - 1, p_hi + max_error_);
                auto it_hi = std::upper_bound(keys_.begin() + search_lo2,
                                              keys_.begin() + search_hi2 + 1, hi_key);
                count += std::max(0, (int)(it_hi - it_lo));
            }
        }

        // Add buffered keys in range (not yet merged into main array)
        {
            auto ib_lo = std::lower_bound(insert_buffer_.begin(),
                                          insert_buffer_.end(), lo_key);
            auto ib_hi = std::upper_bound(insert_buffer_.begin(),
                                          insert_buffer_.end(), hi_key);
            count += static_cast<int>(ib_hi - ib_lo);
        }

        // Subtract tombstoned keys in range
        {
            auto db_lo = std::lower_bound(delete_buffer_.begin(),
                                          delete_buffer_.end(), lo_key);
            auto db_hi = std::upper_bound(delete_buffer_.begin(),
                                          delete_buffer_.end(), hi_key);
            count -= static_cast<int>(db_hi - db_lo);
        }

        return std::max(0, count);
    }

    // Explicitly merge the insert buffer into the main sorted array, apply
    // tombstones, and retrain the model.  Called automatically when the buffer
    // reaches buffer_capacity_, but can also be called manually (e.g. at the
    // end of a bulk-insert phase to finalise the index).
    void flush() {
        if (insert_buffer_.empty() && delete_buffer_.empty()) return;

        // Merge insert_buffer_ into keys_ (both are sorted)
        std::vector<int64_t> merged;
        merged.reserve(keys_.size() + insert_buffer_.size());
        std::merge(keys_.begin(), keys_.end(),
                   insert_buffer_.begin(), insert_buffer_.end(),
                   std::back_inserter(merged));
        insert_buffer_.clear();

        // Apply tombstones: remove deleted keys from the merged array
        if (!delete_buffer_.empty()) {
            std::vector<int64_t> cleaned;
            cleaned.reserve(merged.size());
            for (int64_t k : merged)
                if (!std::binary_search(delete_buffer_.begin(),
                                        delete_buffer_.end(), k))
                    cleaned.push_back(k);
            keys_ = std::move(cleaned);
            delete_buffer_.clear();
        } else {
            keys_ = std::move(merged);
        }

        // Recompute num_leaves to match the grown dataset.
        // Using the same heuristic as build() — sqrt(n) rounded to nearest 100,
        // clamped to [100, 10000].  Without this, a model built on 700K keys
        // (800 leaves) would keep 800 leaves even after absorbing 300K more,
        // leaving 1M keys indexed by too few models and inflating max_error.
        train(choose_leaves(keys_.size()));
        ++merge_count_;
    }

    int  max_error()        const { return max_error_; }
    int  num_leaves()       const { return num_leaves_; }
    int  key_count()        const { return n_; }
    int  buffer_size()      const { return static_cast<int>(insert_buffer_.size()); }
    int  buffer_capacity()  const { return buffer_capacity_; }
    int  merge_count()      const { return merge_count_; }

    // Total memory footprint:
    //   model weights  (root + leaf linear models)
    //   + owned sorted keys array
    //   + insert buffer
    //   + delete buffer (tombstones)
    long model_bytes() const {
        return static_cast<long>(sizeof(LinearModel)) * (1 + num_leaves_)
             + static_cast<long>(keys_.size())          * sizeof(int64_t)
             + static_cast<long>(insert_buffer_.size()) * sizeof(int64_t)
             + static_cast<long>(delete_buffer_.size()) * sizeof(int64_t);
    }

private:
    std::vector<int64_t>     keys_;           // owned sorted array
    int                      n_          = 0;
    int                      num_leaves_ = 0;
    int                      max_error_  = 0;
    LinearModel              root_;
    std::vector<LinearModel> leaf_models_;

    std::vector<int64_t>     insert_buffer_;  // sorted, pending inserts
    std::vector<int64_t>     delete_buffer_;  // sorted tombstones
    int                      buffer_capacity_ = DEFAULT_BUFFER_CAPACITY;
    int                      merge_count_     = 0;


    // Compute the appropriate leaf count for n keys:
    //   sqrt(n) rounded down to the nearest 100, clamped to [100, 10000].
    // Matches the heuristic used in both benchmark executables so that
    // flush() automatically scales leaf count as the dataset grows.
    static int choose_leaves(size_t n) {
        int nl = static_cast<int>(std::sqrt(static_cast<double>(n)));
        return std::max(100, std::min(10000, (nl / 100) * 100));
    }

    // Retrain the two-level model on the current keys_ array.
    void train(int num_leaf_models) {
        n_          = static_cast<int>(keys_.size());
        num_leaves_ = num_leaf_models;
        if (n_ == 0) { max_error_ = 0; return; }

        leaf_models_.resize(num_leaf_models);
        root_ = fit(keys_.data(), n_, 0.0, static_cast<double>(n_ - 1));

        std::vector<std::vector<int>> leaf_indices(num_leaf_models);
        for (int i = 0; i < n_; ++i) {
            int leaf = root_predict_leaf(keys_[i]);
            leaf_indices[leaf].push_back(i);
        }
        for (int l = 0; l < num_leaf_models; ++l) {
            const auto& idx = leaf_indices[l];
            if (idx.empty()) { leaf_models_[l] = {0.0, 0.0}; continue; }
            int first = idx.front(), last = idx.back();
            leaf_models_[l] = fit(keys_.data() + first,
                                  static_cast<int>(idx.size()),
                                  static_cast<double>(first),
                                  static_cast<double>(last));
        }

        max_error_ = 0;
        for (int i = 0; i < n_; ++i) {
            int p   = clamp(static_cast<int>(std::round(predict_pos(keys_[i]))));
            int err = std::abs(p - i);
            if (err > max_error_) max_error_ = err;
        }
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
};

} // namespace rmi
