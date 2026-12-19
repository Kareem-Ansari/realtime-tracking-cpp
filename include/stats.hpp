// Collects timings and reports their median and 95th percentile.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

class Series {
public:
    void add(double value) { values_.push_back(value); }
    std::size_t count() const { return values_.size(); }
    double median() const { return percentile(0.50); }
    double p95() const { return percentile(0.95); }

private:
    // Nearest-rank percentile on a sorted copy. 0 if there are no values.
    double percentile(double q) const {
        if (values_.empty()) return 0.0;
        std::vector<double> sorted = values_;
        std::sort(sorted.begin(), sorted.end());
        const std::size_t rank = static_cast<std::size_t>(q * (sorted.size() - 1) + 0.5);
        return sorted[rank];
    }
    std::vector<double> values_;
};
