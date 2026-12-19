// SORT: Simple Online and Realtime Tracking (Bewley et al., 2016).
// Each frame: predict every track forward, match predictions to the new
// detections by overlap, update the matched tracks, start tracks for unmatched
// detections, and drop tracks that have gone unmatched for too long.
#pragma once
#include <vector>

#include "box.hpp"
#include "kalman.hpp"

struct SortParams {
    int max_age = 1;             // frames a track may go unmatched before it is deleted
    int min_hits = 3;            // matches in a row before a track is reported
    double iou_threshold = 0.3;  // a match needs more overlap than this
};

struct TrackedBox {
    int id;   // stays the same for one object across frames; starts at 1
    Box box;
};

struct Match {
    int detection, track;
};

struct Association {
    std::vector<Match> matches;
    std::vector<int> unmatched_detections;
    std::vector<int> unmatched_tracks;
};

// Pairs detections with predicted track boxes so the total overlap is as large
// as possible, then rejects pairs that overlap less than the threshold.
Association associate(const std::vector<Box>& detections, const std::vector<Box>& predictions,
                      double iou_threshold);

class SortTracker {
public:
    explicit SortTracker(SortParams params = {}) : params_(params) {}

    // Call once per frame, including frames with no detections.
    // Returns the tracks reported for this frame, sorted by id.
    std::vector<TrackedBox> update(const std::vector<Box>& detections);

    int live_tracks() const { return static_cast<int>(tracks_.size()); }

private:
    struct Track {
        KalmanBoxFilter filter;
        int id;
        int time_since_update = 0;  // frames since the last matched detection
        int hit_streak = 0;         // matched frames in a row
    };

    SortParams params_;
    std::vector<Track> tracks_;
    int frame_count_ = 0;
    int next_id_ = 1;
};
