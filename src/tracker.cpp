#include "tracker.hpp"

#include <algorithm>
#include <cmath>

#include "hungarian.hpp"

Association associate(const std::vector<Box>& detections, const std::vector<Box>& predictions,
                      double iou_threshold) {
    const int n_det = static_cast<int>(detections.size());
    const int n_trk = static_cast<int>(predictions.size());
    Association result;

    std::vector<int> track_of_det(n_det, -1);
    std::vector<int> rejected;  // detections whose best pairing was too weak
    if (n_det > 0 && n_trk > 0) {
        std::vector<std::vector<double>> overlap(n_det, std::vector<double>(n_trk));
        std::vector<int> candidates_per_det(n_det, 0), candidates_per_trk(n_trk, 0);
        for (int d = 0; d < n_det; ++d) {
            for (int t = 0; t < n_trk; ++t) {
                overlap[d][t] = iou(detections[d], predictions[t]);
                if (overlap[d][t] > iou_threshold) {
                    ++candidates_per_det[d];
                    ++candidates_per_trk[t];
                }
            }
        }
        const int most_per_det = *std::max_element(candidates_per_det.begin(), candidates_per_det.end());
        const int most_per_trk = *std::max_element(candidates_per_trk.begin(), candidates_per_trk.end());

        if (most_per_det == 1 && most_per_trk == 1) {
            // Easy case: nobody has two possible partners, so the pairs above
            // the threshold are the answer and no optimisation is needed.
            for (int d = 0; d < n_det; ++d)
                for (int t = 0; t < n_trk; ++t)
                    if (overlap[d][t] > iou_threshold) track_of_det[d] = t;
        } else {
            // Contested case: the Hungarian algorithm minimises cost, so use
            // negative overlap to get the largest total overlap.
            std::vector<std::vector<double>> cost(n_det, std::vector<double>(n_trk));
            for (int d = 0; d < n_det; ++d)
                for (int t = 0; t < n_trk; ++t) cost[d][t] = -overlap[d][t];
            std::vector<int> assigned = hungarian(cost);
            // The best total can still contain a weak pair. Reject those.
            for (int d = 0; d < n_det; ++d) {
                if (assigned[d] < 0) continue;
                if (overlap[d][assigned[d]] < iou_threshold) {
                    rejected.push_back(d);
                    assigned[d] = -2;  // was paired, then rejected
                }
            }
            track_of_det = std::move(assigned);
        }
    }

    // Unmatched detections become new tracks in this order, which decides
    // their ids: first the ones that were never paired, then the rejected
    // ones. This is the order the reference implementation uses, so the ids
    // in the output files are identical to its ids.
    std::vector<char> track_used(n_trk, 0);
    for (int d = 0; d < n_det; ++d) {
        if (track_of_det[d] >= 0) {
            result.matches.push_back({d, track_of_det[d]});
            track_used[track_of_det[d]] = 1;
        } else if (track_of_det[d] == -1) {
            result.unmatched_detections.push_back(d);
        }
    }
    result.unmatched_detections.insert(result.unmatched_detections.end(), rejected.begin(), rejected.end());
    for (int t = 0; t < n_trk; ++t)
        if (!track_used[t]) result.unmatched_tracks.push_back(t);
    return result;
}

std::vector<TrackedBox> SortTracker::update(const std::vector<Box>& detections) {
    ++frame_count_;

    // 1. Predict every track one frame forward. Drop tracks whose state broke.
    std::vector<Box> predictions;
    std::vector<Track> alive;
    for (Track& t : tracks_) {
        const Box p = t.filter.predict();
        if (t.time_since_update > 0) t.hit_streak = 0;  // it missed the previous frame
        ++t.time_since_update;
        if (std::isnan(p.x1) || std::isnan(p.y1) || std::isnan(p.x2) || std::isnan(p.y2)) continue;
        predictions.push_back(p);
        alive.push_back(std::move(t));
    }
    tracks_ = std::move(alive);

    // 2. Match detections to predictions.
    const Association a = associate(detections, predictions, params_.iou_threshold);

    // 3. Correct matched tracks with their detection.
    for (const Match& m : a.matches) {
        Track& t = tracks_[m.track];
        t.filter.update(detections[m.detection]);
        t.time_since_update = 0;
        ++t.hit_streak;
    }

    // 4. Every unmatched detection starts a new track.
    for (int d : a.unmatched_detections) tracks_.push_back(Track{KalmanBoxFilter(detections[d]), next_id_++});

    // 5. Report tracks matched in this frame that have proved themselves:
    //    min_hits matches in a row, or any streak during the first min_hits
    //    frames of the video, where no track could have a long streak yet.
    std::vector<TrackedBox> reported;
    for (const Track& t : tracks_) {
        if (t.time_since_update < 1 &&
            (t.hit_streak >= params_.min_hits || frame_count_ <= params_.min_hits)) {
            reported.push_back({t.id, t.filter.box()});
        }
    }
    std::sort(reported.begin(), reported.end(),
              [](const TrackedBox& x, const TrackedBox& y) { return x.id < y.id; });

    // 6. Delete tracks that have been unmatched for too long.
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const Track& t) { return t.time_since_update > params_.max_age; }),
                  tracks_.end());
    return reported;
}
