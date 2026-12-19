// Kalman filter for one tracked box, as in the SORT paper (Bewley et al., 2016).
//
// State (7 numbers):   centre x, centre y, area, aspect ratio, and the speed of
//                      the first three. The aspect ratio is assumed constant.
// Measurement (4):     centre x, centre y, area, aspect ratio of a detection.
// Motion model:        constant velocity. Each frame, position += speed.
#pragma once
#include <Eigen/Dense>

#include "box.hpp"

class KalmanBoxFilter {
public:
    using State = Eigen::Matrix<double, 7, 1>;
    using StateCov = Eigen::Matrix<double, 7, 7>;
    using Measurement = Eigen::Matrix<double, 4, 1>;

    // Starts a filter on a first detection, with zero speed and high
    // uncertainty about that speed.
    explicit KalmanBoxFilter(const Box& first);

    // Moves the state one frame forward and returns the predicted box.
    Box predict();

    // Corrects the state with a matched detection.
    void update(const Box& detection);

    // The current best estimate as a box. Its numbers are NaN if the estimated
    // area has gone negative; the tracker removes such tracks.
    Box box() const;

    const State& state() const { return x_; }
    const StateCov& covariance() const { return P_; }

    // The only place that converts between the two box formats.
    static Measurement to_measurement(const Box& b);
    static Box to_box(const State& x);

private:
    State x_;
    StateCov P_;  // uncertainty of the state
};
