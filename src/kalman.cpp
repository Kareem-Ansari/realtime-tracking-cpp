#include "kalman.hpp"

#include <cmath>

namespace {
using M7 = Eigen::Matrix<double, 7, 7>;
using M4 = Eigen::Matrix<double, 4, 4>;
using M47 = Eigen::Matrix<double, 4, 7>;
using M74 = Eigen::Matrix<double, 7, 4>;

// The matrices are the same for every track, so they are built once.

// F: how the state changes in one frame. Position rows add the matching speed.
M7 make_F() {
    M7 F = M7::Identity();
    F(0, 4) = 1;  // x    += x speed
    F(1, 5) = 1;  // y    += y speed
    F(2, 6) = 1;  // area += area speed
    return F;
}

// H: which parts of the state a detection measures (the first four).
M47 make_H() {
    M47 H = M47::Zero();
    H.block<4, 4>(0, 0) = M4::Identity();
    return H;
}

// Noise settings below follow the reference implementation (abewley/sort).

// Q: how much the true motion can drift from the model per frame. Speeds are
// trusted to change slowly, the area speed slowest of all.
M7 make_Q() {
    M7 Q = M7::Identity();
    Q(4, 4) = 0.01;
    Q(5, 5) = 0.01;
    Q(6, 6) = 0.0001;
    return Q;
}

// R: how noisy a detection is. Area and aspect ratio are trusted less than the centre.
M4 make_R() {
    M4 R = M4::Identity();
    R(2, 2) = 10;
    R(3, 3) = 10;
    return R;
}

const M7 F = make_F();
const M47 H = make_H();
const M7 Q = make_Q();
const M4 R = make_R();
}  // namespace

KalmanBoxFilter::Measurement KalmanBoxFilter::to_measurement(const Box& b) {
    const double w = b.x2 - b.x1, h = b.y2 - b.y1;
    Measurement z;
    z << b.x1 + w / 2, b.y1 + h / 2, w * h, w / h;
    return z;
}

Box KalmanBoxFilter::to_box(const State& x) {
    // area = w * h and ratio = w / h, so w = sqrt(area * ratio).
    const double w = std::sqrt(x(2) * x(3));
    const double h = x(2) / w;
    return Box{x(0) - w / 2, x(1) - h / 2, x(0) + w / 2, x(1) + h / 2};
}

KalmanBoxFilter::KalmanBoxFilter(const Box& first) {
    x_.setZero();
    x_.head<4>() = to_measurement(first);
    // Position is known to about a detection's accuracy; speed is unknown, so
    // its uncertainty starts very large and the first updates set it.
    P_ = StateCov::Identity() * 10.0;
    P_(4, 4) = P_(5, 5) = P_(6, 6) = 10000.0;
}

Box KalmanBoxFilter::predict() {
    // A shrinking box must not reach a negative area: stop the shrinking instead.
    if (x_(2) + x_(6) <= 0) x_(6) = 0;
    x_ = F * x_;
    P_ = F * P_ * F.transpose() + Q;
    return box();
}

void KalmanBoxFilter::update(const Box& detection) {
    const Measurement y = to_measurement(detection) - H * x_;  // how far off the prediction was
    const M4 S = H * P_ * H.transpose() + R;                   // uncertainty of that difference
    const M74 K = P_ * H.transpose() * S.inverse();            // how much to trust the detection
    x_ += K * y;
    // Joseph form of the covariance update. Longer than (I - KH)P, but it
    // keeps P symmetric when rounding errors build up over many frames.
    const M7 I_KH = M7::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R * K.transpose();
}

Box KalmanBoxFilter::box() const { return to_box(x_); }
