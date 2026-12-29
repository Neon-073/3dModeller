#pragma once
#include <array>
#include <cmath>
#include "hand_tracker/types.h"

namespace ht {

// One Euro filter (Casiez et al.): smooth when still, responsive when moving.
class OneEuroFilter {
public:
    OneEuroFilter(double minCutoff = 1.0, double beta = 5.0, double dCutoff = 1.0)
        : minCutoff_(minCutoff), beta_(beta), dCutoff_(dCutoff) {}

    double filter(double x, double tSec) {
        if (!init_) {
            init_ = true; lastT_ = tSec; xHat_ = x; dxHat_ = 0.0;
            return x;
        }
        double dt = tSec - lastT_;
        if (dt <= 1e-6) dt = 1.0 / 30.0;
        lastT_ = tSec;
        const double dx = (x - xHat_) / dt;
        dxHat_ += alpha(dCutoff_, dt) * (dx - dxHat_);
        const double cutoff = minCutoff_ + beta_ * std::abs(dxHat_);
        xHat_ += alpha(cutoff, dt) * (x - xHat_);
        return xHat_;
    }
    void reset() { init_ = false; }

private:
    static double alpha(double cutoff, double dt) {
        const double tau = 1.0 / (2.0 * CV_PI * cutoff);
        return 1.0 / (1.0 + tau / dt);
    }
    double minCutoff_, beta_, dCutoff_;
    double lastT_ = 0, xHat_ = 0, dxHat_ = 0;
    bool init_ = false;
};

// Smooths all 21 landmarks of one hand. Works in normalised coordinates so the
// parameters do not depend on the camera resolution.
class LandmarkSmoother {
public:
    LandmarkSmoother(double minCutoff = 1.0, double beta = 5.0) {
        for (auto& f : filters_) f = OneEuroFilter(minCutoff, beta);
    }
    void apply(Hand& h, double tSec, const cv::Size& frame) {
        const double s = frame.width;   // x, y and z share one scale so z stays proportional
        for (int i = 0; i < kNumLandmarks; ++i) {
            h.lm[i].x = float(filters_[3 * i + 0].filter(h.lm[i].x / s, tSec) * s);
            h.lm[i].y = float(filters_[3 * i + 1].filter(h.lm[i].y / s, tSec) * s);
            h.lm[i].z = float(filters_[3 * i + 2].filter(h.lm[i].z / s, tSec) * s);
        }
    }
    void reset() { for (auto& f : filters_) f.reset(); }   // call when the hand is lost

private:
    std::array<OneEuroFilter, kNumLandmarks * 3> filters_;
};

}  // namespace ht
