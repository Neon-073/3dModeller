#include "hand_tracker/gesture.h"
#include <cmath>

namespace ht {

namespace {
float dist2d(const cv::Point3f& a, const cv::Point3f& b) { return std::hypot(a.x - b.x, a.y - b.y); }

float palmLength(const Hand& h) { return dist2d(h.lm[WRIST], h.lm[MIDDLE_MCP]); }

// A finger is extended when its tip is clearly farther from the wrist than its PIP joint.
bool extended(const Hand& h, int tip, int pip) {
    return dist2d(h.lm[WRIST], h.lm[tip]) > 1.1f * dist2d(h.lm[WRIST], h.lm[pip]);
}
}  // namespace

const char* toString(Gesture g) {
    switch (g) {
        case Gesture::Pinch: return "PINCH";
        case Gesture::OpenPalm: return "OPEN_PALM";
        case Gesture::Fist: return "FIST";
        case Gesture::ThumbsUp: return "THUMBS_UP";
        default: return "NONE";
    }
}

float GestureRecognizer::pinchRatio(const Hand& h) {
    const float pl = palmLength(h);
    return pl > 1e-3f ? dist2d(h.lm[THUMB_TIP], h.lm[INDEX_TIP]) / pl : 1e9f;
}

Gesture GestureRecognizer::update(const Hand& h) {
    const float ratio = pinchRatio(h);
    // Hysteresis: easy to hold, hard to flicker. Tune the two thresholds on your own hand/camera.
    if (pinching_) { if (ratio > 0.40f) pinching_ = false; }
    else           { if (ratio < 0.25f) pinching_ = true; }
    if (pinching_) return Gesture::Pinch;

    const int up = int(extended(h, INDEX_TIP, INDEX_PIP)) + int(extended(h, MIDDLE_TIP, MIDDLE_PIP)) +
                   int(extended(h, RING_TIP, RING_PIP)) + int(extended(h, PINKY_TIP, PINKY_PIP));
    // Thumb extended: tip farther from the pinky base than the thumb IP joint.
    const bool thumbOut = dist2d(h.lm[THUMB_TIP], h.lm[PINKY_MCP]) > 1.1f * dist2d(h.lm[THUMB_IP], h.lm[PINKY_MCP]);

    if (up == 4) return Gesture::OpenPalm;
    if (up == 0) {
        // Thumbs-up: thumb tip clearly above the knuckles (assumes an upright hand in the image).
        const bool thumbUp = thumbOut && h.lm[THUMB_TIP].y < h.lm[INDEX_MCP].y - 0.4f * palmLength(h);
        return thumbUp ? Gesture::ThumbsUp : Gesture::Fist;
    }
    return Gesture::None;
}

}  // namespace ht
