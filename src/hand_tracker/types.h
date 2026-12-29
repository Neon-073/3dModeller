#pragma once
#include <array>
#include <opencv2/core.hpp>

namespace ht {

constexpr int kNumLandmarks = 21;

// MediaPipe hand landmark indices.
enum Landmark {
    WRIST = 0,
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP,
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP,
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP,
    RING_MCP, RING_PIP, RING_DIP, RING_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP
};

struct Hand {
    cv::Point2f boxTL, boxBR;                  // hand box, image pixels
    std::array<cv::Point3f, kNumLandmarks> lm;     // x,y in image pixels; z relative to wrist (same scale as x,y)
    std::array<cv::Point3f, kNumLandmarks> world;  // metric hand pose (metres), origin near hand centre
    float handedness = 0.f;                    // model output: 0 = left, 1 = right (unreliable on mirrored input)
    float score = 0.f;                         // landmark confidence 0..1
};

}  // namespace ht
