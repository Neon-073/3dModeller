#pragma once
#include <memory>
#include <string>
#include <vector>
#include "hand_tracker/hand_pose.h"
#include "hand_tracker/palm_detector.h"
#include "hand_tracker/types.h"

namespace ht {

// Palm detector + landmark model. Feed BGR frames, get hands with 21 landmarks.
class HandTracker {
public:
    // modelDir must contain the two ONNX files (see model/README.md).
    explicit HandTracker(const std::string& modelDir, int maxHands = 1,
                         float palmScore = 0.5f, float landmarkConf = 0.8f);
    std::vector<Hand> process(const cv::Mat& bgr);

private:
    PalmDetector palm_;
    HandPose pose_;
    int maxHands_;
};

}  // namespace ht
