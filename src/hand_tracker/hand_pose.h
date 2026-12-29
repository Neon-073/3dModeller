#pragma once
#include <optional>
#include <string>
#include <vector>
#include <opencv2/dnn.hpp>
#include "hand_tracker/palm_detector.h"
#include "hand_tracker/types.h"

namespace ht {

// MediaPipe hand landmark model (ONNX, 224x224 input), ported from OpenCV Zoo's MPHandPose.
class HandPose {
public:
    explicit HandPose(const std::string& modelPath, float confThr = 0.8f);
    // Estimates 21 landmarks for the hand found by the palm detector.
    std::optional<Hand> estimate(const cv::Mat& bgr, const Palm& palm);

    // Exposed for testing.
    struct Ctx {
        cv::Point rotBoxTL, rotBoxBR;   // crop box inside the rotated image
        double angle = 0;               // degrees
        cv::Mat rotation;               // 2x3 CV_64F image rotation
        cv::Point padBias;
    };
    bool preprocess(const cv::Mat& bgr, const Palm& palm, cv::Mat& blob, Ctx& ctx) const;
    std::optional<Hand> postprocess(const std::vector<cv::Mat>& outs, const Ctx& ctx) const;

private:
    static constexpr int kInput = 224;
    cv::dnn::Net net_;
    std::vector<std::string> outNames_;
    float confThr_;
};

}  // namespace ht
