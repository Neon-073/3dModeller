#pragma once
#include <array>
#include <string>
#include <vector>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace ht {

struct Palm {
    cv::Point2f tl, br;                // palm box (image pixels)
    std::array<cv::Point2f, 7> lm;     // 5 finger bases + 2 palm base points (image pixels)
    float score = 0.f;
};

// MediaPipe palm detector (ONNX, 192x192 input), ported from OpenCV Zoo's MPPalmDet.
class PalmDetector {
public:
    explicit PalmDetector(const std::string& modelPath, float scoreThr = 0.5f, float nmsThr = 0.3f);
    // Returns palms sorted by score (best first).
    std::vector<Palm> detect(const cv::Mat& bgr);

    // Exposed for testing.
    void preprocess(const cv::Mat& bgr, cv::Mat& blob, cv::Point2f& padBias) const;
    std::vector<Palm> decode(const std::vector<cv::Mat>& outs, cv::Size orig, cv::Point2f padBias) const;

private:
    static constexpr int kInput = 192;
    cv::dnn::Net net_;
    std::vector<std::string> outNames_;
    std::vector<cv::Point2f> anchors_;   // 2016 anchor centres, normalised
    float scoreThr_, nmsThr_;
};

}  // namespace ht
