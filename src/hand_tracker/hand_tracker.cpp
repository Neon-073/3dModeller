#include "hand_tracker/hand_tracker.h"

namespace ht {

namespace {
std::string joinPath(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    const char last = dir.back();
    return (last == '/' || last == '\\') ? dir + file : dir + "/" + file;
}
}  // namespace

HandTracker::HandTracker(const std::string& modelDir, int maxHands, float palmScore, float landmarkConf)
    : palm_(joinPath(modelDir, "palm_detection_mediapipe_2023feb.onnx"), palmScore),
      pose_(joinPath(modelDir, "handpose_estimation_mediapipe_2023feb.onnx"), landmarkConf),
      maxHands_(maxHands) {}

std::vector<Hand> HandTracker::process(const cv::Mat& bgr) {
    std::vector<Hand> hands;
    for (const Palm& p : palm_.detect(bgr)) {
        if (int(hands.size()) >= maxHands_) break;
        if (auto h = pose_.estimate(bgr, p)) hands.push_back(*h);
    }
    return hands;
}

}  // namespace ht
