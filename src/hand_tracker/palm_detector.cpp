#include "hand_tracker/palm_detector.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ht {

namespace {
// SSD anchors for the MediaPipe palm model: strides 8,16,16,16 on a 192 input
// -> 24x24 cells x2 anchors + 12x12 cells x6 anchors = 2016 anchors.
std::vector<cv::Point2f> buildAnchors() {
    std::vector<cv::Point2f> a;
    a.reserve(2016);
    const int grids[2] = {24, 12};
    const int perCell[2] = {2, 6};
    for (int g = 0; g < 2; ++g)
        for (int y = 0; y < grids[g]; ++y)
            for (int x = 0; x < grids[g]; ++x)
                for (int k = 0; k < perCell[g]; ++k)
                    a.emplace_back((x + 0.5f) / grids[g], (y + 0.5f) / grids[g]);
    return a;
}
}  // namespace

PalmDetector::PalmDetector(const std::string& modelPath, float scoreThr, float nmsThr)
    : scoreThr_(scoreThr), nmsThr_(nmsThr) {
    if (!std::ifstream(modelPath, std::ios::binary))
        throw std::runtime_error("Palm model not found: " + modelPath);
    net_ = cv::dnn::readNet(modelPath);
    if (net_.empty()) throw std::runtime_error("Failed to load palm model: " + modelPath);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    outNames_ = net_.getUnconnectedOutLayersNames();
    anchors_ = buildAnchors();
}

void PalmDetector::preprocess(const cv::Mat& bgr, cv::Mat& blob, cv::Point2f& padBias) const {
    const int h = bgr.rows, w = bgr.cols;

    // keep aspect ratio, pad to 192x192, RGB, [0,1]
    const float ratio = std::min(float(kInput) / h, float(kInput) / w);
    cv::Mat padded = bgr;
    int left = 0, top = 0;
    if (h != kInput || w != kInput) {
        const int rh = int(h * ratio), rw = int(w * ratio);
        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(rw, rh));
        const int padH = kInput - rh, padW = kInput - rw;
        left = padW / 2;
        top = padH / 2;
        cv::copyMakeBorder(resized, padded, top, padH - top, left, padW - left,
                           cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    }
    padBias = cv::Point2f(float(int(left / ratio)), float(int(top / ratio)));

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);
    const int sz[4] = {1, kInput, kInput, 3};          // NHWC, as the converted model expects
    blob = cv::Mat(4, sz, CV_32F);
    std::memcpy(blob.data, rgb.data, sizeof(float) * kInput * kInput * 3);
}

std::vector<Palm> PalmDetector::detect(const cv::Mat& bgr) {
    cv::Mat blob;
    cv::Point2f padBias;
    preprocess(bgr, blob, padBias);

    net_.setInput(blob);
    std::vector<cv::Mat> outs;
    net_.forward(outs, outNames_);
    return decode(outs, bgr.size(), padBias);
}

std::vector<Palm> PalmDetector::decode(const std::vector<cv::Mat>& outs, cv::Size orig,
                                       cv::Point2f padBias) const {
    const int w = orig.width, h = orig.height;
    const int N = int(anchors_.size());
    const float* deltas = nullptr;   // N x 18: box(4) + 7 landmarks(14)
    const float* logits = nullptr;   // N x 1
    for (auto& o : outs) {
        if (o.total() == size_t(N) * 18) deltas = o.ptr<float>();
        else if (o.total() == size_t(N)) logits = o.ptr<float>();
    }
    if (!deltas || !logits) throw std::runtime_error("Unexpected palm model output shapes");

    // --- decode ---
    const float scale = float(std::max(w, h));
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> cand;
    for (int i = 0; i < N; ++i) {
        const float s = 1.f / (1.f + std::exp(-logits[i]));
        if (s < scoreThr_) continue;
        const float* d = deltas + size_t(i) * 18;
        const float cx = d[0] / kInput, cy = d[1] / kInput;
        const float bw = d[2] / kInput, bh = d[3] / kInput;
        const float x1 = (cx - bw / 2 + anchors_[i].x) * scale - padBias.x;
        const float y1 = (cy - bh / 2 + anchors_[i].y) * scale - padBias.y;
        const float x2 = (cx + bw / 2 + anchors_[i].x) * scale - padBias.x;
        const float y2 = (cy + bh / 2 + anchors_[i].y) * scale - padBias.y;
        boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
        scores.push_back(s);
        cand.push_back(i);
    }
    std::vector<Palm> palms;
    if (boxes.empty()) return palms;

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, scoreThr_, nmsThr_, keep);
    std::sort(keep.begin(), keep.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    for (int k : keep) {
        const int i = cand[k];
        const float* d = deltas + size_t(i) * 18;
        Palm p;
        p.tl = cv::Point2f(float(boxes[k].x), float(boxes[k].y));
        p.br = cv::Point2f(float(boxes[k].x + boxes[k].width), float(boxes[k].y + boxes[k].height));
        for (int j = 0; j < 7; ++j) {
            p.lm[j].x = (d[4 + 2 * j] / kInput + anchors_[i].x) * scale - padBias.x;
            p.lm[j].y = (d[5 + 2 * j] / kInput + anchors_[i].y) * scale - padBias.y;
        }
        p.score = scores[k];
        palms.push_back(p);
    }
    return palms;
}

}  // namespace ht
