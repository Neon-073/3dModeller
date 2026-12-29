#include "hand_tracker/hand_pose.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ht {

namespace {

// 2x3 rotation about `c` (same maths as cv::getRotationMatrix2D, which OpenCV 5 moved to another module).
cv::Mat rotationMatrix2D(cv::Point2f c, double angleDeg) {
    const double a = std::cos(angleDeg * CV_PI / 180.0), b = std::sin(angleDeg * CV_PI / 180.0);
    cv::Mat M(2, 3, CV_64F);
    M.at<double>(0, 0) = a;  M.at<double>(0, 1) = b;  M.at<double>(0, 2) = (1 - a) * c.x - b * c.y;
    M.at<double>(1, 0) = -b; M.at<double>(1, 1) = a;  M.at<double>(1, 2) = b * c.x + (1 - a) * c.y;
    return M;
}

// Shift + enlarge a box, clip to the image, crop and pad (see OpenCV Zoo _cropAndPadFromPalm).
bool cropAndPad(const cv::Mat& image, cv::Point2f tl, cv::Point2f br, bool forRotation,
                cv::Mat& out, cv::Point& tlOut, cv::Point& brOut, cv::Point& bias) {
    const cv::Point2f wh0 = br - tl;
    if (!forRotation) {                       // PALM_BOX_SHIFT_VECTOR = [0, -0.4]
        const cv::Point2f shift(0.f, -0.4f * wh0.y);
        tl += shift;
        br += shift;
    }                                         // PALM_BOX_PRE_SHIFT_VECTOR = [0, 0]
    const cv::Point2f center = (tl + br) * 0.5f;
    const cv::Point2f wh = br - tl;
    const float enlarge = forRotation ? 4.f : 3.f;   // PRE_ENLARGE 4, ENLARGE 3
    const cv::Point2f half = wh * (enlarge * 0.5f);
    const cv::Point2f a = center - half, b = center + half;

    int x1 = int(a.x), y1 = int(a.y), x2 = int(b.x), y2 = int(b.y);   // truncation, like astype(int32)
    x1 = std::clamp(x1, 0, image.cols);  x2 = std::clamp(x2, 0, image.cols);
    y1 = std::clamp(y1, 0, image.rows);  y2 = std::clamp(y2, 0, image.rows);
    if (x2 <= x1 || y2 <= y1) return false;

    cv::Mat crop = image(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    const int side = forRotation
        ? int(std::sqrt(double(crop.rows) * crop.rows + double(crop.cols) * crop.cols))
        : std::max(crop.rows, crop.cols);
    const int padH = side - crop.rows, padW = side - crop.cols;
    if (padH < 0 || padW < 0) return false;
    const int left = padW / 2, top = padH / 2;
    cv::copyMakeBorder(crop, out, top, padH - top, left, padW - left,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    tlOut = {x1, y1};
    brOut = {x2, y2};
    bias = {x1 - left, y1 - top};
    return true;
}

}  // namespace

HandPose::HandPose(const std::string& modelPath, float confThr) : confThr_(confThr) {
    if (!std::ifstream(modelPath, std::ios::binary))
        throw std::runtime_error("Hand pose model not found: " + modelPath);
    net_ = cv::dnn::readNet(modelPath);
    if (net_.empty()) throw std::runtime_error("Failed to load hand pose model: " + modelPath);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    outNames_ = net_.getUnconnectedOutLayersNames();
}

bool HandPose::preprocess(const cv::Mat& bgr, const Palm& palm, cv::Mat& blob, Ctx& ctx) const {
    // 1) crop a generous square around the palm so rotation never cuts corners
    cv::Mat padded;
    cv::Point tl, br, bias;
    if (!cropAndPad(bgr, palm.tl, palm.br, true, padded, tl, br, bias)) return false;
    cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);
    const cv::Point padBias = bias;
    tl -= padBias;
    br -= padBias;

    // 2) rotation so the hand points up (palm base -> middle finger base)
    std::array<cv::Point2f, 7> pl;
    for (int j = 0; j < 7; ++j) pl[j] = palm.lm[j] - cv::Point2f(padBias);
    const cv::Point2f p1 = pl[0], p2 = pl[2];
    double rad = CV_PI / 2 - std::atan2(-(double(p2.y) - p1.y), double(p2.x) - p1.x);
    rad = rad - 2 * CV_PI * std::floor((rad + CV_PI) / (2 * CV_PI));
    const double angle = rad * 180.0 / CV_PI;

    const cv::Point2f center((tl.x + br.x) / 2.f, (tl.y + br.y) / 2.f);
    cv::Mat M = rotationMatrix2D(center, angle);
    cv::Mat rotated;
    cv::warpAffine(padded, rotated, M, padded.size());

    // 3) box around the rotated palm landmarks
    float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
    for (const auto& p : pl) {
        const float x = float(M.at<double>(0, 0) * p.x + M.at<double>(0, 1) * p.y + M.at<double>(0, 2));
        const float y = float(M.at<double>(1, 0) * p.x + M.at<double>(1, 1) * p.y + M.at<double>(1, 2));
        minx = std::min(minx, x); maxx = std::max(maxx, x);
        miny = std::min(miny, y); maxy = std::max(maxy, y);
    }

    cv::Mat crop;
    cv::Point rtl, rbr, unused;
    if (!cropAndPad(rotated, {minx, miny}, {maxx, maxy}, false, crop, rtl, rbr, unused)) return false;

    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(kInput, kInput), 0, 0, cv::INTER_AREA);
    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);
    const int sz[4] = {1, kInput, kInput, 3};     // NHWC
    blob = cv::Mat(4, sz, CV_32F);
    std::memcpy(blob.data, resized.data, sizeof(float) * kInput * kInput * 3);

    ctx.rotBoxTL = rtl;
    ctx.rotBoxBR = rbr;
    ctx.angle = angle;
    ctx.rotation = M;
    ctx.padBias = padBias;
    return true;
}

std::optional<Hand> HandPose::postprocess(const std::vector<cv::Mat>& outs, const Ctx& ctx) const {
    if (outs.size() < 4) throw std::runtime_error("Unexpected hand pose model outputs");
    // Output order (same as OpenCV Zoo): landmarks(63), confidence(1), handedness(1), world landmarks(63)
    const float* lmRaw = outs[0].ptr<float>();
    const float conf = outs[1].ptr<float>()[0];
    const float handedness = outs[2].ptr<float>()[0];
    const float* worldRaw = outs[3].ptr<float>();
    if (conf < confThr_) return std::nullopt;

    const cv::Point2f whBox(float(ctx.rotBoxBR.x - ctx.rotBoxTL.x), float(ctx.rotBoxBR.y - ctx.rotBoxTL.y));
    const float s = std::max(whBox.x, whBox.y) / kInput;

    // rotation of coordinates about (0,0) by `angle`
    const double a = std::cos(ctx.angle * CV_PI / 180.0), b = std::sin(ctx.angle * CV_PI / 180.0);
    auto rot = [&](double x, double y) { return cv::Point2d(x * a - y * b, x * b + y * a); };

    // inverse of the image rotation (applied to the crop centre)
    const cv::Mat& M = ctx.rotation;
    const double r00 = M.at<double>(0, 0), r01 = M.at<double>(0, 1), t0 = M.at<double>(0, 2);
    const double r10 = M.at<double>(1, 0), r11 = M.at<double>(1, 1), t1 = M.at<double>(1, 2);
    // inverse linear part = transpose; inverse translation = -(R^T * t)
    const double i00 = r00, i01 = r10, i10 = r01, i11 = r11;
    const double it0 = -(i00 * t0 + i01 * t1), it1 = -(i10 * t0 + i11 * t1);
    const double cx = (ctx.rotBoxTL.x + ctx.rotBoxBR.x) / 2.0, cy = (ctx.rotBoxTL.y + ctx.rotBoxBR.y) / 2.0;
    const double ocx = i00 * cx + i01 * cy + it0, ocy = i10 * cx + i11 * cy + it1;

    Hand hand;
    float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
    for (int i = 0; i < kNumLandmarks; ++i) {
        const double x = (lmRaw[3 * i + 0] - kInput / 2.0) * s;
        const double y = (lmRaw[3 * i + 1] - kInput / 2.0) * s;
        const double z = lmRaw[3 * i + 2] * s;
        const cv::Point2d r = rot(x, y);
        const float px = float(r.x + ocx + ctx.padBias.x);
        const float py = float(r.y + ocy + ctx.padBias.y);
        hand.lm[i] = {px, py, float(z)};
        minx = std::min(minx, px); maxx = std::max(maxx, px);
        miny = std::min(miny, py); maxy = std::max(maxy, py);

        const cv::Point2d w = rot(worldRaw[3 * i + 0], worldRaw[3 * i + 1]);
        hand.world[i] = {float(w.x), float(w.y), worldRaw[3 * i + 2]};
    }

    // hand box: shift up by 10% and enlarge by 1.65x
    cv::Point2f tl(minx, miny), br(maxx, maxy);
    const cv::Point2f wh = br - tl;
    tl.y += -0.1f * wh.y;
    br.y += -0.1f * wh.y;
    const cv::Point2f c = (tl + br) * 0.5f;
    const cv::Point2f half = (br - tl) * (1.65f * 0.5f);
    hand.boxTL = c - half;
    hand.boxBR = c + half;
    hand.handedness = handedness;
    hand.score = conf;
    return hand;
}

std::optional<Hand> HandPose::estimate(const cv::Mat& bgr, const Palm& palm) {
    cv::Mat blob;
    Ctx ctx;
    if (!preprocess(bgr, palm, blob, ctx)) return std::nullopt;
    net_.setInput(blob);
    std::vector<cv::Mat> outs;
    net_.forward(outs, outNames_);
    return postprocess(outs, ctx);
}

}  // namespace ht
