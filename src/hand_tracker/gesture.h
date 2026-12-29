#pragma once
#include "hand_tracker/types.h"

namespace ht {

enum class Gesture { None, Pinch, OpenPalm, Fist, ThumbsUp };

const char* toString(Gesture g);

// Rule-based gestures on landmark geometry. Keeps a little state for pinch hysteresis.
class GestureRecognizer {
public:
    Gesture update(const Hand& h);
    // Thumb-index pinch distance divided by palm length (wrist -> middle finger base).
    static float pinchRatio(const Hand& h);

private:
    bool pinching_ = false;
};

}  // namespace ht
