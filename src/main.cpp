// Hand tracking demo: webcam -> 21 landmarks -> smoothing -> gestures -> drawing canvas.
//
// MODES (buttons at the bottom, or keys):
//   Draw   (D)  pinch thumb+index, or hold the left mouse button, to draw a stroke in the current colour
//   Eraser (E)  pinch / drag over a stroke to erase it (right mouse button erases in any mode)
//   Move   (M)  pinch / drag near a stroke to grab it and move it; the grabbed stroke stays selected
// COLOURS:      click a swatch (or press 1-6). If a stroke is selected, it is recoloured too.
// HISTORY:      Undo (U / Z / Backspace), Redo (R / Y), Clear (C)
// SAVE:         Save button or S  ->  data/sketch_<time>.png (transparent, sketch only)
//                                      data/strokes_<time>.csv (every point + colour)
// The buttons can be pressed with the mouse or by starting a pinch with the fingertip over them.
// Keys work when the video window has focus (click on it first). Esc quits.
//
// Progress messages go to cerr (unbuffered) so you can see where the program stops.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include "hand_tracker/gesture.h"
#include "hand_tracker/hand_tracker.h"
#include "hand_tracker/one_euro_filter.h"
#include "hand_tracker/refine.hpp"

using namespace std;

namespace {

const char* kWindow = "Hand tracking";

// ---------------------------------------------------------------- palette
constexpr int kPaletteSize = 7;
const cv::Scalar kPalette[kPaletteSize] = {   // BGR
    {0, 200, 0}, {0, 0, 230}, {230, 100, 0}, {0, 215, 255}, {200, 0, 200}, {0, 0, 0}, {255, 255, 255}};
const char* kPaletteNames[kPaletteSize] = {"green", "red", "blue", "yellow", "magenta", "black", "white"};

// ---------------------------------------------------------------- drawing canvas
struct Stroke {
    vector<cv::Point3f> pts;   // x, y in image pixels; z = relative depth (0 for mouse strokes)
    cv::Scalar color{0, 200, 0};
    bool fromMouse = false;
    int group = 0;             // 0 = ungrouped, >0 = group id
};

enum class Mode { Draw, Erase, Move, Group };

struct Canvas {
    vector<Stroke> strokes;
    vector<vector<Stroke>> undoStack, redoStack;   // snapshots of `strokes`
    Mode mode = Mode::Draw;
    int colorIdx = 0;
    int selected = -1;                 // stroke grabbed last in Move mode (highlighted)
    vector<int> groupSel;              // strokes selected in Group mode
    int nextGroup = 1;

    // gesture state
    bool handOpen = false;             // the last stroke is being drawn by the hand
    bool mouseOpen = false;            // the last stroke is being drawn by the mouse
    bool erasing = false;              // mouse is erasing (button held in Erase mode)
    bool erasedThisGesture = false;    // an undo snapshot was already taken for this erase gesture
    bool handPinch = false;            // pinch state of the previous frame
    bool handOnUi = false;             // this pinch started on a button, so it is not used for drawing
    int grabbed = -1;                  // stroke being moved
    int grabBy = 0;                    // 0 none, 1 mouse, 2 hand
    cv::Point2f lastGrab;
    bool grabMoved = false;

    int eraserRadius = 20;             // pixels
    float grabRadius = 30.f;           // pixels: how close you must be to a stroke to grab it
    cv::Point mouse{-1, -1};
    cv::Size size{640, 480};
};

const char* modeName(Mode m) {
    return m == Mode::Draw ? "DRAW" : m == Mode::Erase ? "ERASE" : m == Mode::Move ? "MOVE" : "GROUP";
}

void closeOpen(Canvas& c) { c.handOpen = false; c.mouseOpen = false; }

// ---- history -------------------------------------------------------
void pushUndo(Canvas& c) {
    c.undoStack.push_back(c.strokes);
    if (c.undoStack.size() > 100) c.undoStack.erase(c.undoStack.begin());
    c.redoStack.clear();
}

void endGrab(Canvas& c) {
    if (c.grabbed >= 0 && !c.grabMoved && !c.undoStack.empty()) c.undoStack.pop_back();   // a click without movement is not an edit
    c.grabbed = -1;
    c.grabBy = 0;
}

void undo(Canvas& c) {
    if (c.undoStack.empty()) return;
    c.grabbed = -1; c.grabBy = 0;
    c.redoStack.push_back(c.strokes);
    c.strokes = c.undoStack.back();
    c.undoStack.pop_back();
    c.selected = -1;
    c.groupSel.clear();
    closeOpen(c);
}

void redo(Canvas& c) {
    if (c.redoStack.empty()) return;
    c.grabbed = -1; c.grabBy = 0;
    c.undoStack.push_back(c.strokes);
    c.strokes = c.redoStack.back();
    c.redoStack.pop_back();
    c.selected = -1;
    c.groupSel.clear();
    closeOpen(c);
}

void clearAll(Canvas& c) {
    if (c.strokes.empty()) return;
    endGrab(c);
    pushUndo(c);
    c.strokes.clear();
    c.selected = -1;
    c.groupSel.clear();
    closeOpen(c);
}

void setMode(Canvas& c, Mode m) {
    endGrab(c);
    closeOpen(c);
    c.mode = m;
}

// ---- erase ---------------------------------------------------------
// Removes every stroke that has a point within the eraser radius of p (one undo step per gesture).
void eraseAt(Canvas& c, cv::Point2f p) {
    const float r2 = float(c.eraserRadius) * float(c.eraserRadius);
    auto touched = [&](const Stroke& s) {
        for (const auto& q : s.pts) {
            const float dx = q.x - p.x, dy = q.y - p.y;
            if (dx * dx + dy * dy <= r2) return true;
        }
        return false;
    };
    if (none_of(c.strokes.begin(), c.strokes.end(), touched)) return;
    endGrab(c);
    if (!c.erasedThisGesture) { pushUndo(c); c.erasedThisGesture = true; }
    vector<int> deadGroups;
    for (const auto& s : c.strokes)
        if (s.group > 0 && touched(s)) deadGroups.push_back(s.group);
    auto gone = [&](const Stroke& s) {
        return touched(s) || (s.group > 0 && find(deadGroups.begin(), deadGroups.end(), s.group) != deadGroups.end());
    };
    c.strokes.erase(remove_if(c.strokes.begin(), c.strokes.end(), gone), c.strokes.end());
    c.selected = -1;
    c.groupSel.clear();
    closeOpen(c);
}

// ---- move ----------------------------------------------------------
float distToSegment(cv::Point2f p, cv::Point2f a, cv::Point2f b) {
    const cv::Point2f ab = b - a;
    const float len2 = ab.x * ab.x + ab.y * ab.y;
    float t = len2 > 0 ? ((p - a).dot(ab)) / len2 : 0.f;
    t = max(0.f, min(1.f, t));
    const cv::Point2f q = a + ab * t;
    return hypot(p.x - q.x, p.y - q.y);
}

int nearestStroke(const Canvas& c, cv::Point2f p, float maxDist) {
    int best = -1;
    float bestD = maxDist;
    for (size_t i = 0; i < c.strokes.size(); ++i) {
        const auto& pts = c.strokes[i].pts;
        float d = 1e9f;
        if (pts.size() == 1) d = hypot(p.x - pts[0].x, p.y - pts[0].y);
        for (size_t k = 1; k < pts.size(); ++k)
            d = min(d, distToSegment(p, {pts[k - 1].x, pts[k - 1].y}, {pts[k].x, pts[k].y}));
        if (d <= bestD) { bestD = d; best = int(i); }
    }
    return best;
}

void beginGrab(Canvas& c, cv::Point2f p, int by) {
    if (c.grabBy != 0) return;
    const int idx = nearestStroke(c, p, c.grabRadius);
    if (idx < 0) return;
    pushUndo(c);
    c.grabbed = idx;
    c.selected = idx;
    c.grabBy = by;
    c.lastGrab = p;
    c.grabMoved = false;
}

void dragGrab(Canvas& c, cv::Point2f p) {
    if (c.grabbed < 0 || c.grabbed >= int(c.strokes.size())) return;
    const cv::Point2f d = p - c.lastGrab;
    if (d.x == 0.f && d.y == 0.f) return;
    const int grp = c.strokes[c.grabbed].group;
    for (size_t i = 0; i < c.strokes.size(); ++i) {
        if (int(i) == c.grabbed || (grp > 0 && c.strokes[i].group == grp))
            for (auto& q : c.strokes[i].pts) { q.x += d.x; q.y += d.y; }
    }
    c.lastGrab = p;
    c.grabMoved = true;
}

// ---- colour --------------------------------------------------------
// Sets the drawing colour; if a stroke is selected it is recoloured too (undoable).
void setColor(Canvas& c, int idx) {
    c.colorIdx = idx;
    if (c.selected >= 0 && c.selected < int(c.strokes.size())) {
        const int sel = c.selected;
        const int grp = c.strokes[sel].group;
        pushUndo(c);
        for (size_t i = 0; i < c.strokes.size(); ++i)
            if (int(i) == sel || (grp > 0 && c.strokes[i].group == grp)) c.strokes[i].color = kPalette[idx];
        c.selected = sel;
    }
}

void toggleGroupSelect(Canvas& c, cv::Point2f p) {
    const int idx = nearestStroke(c, p, c.grabRadius);
    if (idx < 0) return;
    const int grp = c.strokes[idx].group;
    auto toggleOne = [&](int k) {
        auto it = find(c.groupSel.begin(), c.groupSel.end(), k);
        if (it == c.groupSel.end()) c.groupSel.push_back(k);
        else c.groupSel.erase(it);
    };
    if (grp > 0) {
        for (size_t i = 0; i < c.strokes.size(); ++i)
            if (c.strokes[i].group == grp) toggleOne(int(i));
    } else {
        toggleOne(idx);
    }
}

void pressGroup(Canvas& c) {
    if (c.mode != Mode::Group) {
        setMode(c, Mode::Group);
        c.groupSel.clear();
        return;
    }
    if (c.groupSel.size() >= 2) {
        pushUndo(c);
        const int gid = c.nextGroup++;
        for (int idx : c.groupSel)
            if (idx >= 0 && idx < int(c.strokes.size())) c.strokes[idx].group = gid;
        c.groupSel.clear();
        setMode(c, Mode::Move);
    } else {
        c.groupSel.clear();
        setMode(c, Mode::Draw);
    }
}

// ---------------------------------------------------------------- rendering and export
void drawStrokes(cv::Mat& img, const Canvas& c, int thickness, const cv::Scalar* force = nullptr,
                 bool highlightSelected = false) {
    for (size_t i = 0; i < c.strokes.size(); ++i) {
        const Stroke& s = c.strokes[i];
        const cv::Scalar col = force ? *force : s.color;
        const int selGrp = (c.selected >= 0 && c.selected < int(c.strokes.size())) ? c.strokes[c.selected].group : 0;
        const bool sel = highlightSelected &&
            (int(i) == c.selected || (selGrp > 0 && s.group == selGrp) ||
             find(c.groupSel.begin(), c.groupSel.end(), int(i)) != c.groupSel.end());
        auto paint = [&](const cv::Scalar& colour, int t) {
            if (s.pts.size() == 1) {
                cv::circle(img, {int(s.pts[0].x), int(s.pts[0].y)}, t, colour, -1, cv::LINE_AA);
                return;
            }
            for (size_t k = 1; k < s.pts.size(); ++k)
                cv::line(img, {int(s.pts[k - 1].x), int(s.pts[k - 1].y)}, {int(s.pts[k].x), int(s.pts[k].y)}, colour, t,
                         cv::LINE_AA);
        };
        if (sel) paint(cv::Scalar(255, 255, 255), thickness + 5);   // white outline = selected
        paint(col, thickness);
    }
}

string timeStamp() {
    const time_t t = time(nullptr);
    char buf[32];
    strftime(buf, sizeof buf, "%Y%m%d_%H%M%S", localtime(&t));
    return buf;
}

string hexColor(const cv::Scalar& bgr) {
    char buf[16];
    snprintf(buf, sizeof buf, "#%02X%02X%02X", int(bgr[2]), int(bgr[1]), int(bgr[0]));
    return buf;
}

// Plain dark gray PNG: white strokes stay raw; non-white strokes are refined one color at a time.
cv::Mat renderSketch(const Canvas& c) {
    cv::Mat out(c.size, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Scalar white(255, 255, 255);
    for (int ci = 0; ci < kPaletteSize; ++ci) {
        const cv::Scalar col = kPalette[ci];
        if (col == white) {
            for (const auto& s : c.strokes) {
                if (s.color != white) continue;
                if (s.pts.size() == 1)
                    cv::circle(out, {int(s.pts[0].x), int(s.pts[0].y)}, 3, white, -1, cv::LINE_AA);
                for (size_t k = 1; k < s.pts.size(); ++k)
                    cv::line(out, {int(s.pts[k - 1].x), int(s.pts[k - 1].y)}, {int(s.pts[k].x), int(s.pts[k].y)},
                             white, 3, cv::LINE_AA);
            }
            continue;
        }
        vector<::Stroke> in;
        for (const auto& s : c.strokes) {
            if (s.color != col) continue;
            ::Stroke t;
            for (const auto& p : s.pts) t.push_back({p.x, p.y});
            in.push_back(t);
        }
        if (in.empty()) continue;
        for (const Shape& sh : refineDrawing(in)) {
            if (sh.type == "circle")
                cv::circle(out, cv::Point(int(sh.center.x), int(sh.center.y)), int(sh.radius), col, 3, cv::LINE_AA);
            else {
                vector<cv::Point> pts;
                for (const auto& p : sh.pts) pts.emplace_back(int(p.x), int(p.y));
                cv::polylines(out, pts, sh.closed, col, 3, cv::LINE_AA);
            }
        }
    }
    return out;
}

// Exports the sketch: a dark-gray PNG (no camera image, no buttons) and a CSV with every point.
void saveDrawing(const Canvas& c) {
    if (c.strokes.empty()) { cerr << "Nothing to save yet.\n"; return; }
    filesystem::create_directories("data");
    const string id = timeStamp();
    const string pngPath = "data/sketch_" + id + ".png";
    const string csvPath = "data/strokes_" + id + ".csv";

    if (cv::imwrite(pngPath, renderSketch(c))) cerr << "Saved sketch (PNG): " << pngPath << "\n";
    else cerr << "Could not write " << pngPath << "\n";

    ofstream f(csvPath);
    if (!f) { cerr << "Could not write " << csvPath << "\n"; return; }
    f << "stroke,x,y,z,source,color\n";
    int nextId = 0;
    vector<int> groupIds(c.nextGroup, -1);
    for (size_t i = 0; i < c.strokes.size(); ++i) {
        int objId = -1;
        if (c.strokes[i].group > 0) {
            if (groupIds[c.strokes[i].group] < 0) groupIds[c.strokes[i].group] = nextId++;
            objId = groupIds[c.strokes[i].group];
        } else {
            objId = nextId++;
        }
        for (const auto& p : c.strokes[i].pts)
            f << objId << "," << p.x << "," << p.y << "," << p.z << "," << (c.strokes[i].fromMouse ? "mouse" : "hand")
              << "," << hexColor(c.strokes[i].color) << "\n";
    }
    cerr << "Saved points: " << csvPath << "  (" << c.strokes.size() << " strokes)\n";
}

// Exports only the drawing (no camera photo, no hand overlay, no UI) as a PNG.
void exportDrawingOnly(const Canvas& c) {
    if (c.strokes.empty()) { cerr << "Nothing to export yet.\n"; return; }
    filesystem::create_directories("data");
    const string pngPath = "data/drawing_" + timeStamp() + ".png";
    if (cv::imwrite(pngPath, renderSketch(c))) cerr << "Exported drawing only (PNG): " << pngPath << "\n";
    else cerr << "Could not write " << pngPath << "\n";
}

// ---------------------------------------------------------------- on-screen controls
const char* kButtonLabels[] = {"Undo", "Redo", "Clear", "Eraser", "Move", "Group", "Save", "Export"};
constexpr int kButtonCount = 8;
constexpr int kSwatchBase = 100;   // ids 100.. are colour swatches

struct Ui {
    vector<cv::Rect> buttons, swatches;
};

Ui makeUi(cv::Size size) {
    Ui u;
    const int bw = 72, bh = 30, gap = 6, y = size.height - bh - 8;
    for (int i = 0; i < kButtonCount; ++i) u.buttons.push_back(cv::Rect(8 + i * (bw + gap), y, bw, bh));
    const int sw = 28, ys = y - sw - 8;
    for (int i = 0; i < kPaletteSize; ++i) u.swatches.push_back(cv::Rect(8 + i * (sw + gap), ys, sw, sw));
    return u;
}

// Returns a button id (0..5), a swatch id (100..105), or -1.
int hitUi(const Canvas& c, cv::Point p) {
    const Ui u = makeUi(c.size);
    for (int i = 0; i < kButtonCount; ++i) if (u.buttons[i].contains(p)) return i;
    for (int i = 0; i < kPaletteSize; ++i) if (u.swatches[i].contains(p)) return kSwatchBase + i;
    return -1;
}

void pressUi(Canvas& c, int id) {
    if (id >= kSwatchBase) { setColor(c, id - kSwatchBase); return; }
    switch (id) {
        case 0: undo(c); break;
        case 1: redo(c); break;
        case 2: clearAll(c); break;
        case 3: setMode(c, c.mode == Mode::Erase ? Mode::Draw : Mode::Erase); break;
        case 4: setMode(c, c.mode == Mode::Move ? Mode::Draw : Mode::Move); break;
        case 5: pressGroup(c); break;
        case 6: saveDrawing(c); break;
        case 7: exportDrawingOnly(c); break;
        default: break;
    }
}

void drawUi(cv::Mat& img, const Canvas& c) {
    const Ui u = makeUi(c.size);
    for (int i = 0; i < kPaletteSize; ++i) {
        cv::rectangle(img, u.swatches[i], kPalette[i], cv::FILLED);
        const bool cur = (i == c.colorIdx);
        cv::rectangle(img, u.swatches[i], cv::Scalar(255, 255, 255), cur ? 3 : 1);
    }
    for (int i = 0; i < kButtonCount; ++i) {
        const bool active = (i == 3 && c.mode == Mode::Erase) || (i == 4 && c.mode == Mode::Move) ||
                            (i == 5 && c.mode == Mode::Group);
        cv::rectangle(img, u.buttons[i], active ? cv::Scalar(0, 120, 255) : cv::Scalar(60, 60, 60), cv::FILLED);
        cv::rectangle(img, u.buttons[i], cv::Scalar(255, 255, 255), 1);
        cv::putText(img, kButtonLabels[i], {u.buttons[i].x + 8, u.buttons[i].y + 21}, cv::FONT_HERSHEY_SIMPLEX, 0.50,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}

// ---------------------------------------------------------------- mouse
void startStroke(Canvas& c, cv::Point3f first, bool fromMouse) {
    pushUndo(c);
    Stroke s;
    s.color = kPalette[c.colorIdx];
    s.fromMouse = fromMouse;
    s.pts.push_back(first);
    c.strokes.push_back(s);
    c.selected = -1;
}

void onMouse(int event, int x, int y, int flags, void* userdata) {
    Canvas& c = *static_cast<Canvas*>(userdata);
    c.mouse = {x, y};
    const cv::Point2f p = cv::Point2f(float(x), float(y));
    switch (event) {
        case cv::EVENT_LBUTTONDOWN: {
            const int hit = hitUi(c, {x, y});
            if (hit >= 0) { pressUi(c, hit); return; }
            if (c.mode == Mode::Erase) {
                c.erasing = true;
                eraseAt(c, p);
            } else if (c.mode == Mode::Move) {
                beginGrab(c, p, 1);
            } else if (c.mode == Mode::Group) {
                toggleGroupSelect(c, p);
            } else if (!c.handOpen) {
                startStroke(c, cv::Point3f(p.x, p.y, 0.f), true);
                c.mouseOpen = true;
            }
            break;
        }
        case cv::EVENT_MOUSEMOVE:
            if (flags & cv::EVENT_FLAG_RBUTTON) {
                eraseAt(c, p);
            } else if (c.erasing) {
                eraseAt(c, p);
            } else if (flags & cv::EVENT_FLAG_LBUTTON) {
                if (c.grabBy == 1) dragGrab(c, p);
                else if (c.mouseOpen && !c.strokes.empty()) c.strokes.back().pts.emplace_back(p.x, p.y, 0.f);
            }
            break;
        case cv::EVENT_LBUTTONUP:
            c.mouseOpen = false;
            c.erasing = false;
            c.erasedThisGesture = false;
            if (c.grabBy == 1) endGrab(c);
            break;
        case cv::EVENT_RBUTTONDOWN:
            eraseAt(c, p);
            break;
        case cv::EVENT_RBUTTONUP:
            c.erasedThisGesture = false;
            break;
        default: break;
    }
}

// ---------------------------------------------------------------- hand
// MediaPipe hand skeleton.
const int kBones[][2] = {
    {0,1},{1,2},{2,3},{3,4}, {0,5},{5,6},{6,7},{7,8}, {5,9},{9,10},{10,11},{11,12},
    {9,13},{13,14},{14,15},{15,16}, {13,17},{17,18},{18,19},{19,20}, {0,17}};

void drawHand(cv::Mat& img, const ht::Hand& h) {
    for (auto& b : kBones)
        cv::line(img, {int(h.lm[b[0]].x), int(h.lm[b[0]].y)}, {int(h.lm[b[1]].x), int(h.lm[b[1]].y)},
                 {0, 255, 255}, 2, cv::LINE_AA);
    for (auto& p : h.lm) cv::circle(img, {int(p.x), int(p.y)}, 3, {0, 0, 255}, -1, cv::LINE_AA);
}

// Call once per frame. `pinching` = thumb and index together, `tip` = index fingertip.
//   pinch starts on a button -> press it;  otherwise the pinch acts according to the mode:
//   Draw: draw   Erase: erase   Move: grab the nearest stroke and drag it.  Releasing the pinch ends the gesture.
void handUpdate(Canvas& c, bool pinching, const cv::Point3f& tip) {
    const cv::Point2f p(tip.x, tip.y);
    const bool start = pinching && !c.handPinch;
    c.handPinch = pinching;

    if (!pinching) {
        c.handOpen = false;
        c.handOnUi = false;
        c.erasedThisGesture = false;
        if (c.grabBy == 2) endGrab(c);
        return;
    }
    if (start) {
        const int hit = hitUi(c, {cvRound(p.x), cvRound(p.y)});
        if (hit >= 0) { pressUi(c, hit); c.handOnUi = true; return; }
    }
    if (c.handOnUi) return;                                          // this pinch began on a button
    if (c.mouseOpen || c.erasing || c.grabBy == 1) return;           // the mouse is busy

    switch (c.mode) {
        case Mode::Erase:
            eraseAt(c, p);
            break;
        case Mode::Move:
            if (start) beginGrab(c, p, 2);
            else if (c.grabBy == 2) dragGrab(c, p);
            break;
        case Mode::Group:
            if (start) toggleGroupSelect(c, p);
            break;
        case Mode::Draw:
            if (!c.handOpen) {
                startStroke(c, tip, false);
                c.handOpen = true;
            } else {
                auto& pts = c.strokes.back().pts;
                if (hypot(tip.x - pts.back().x, tip.y - pts.back().y) >= 1.5f) pts.push_back(tip);
            }
            break;
    }
}

// ---------------------------------------------------------------- camera
// Tries several camera backends and only accepts one that really delivers a frame.
bool openCamera(cv::VideoCapture& cap, int index, cv::Mat& firstFrame) {
#ifdef _WIN32
    const vector<pair<int, string>> backends = {{cv::CAP_MSMF, "MSMF"}, {cv::CAP_DSHOW, "DSHOW"}, {cv::CAP_ANY, "default"}};
#else
    const vector<pair<int, string>> backends = {{cv::CAP_ANY, "default"}};
#endif
    for (const auto& b : backends) {
        cerr << "Trying camera " << index << " with backend " << b.second << "...\n";
        if (!cap.open(index, b.first)) { cerr << "  could not open\n"; continue; }
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
        for (int i = 0; i < 60; ++i) {          // cameras often need a moment before the first frame
            if (cap.read(firstFrame) && !firstFrame.empty()) {
                cerr << "  OK, got a " << firstFrame.cols << "x" << firstFrame.rows << " frame\n";
                return true;
            }
            cv::waitKey(30);
        }
        cerr << "  opened but no frames arrived\n";
        cap.release();
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    string modelDir = "model";
    int camIndex = 0;
    for (int i = 1; i < argc; ++i) {
        const string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) modelDir = argv[++i];
        else if (a == "--cam" && i + 1 < argc) camIndex = stoi(argv[++i]);
    }

#ifdef _WIN32
    _putenv_s("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0");   // avoids very slow camera start-up with MSMF
#endif

    try {
        cerr << "Loading models from '" << modelDir << "'...\n";
        ht::HandTracker tracker(modelDir, /*maxHands=*/1);
        cerr << "Models loaded.\n";
        ht::LandmarkSmoother smoother;
        ht::GestureRecognizer gestures;

        cv::VideoCapture cap;
        cv::Mat frame;
        if (!openCamera(cap, camIndex, frame)) {
            cerr << "ERROR: no working camera found. Close other apps using the camera, check Windows camera privacy settings, or try --cam 1.\n";
            return 1;
        }

        Canvas canvas;
        canvas.size = frame.size();
        cv::namedWindow(kWindow);
        cv::setMouseCallback(kWindow, onMouse, &canvas);

        bool handWasVisible = false;
        bool firstShow = true;
        const auto t0 = chrono::steady_clock::now();
        auto tPrev = t0;
        double fps = 0;
        long frames = 0;

        cerr << "Running. Click the video window first. Keys: D draw, E eraser, M move, 1-6 colour, U undo, R redo, C clear, S save, Esc quit.\n";
        while (true) {
            if (frames > 0 && (!cap.read(frame) || frame.empty())) {
                cerr << "Camera stopped giving frames.\n";
                break;
            }
            ++frames;
            cv::flip(frame, frame, 1);   // mirror view; note: this also mirrors the left/right label
            canvas.size = frame.size();
            const auto now = chrono::steady_clock::now();
            const double t = chrono::duration<double>(now - t0).count();
            const double dt = chrono::duration<double>(now - tPrev).count();
            tPrev = now;
            if (dt > 0) fps = 0.9 * fps + 0.1 / dt;

            auto hands = tracker.process(frame);
            ht::Gesture g = ht::Gesture::None;
            cv::Point2f tipPos(-1.f, -1.f);
            if (!hands.empty()) {
                ht::Hand& h = hands[0];
                if (!handWasVisible) smoother.reset();
                smoother.apply(h, t, frame.size());
                g = gestures.update(h);
                handUpdate(canvas, g == ht::Gesture::Pinch, h.lm[ht::INDEX_TIP]);
                drawHand(frame, h);
                tipPos = {h.lm[ht::INDEX_TIP].x, h.lm[ht::INDEX_TIP].y};
                handWasVisible = true;
            } else {
                handUpdate(canvas, false, cv::Point3f());
                handWasVisible = false;
            }

            drawStrokes(frame, canvas, 3, nullptr, /*highlightSelected=*/true);

            vector<::Stroke> in;
            for (const auto& s : canvas.strokes) {
                if (s.color == cv::Scalar(255, 255, 255)) continue;
                ::Stroke t;
                for (const auto& p : s.pts) t.push_back({p.x, p.y});
                in.push_back(t);
            }

            for (const Shape& sh : refineDrawing(in)) {
                if (sh.type == "circle")
                    cv::circle(frame, cv::Point(int(sh.center.x), int(sh.center.y)), int(sh.radius), {0, 255, 0}, 3);
                else {
                    vector<cv::Point> pts;
                    for (const auto& p : sh.pts) pts.emplace_back(int(p.x), int(p.y));
                    cv::polylines(frame, pts, sh.closed, {0, 255, 0}, 3);
                }
            }

            // ring around the fingertip / mouse shows the eraser or grab radius
            if (canvas.mode != Mode::Draw) {
                const bool erase = canvas.mode == Mode::Erase;
                const int r = erase ? canvas.eraserRadius : int(canvas.grabRadius);
                const cv::Scalar ring = erase ? cv::Scalar(0, 120, 255) : cv::Scalar(255, 160, 0);
                if (tipPos.x >= 0) cv::circle(frame, {int(tipPos.x), int(tipPos.y)}, r, ring, 2, cv::LINE_AA);
                if (canvas.mouse.x >= 0) cv::circle(frame, canvas.mouse, r, ring, 1, cv::LINE_AA);
            }

            drawUi(frame, canvas);
            cv::putText(frame,
                        string(ht::toString(g)) + "  " + to_string(int(fps)) + " fps   " + modeName(canvas.mode) +
                            "   " + kPaletteNames[canvas.colorIdx] + "   strokes: " + to_string(canvas.strokes.size()),
                        {10, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 2, cv::LINE_AA);

            if (firstShow) cerr << "Opening the video window...\n";
            cv::imshow(kWindow, frame);
            if (firstShow) { cerr << "Window shown.\n"; firstShow = false; }

            const int key = cv::waitKey(1) & 0xFF;
            if (key == 27) { cerr << "Esc pressed.\n"; break; }
            if (key == 'c' || key == 'C') clearAll(canvas);
            if (key == 'u' || key == 'U' || key == 'z' || key == 'Z' || key == 8) undo(canvas);
            if (key == 'r' || key == 'R' || key == 'y' || key == 'Y') redo(canvas);
            if (key == 'd' || key == 'D') setMode(canvas, Mode::Draw);
            if (key == 'e' || key == 'E') setMode(canvas, canvas.mode == Mode::Erase ? Mode::Draw : Mode::Erase);
            if (key == 'm' || key == 'M') setMode(canvas, canvas.mode == Mode::Move ? Mode::Draw : Mode::Move);
            if (key == 'g' || key == 'G') pressUi(canvas, 5);
            if (key >= '1' && key < '1' + kPaletteSize) setColor(canvas, key - '1');
            if (key == 's' || key == 'S') saveDrawing(canvas);
            if (key == 'x' || key == 'X') exportDrawingOnly(canvas);
        }
        cerr << "Finished after " << frames << " frames.\n";
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}