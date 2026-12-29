#pragma once
// Turns rough hand-drawn strokes into clean 2D shapes. No training data or libraries needed.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
using namespace std;

struct Pt { float x, y; };
using Stroke = vector<Pt>;
struct Shape { string type; Stroke pts; Pt center{0, 0}; float radius = 0; bool closed = false; };

namespace refine {
const float PI = 3.14159265f;
inline float dist(Pt a, Pt b) { return hypot(a.x - b.x, a.y - b.y); }

inline float length(const Stroke& s) {
    float L = 0;
    for (size_t i = 1; i < s.size(); i++) L += dist(s[i - 1], s[i]);
    return L;
}

// Join strokes whose ends are within 'gap' pixels of each other.
inline vector<Stroke> join(vector<Stroke> in, float gap) {
    in.erase(remove_if(in.begin(), in.end(), [](const Stroke& s) { return s.size() < 2; }), in.end());
    for (size_t i = 0; i < in.size(); i++) {
        for (size_t j = i + 1; j < in.size(); j++) {
            Stroke a = in[i], b = in[j];
            if (dist(a.back(), a.front()) <= gap && length(a) > 3 * gap) break; // already closed
            if (dist(a.back(), b.front()) <= gap) {}
            else if (dist(a.back(), b.back()) <= gap) reverse(b.begin(), b.end());
            else if (dist(a.front(), b.back()) <= gap) swap(a, b);
            else if (dist(a.front(), b.front()) <= gap) reverse(a.begin(), a.end());
            else continue;
            a.insert(a.end(), b.begin(), b.end());
            in[i] = a;
            in.erase(in.begin() + j);
            j = i; // search again from the start
        }
    }
    return in;
}

// Evenly spaced points, so drawing speed does not bias the fit.
inline Stroke resample(const Stroke& s, int n = 128) {
    float step = length(s) / (n - 1), acc = 0;
    Stroke out{s.front()};
    Pt prev = s.front();
    for (size_t i = 1; i < s.size(); i++) {
        float d = dist(prev, s[i]);
        while (step > 0 && acc + d >= step) {
            float t = (step - acc) / d;
            prev = {prev.x + t * (s[i].x - prev.x), prev.y + t * (s[i].y - prev.y)};
            out.push_back(prev);
            d = dist(prev, s[i]);
            acc = 0;
        }
        acc += d;
        prev = s[i];
    }
    return out;
}

inline float segDist(Pt p, Pt a, Pt b) {
    float dx = b.x - a.x, dy = b.y - a.y, l2 = dx * dx + dy * dy;
    float t = l2 > 0 ? clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / l2, 0.f, 1.f) : 0.f;
    return dist(p, {a.x + t * dx, a.y + t * dy});
}

// Ramer-Douglas-Peucker: keeps only the important corner points.
inline void rdp(const Stroke& s, int lo, int hi, float eps, Stroke& out) {
    float best = 0; int k = -1;
    for (int i = lo + 1; i < hi; i++) {
        float d = segDist(s[i], s[lo], s[hi]);
        if (d > best) { best = d; k = i; }
    }
    if (best > eps) { rdp(s, lo, k, eps, out); rdp(s, k, hi, eps, out); }
    else out.push_back(s[hi]);
}

inline Stroke corners(const Stroke& s, bool closed) {
    float eps = 0.025f * length(s);
    Stroke out{s.front()};
    if (!closed) { rdp(s, 0, s.size() - 1, eps, out); return out; }
    int far = 0;
    for (size_t i = 1; i < s.size(); i++) if (dist(s[0], s[i]) > dist(s[0], s[far])) far = i;
    rdp(s, 0, far, eps, out);
    rdp(s, far, s.size() - 1, eps, out);
    out.pop_back();
    // Remove points that sit on a nearly straight edge.
    for (size_t i = 0; out.size() > 3 && i < out.size();) {
        Pt a = out[(i + out.size() - 1) % out.size()], b = out[i], c = out[(i + 1) % out.size()];
        float turn = fabs(remainder(atan2(c.y - b.y, c.x - b.x) - atan2(b.y - a.y, b.x - a.x), 2 * PI));
        if (turn < 25 * PI / 180 || dist(a, b) < 2 * eps) out.erase(out.begin() + i);
        else i++;
    }
    return out;
}

// If all four corners are close to 90 degrees, fit a true rectangle.
inline bool toRectangle(Stroke& c, const Stroke& all) {
    float sx = 0, sy = 0;
    for (int i = 0; i < 4; i++) {
        Pt a = c[(i + 3) % 4], b = c[i], d = c[(i + 1) % 4];
        float cosv = ((a.x - b.x) * (d.x - b.x) + (a.y - b.y) * (d.y - b.y)) / (dist(a, b) * dist(d, b));
        if (fabs(cosv) > 0.4f) return false;
        float ang = 4 * atan2(d.y - b.y, d.x - b.x), w = dist(b, d);
        sx += w * cos(ang); sy += w * sin(ang);
    }
    float th = atan2(sy, sx) / 4;
    if (fabs(th) < 8 * PI / 180) th = 0; // snap to level
    float cs = cos(th), sn = sin(th);
    vector<float> u, v;
    for (Pt p : all) { u.push_back(p.x * cs + p.y * sn); v.push_back(-p.x * sn + p.y * cs); }
    sort(u.begin(), u.end()); sort(v.begin(), v.end());
    int lo = u.size() * 0.04, hi = u.size() - 1 - lo; // ignore overshoots
    auto back = [&](float a, float b) { return Pt{a * cs - b * sn, a * sn + b * cs}; };
    c = {back(u[lo], v[lo]), back(u[hi], v[lo]), back(u[hi], v[hi]), back(u[lo], v[hi])};
    return true;
}

inline Shape fit(const Stroke& raw, float gap) {
    Stroke s = resample(raw);
    float L = length(s);
    Shape out;
    out.closed = dist(s.front(), s.back()) <= max(gap, 0.08f * L);

    if (!out.closed) {
        float dev = 0;
        for (Pt p : s) dev = max(dev, segDist(p, s.front(), s.back()));
        if (dev < 0.06f * dist(s.front(), s.back())) {
            Pt a = s.front(), b = s.back();
            float dx = fabs(b.x - a.x), dy = fabs(b.y - a.y);
            if (dy < 0.12f * dx) a.y = b.y = (a.y + b.y) / 2;      // horizontal
            else if (dx < 0.12f * dy) a.x = b.x = (a.x + b.x) / 2; // vertical
            out.type = "line"; out.pts = {a, b};
            return out;
        }
    } else {
        Pt c{0, 0};
        for (Pt p : s) { c.x += p.x / s.size(); c.y += p.y / s.size(); }
        float r = 0, var = 0;
        for (Pt p : s) r += dist(p, c) / s.size();
        for (Pt p : s) var += pow(dist(p, c) - r, 2) / s.size();
        if (sqrt(var) / r < 0.07f) { out.type = "circle"; out.center = c; out.radius = r; return out; }
    }

    out.pts = corners(s, out.closed);
    if (out.closed && out.pts.size() == 4 && toRectangle(out.pts, s)) out.type = "rectangle";
    else if (out.closed && out.pts.size() == 3) out.type = "triangle";
    else if (out.pts.size() <= 8) out.type = out.closed ? "polygon" : "polyline";
    else { // freeform: keep the shape, just smooth the jitter
        out.type = "curve"; out.pts = s;
        for (int k = 0; k < 4; k++)
            for (size_t i = 1; i + 1 < out.pts.size(); i++)
                out.pts[i] = {(out.pts[i - 1].x + 2 * out.pts[i].x + out.pts[i + 1].x) / 4,
                              (out.pts[i - 1].y + 2 * out.pts[i].y + out.pts[i + 1].y) / 4};
    }
    return out;
}
} // namespace refine

inline vector<Shape> refineDrawing(const vector<Stroke>& strokes, float gap = 25) {
    vector<Shape> out;
    for (const Stroke& s : refine::join(strokes, gap))
        if (refine::length(s) > gap) out.push_back(refine::fit(s, gap)); // skip stray dots
    return out;
}
