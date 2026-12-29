# 3D Hand Tracking + AI Model Improvisation (with RAG)

Project notes from our design discussion so far. Items marked **Decided** were chosen by you; items marked **Suggested** are my recommendations that are still open.

---

## 1. Core Idea (Decided, do not change)

Track the user's **hand movements and gestures** to create the **base of a 3D model**. Then an **AI improvises on that model** according to the user's instructions.

- Approach: MediaPipe's hand models (palm detector + 21-point hand landmark model), originally planned in Python.
- Goal: a **completely working** system, not just a demo of parts.
- Team: an AI/ML student (CV, gestures, AI layer) and a mechanical engineer friend (test parts, dimensional checks, domain knowledge, 3D printing the outputs).

### Platform decisions (Decided, latest)

- **Language: C++ for the whole project**, including the model/AI side (no Python).
- **Deployment: a desktop application, not a web app.** This removes the browser/three.js viewer from the plan; the viewer must be a native one.
- **Current folder layout** (nothing was created yet when this was decided):

```
data/
doc/
model/
src/
  hand_tracker/
  render/
```

---

## 2. Overall Pipeline

```
Webcam -> MediaPipe Hands (21 3D landmarks)
       -> Smoothing (One Euro filter)
       -> Gesture recognition (draw / sculpt / rotate / confirm)
       -> 3D trajectory capture -> point cloud / voxel grid
       -> Mesh generation (marching cubes -> base 3D model)
       -> AI improvisation (base model + instruction [+ RAG context])
       -> Viewer + export (OBJ / STL / GLB)
```

---

## 3. Stage 1: Hand Movement to Base 3D Model

- **Draw mode (pinch held):** record the fingertip's 3D path as a stroke, then thicken it into a tube to get volume.
- **Sculpt mode (open-hand sweep):** volume swept by the palm is added to a voxel grid.
- **Meshing:** voxel grid / point cloud to mesh with marching cubes, then smooth (C++ library options in section 10).

**Depth:** MediaPipe gives only relative z from a single webcam. Improve stability by combining z with apparent hand size (bigger = closer), and consider the metric `world` landmarks the landmark model already outputs, anchored to the wrist's screen position.

### Gesture set (starting point)

| Gesture | Action |
|---|---|
| Thumb-index pinch | Draw 3D stroke |
| Open palm sweep | Sculpt / add volume |
| Fist | Grab and rotate model |
| Two-hand pinch, change distance | Scale |
| Thumbs up | Confirm base model / confirm retrieved match |
| Swipe left | Undo |

Start with rule-based logic on landmark distances and angles; train a small landmark classifier later if more gestures are needed.

---

## 4. Stage 2: AI Improvisation

The base model is rough, so the AI refines it from a text instruction.

Options discussed:
1. Render the base mesh from several angles, combine with the instruction, and generate a refined model with an image-to-3D model (TripoSR, Stable Fast 3D, Hunyuan3D, Tripo API) or image-conditioned diffusion with depth/normal maps.
2. A simpler first version: an LLM reads the render and instruction, then applies mesh operations (smooth, subdivide, scale parts, add features) with a C++ mesh library (section 10).

Each new instruction takes the current model as the new base, so refinement is iterative.

---

## 5. Why RAG (Decided)

The industry updates constantly: new tools, library versions, techniques, and models. RAG lets the AI use current knowledge by updating **data**, not code or prompts.

RAG sits **only in the AI improvisation stage**; hand tracking and base-model creation are unchanged.

### Knowledge base contents (Decided)

1. **New documents on technical terms** (docs, glossary, release notes). Maps instructions like "chamfer", "loft", "shell with 2 mm walls" to concrete operations and current APIs.
2. **Recent complex 3D CAD models.** Worked examples of real structure, features, and proportions.

**Suggested indexing for each CAD model:**
- Text description (what it is, its features)
- Metadata: category, dimensions, feature list, source, date, license
- A few rendered views embedded with an image model (e.g. CLIP) for shape-similarity search
- Raw file stored as a reference, not embedded
- Tagged **key dimensions** (e.g. inner diameter, length, hole spacing) so resizing is meaningful
- Date tags so newer entries can be preferred

**Suggested sources** (check licenses first): ABC, Fusion 360 Gallery, DeepCAD, Thingi10K, Objaverse. A small, curated set beats thousands of random models; the mechanical friend can curate and write descriptions and feature tags.

---

## 6. Input Modes and Flow (Decided)

The user decides whether to provide a base model.

```
User instruction
      |
      +- A) Uploads a reference / base model -----------+
      +- B) Draws a base with 3D hand tracking ---------+--> Base model --> AI modifies per instruction
      +- C) Gives nothing, only text                     |
             |                                           |
             v                                           |
        RAG retrieval                                    |
        +- best whole-model match -----------------------+
        +- matching parts from several models ---------> Base model
```

- **A and B** both end up as a mesh, so they can share one input format.
- **C**: the AI retrieves the **best match, or matching parts**, from the RAG.
- Everything after "Base model" is shared code regardless of how the base arrived.

### Suggested handling for C
- Use a **similarity threshold**: strong match uses the whole model; weak match breaks the instruction into components and retrieves parts; no match asks the user for a hand-drawn base.
- Show the retrieved match and ask for confirmation (a thumbs-up gesture) before modifying it.
- **Scope suggestion:** first version = A + B + whole-model retrieval for C. Part-level retrieval and automatic assembly come in a later phase, since parts must be indexed at part level and then placed and scaled relative to each other (initially the user can position parts with gestures).

---

## 7. Retrieve, Then Resize (Decided)

For text-only requests, the AI retrieves a matching model and then **resizes** it, because a real model with real proportions is more accurate than an approximation.

**Caution (Suggested):** uniform scaling distorts parts (wall thickness, hole sizes, fillets all scale). Resize only the key dimensions that matter and hold the rest fixed. This is why each stored model needs tagged key dimensions.

---

## 8. Runtime Data Collection (Decided)

Models that users upload at runtime can be added to the RAG, but not blindly, because bad data lowers accuracy.

```
User uploads model
      |
Staging store (temporary; usable by that user/session only)
      |
Evaluation gate
      +- Quality checks: valid mesh, watertight, sane scale/units, not corrupted
      +- Duplicate check: too close to an existing entry?
      +- Utility check: does adding it improve or degrade results?
      +- Metadata: description, category, key dimensions, source, date
      |
Promote to main knowledge base, or discard
```

### Utility check (Suggested)
Keep a fixed **test set** of queries with known good answers (30-50, written with the mechanical friend). Run it before and after adding the candidate. Promote if retrieval and outputs improve or stay equal; reject if they get worse.

### Automation, logging, and removal (Decided)
- **Adding can be fully automated.**
- **Keep a log** of every decision (what was uploaded, scores before/after, promoted or rejected, why) so it can be analysed manually.
- **Backup and deletion method:** any added item must be removable from the vector database **without disturbing other entries**.

**Suggested implementation notes:**
- Give every item a unique ID plus provenance metadata (source, timestamp, uploader/session, evaluation scores) and delete strictly by ID.
- Use a vector store with delete-by-ID support (e.g. Chroma), or FAISS with an ID-mapped index, since plain FAISS flat indexes make removal awkward.
- Take a snapshot/backup of the database before each automated promotion so a bad batch can be rolled back, then re-run the test set after a deletion to confirm nothing else changed.
- Treat uploaded files as untrusted (validate format and size) and ask for consent before promoting a user's upload to the shared base (privacy / license).

---

## 9. Accuracy Controls (Decided: low temperature)

- Keep the LLM **temperature as low as possible** (0 or near it) for anything producing parameters, plans, or code, since strict accuracy is required.
- Caveat: low temperature gives consistency, not correctness, and outputs are not guaranteed identical even at 0.

**Suggested complement:** have the LLM output **structured values** (e.g. `inner_diameter: 20`), apply them with normal code, then **measure the resulting model and verify** it against the request. If verification fails, retry or report. This deterministic check is the main source of accuracy.

---

## 10. Tech Stack (C++ / desktop)

**Hand tracking (implemented, see section 13):** OpenCV (`videoio`, `imgproc`, `dnn`), MediaPipe palm and landmark models converted to ONNX.

**Suggested for the next stages (not yet decided, to confirm):**

| Need | Options |
|---|---|
| Mesh processing, marching cubes | write marching cubes yourself, or use libigl / CGAL / VTK / Open3D (C++ API) |
| Native 3D viewer and UI | OpenGL + Dear ImGui, or Qt (Qt3D / QOpenGLWidget) |
| Embeddings (RAG) | ONNX Runtime running a small text embedding model; CLIP image model for shape views |
| Vector search | hnswlib (header-only) or FAISS C++, with a delete-by-ID strategy (section 8) |
| Metadata and logs | SQLite |
| LLM | hosted API through libcurl, or a local model through llama.cpp (4 GB VRAM limits model size) |
| Build | CMake, with vcpkg or Conan for dependencies |

Note: the whole RAG layer (embeddings, vector search, LLM calls) now has to be built in C++, which is more work than in Python. It is worth deciding early which parts can be separate processes or libraries.

---

## 11. Roadmap (Suggested)

1. **Stage 1 (done as base code):** webcam capture, palm detection, 21 landmarks, One Euro smoothing, rule-based gestures, 3D stroke capture to CSV.
2. **Stage 2:** tune and test on real hands; add rotate/scale gestures with two hands; make the stroke/voxel capture solid.
3. **Stage 3:** mesh generation (tube or voxel + marching cubes), native 3D viewer in `src/render`, mesh import/export (OBJ/STL).
4. **Stage 4:** AI modification stage (instruction + base model, structured parameters, verification).
5. **Stage 5:** RAG: terms first, then CAD models; input modes A/B/C; retrieve-and-resize.
6. **Stage 6:** staging + evaluation gate, logging, deletion/backup, polish, demo.

---

## 12. Open Questions

1. Part-level retrieval and assembly: include in the first version, or defer? (Suggested: defer.)
2. LLM: hosted API or local (llama.cpp)? Affects how much retrieved context can be used and whether the app works offline.
3. Embedding model and vector DB (hnswlib vs FAISS), and how deletion by ID is handled.
4. Which key dimensions to tag for the first set of CAD models (needs the mechanical friend).
5. Size and contents of the evaluation test set.
6. Depth strategy: single webcam with relative z, or a second camera / depth sensor later.
7. Native viewer: Dear ImGui + OpenGL, or Qt?
8. Hand tracking speed: OpenCV DNN on CPU first; move to ONNX Runtime (GPU / DirectML) only if the frame rate is too low.

---

## 13. Hand Tracking Module (C++), first version

Location: `src/hand_tracker/`, built as a static library used by `src/main.cpp` (`hand_demo`).

| File | Role |
|---|---|
| `types.h` | `Hand` (21 image landmarks + 21 metric world landmarks, confidence, handedness) and landmark indices |
| `palm_detector.*` | MediaPipe palm detector (192x192 ONNX), SSD anchors generated in code, box and 7 palm points, NMS |
| `hand_pose.*` | Crops and rotates the hand upright, runs the 224x224 landmark model, maps landmarks back to the image |
| `hand_tracker.*` | Combines both: `process(frame)` returns hands |
| `one_euro_filter.h` | One Euro filter and `LandmarkSmoother` for all 21 points |
| `gesture.*` | Rule-based gestures: Pinch (with hysteresis), Open palm, Fist, Thumbs up |
| `main.cpp` | Webcam loop, skeleton overlay, pinch-to-draw 3D stroke, FPS; keys: C clear, S save `data/stroke.csv`, Esc quit |

**How it works:** the code is a C++ port (OpenCV DNN) of the OpenCV Zoo reference implementation of the MediaPipe models (`MPPalmDet` and `MPHandPose`), so MediaPipe itself is not needed. MediaPipe's official hand landmarker documentation covers Web, Android, Python and iOS, and building MediaPipe's C++ code on Windows requires Bazel and extra work, which is why this route was chosen.

**Model files** (must be added by you, see `model/README.md`):
- `palm_detection_mediapipe_2023feb.onnx`
- `handpose_estimation_mediapipe_2023feb.onnx`

**What was verified:**
- The generated palm anchors match the reference's 2016 anchors.
- Palm preprocessing, palm decoding, hand crop/rotation preprocessing and landmark postprocessing give the same numbers as the Python reference on test inputs (differences about 1e-5 in coordinates, and at most one 8-bit level in the image crops, apart from a thin border band of the rotated image caused by an OpenCV version difference).
- The gesture rules and the smoothing filter behave as expected on synthetic hands.
- The code compiles with OpenCV 4.6 on Linux.

**What was NOT verified:** running it on a real webcam with the real model files (the model files could not be downloaded in the test environment). Frame rate, gesture thresholds (pinch 0.25 to enter and 0.40 to leave, relative to palm length) and smoothing values (`minCutoff 1.0`, `beta 5.0`) are starting values that need tuning on your hand and camera.

**Known limits of this base version:**
- Palm detection runs on every frame (simple, but slower than tracking from the previous frame).
- One hand only (`maxHands = 1`).
- The left/right label is unreliable because the frame is mirrored before detection.
- Thumbs-up assumes an upright hand in the image.
- The z value is relative to the wrist and noisy; it is not a real depth.

---

## 14. Build and Run

Requirements: a C++17 compiler, CMake 3.16 or newer, OpenCV 4.x with the `dnn` module.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/hand_demo --model-dir model        (Windows: build\Release\hand_demo.exe)
```

On Windows, point CMake at your OpenCV install with `-DOpenCV_DIR=<path to opencv build folder>` and make sure the OpenCV DLLs are on `PATH` or next to the executable. Build in **Release**: DNN inference is very slow in Debug.


---

## 15. Palette, Grouping, and Refined Export Updates

- **White palette entry:** Added white (`#FFFFFF`, key `7`) to the color palette; white strokes bypass `refineDrawing()` and keep their raw points.
- **Stroke grouping:** Added a `Group` button (key `G`) to select 2+ strokes and merge them under a shared `group` id so they move, erase, and export together without connecting lines.
- **Refined dark-gray PNG export:** `Save` now refines non-white strokes per color with `refineDrawing()` (preserving colors and raw white strokes) and writes a plain dark-gray PNG without the camera feed.
