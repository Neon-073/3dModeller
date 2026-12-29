# Models

Put these two ONNX files in this folder (they are not in the repo because they are binary files):

- `palm_detection_mediapipe_2023feb.onnx`
- `handpose_estimation_mediapipe_2023feb.onnx`

They are MediaPipe's palm detector and hand landmark models converted to ONNX by the
OpenCV Zoo project (Apache 2.0 licence):

- https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe
- https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe

The files are stored with Git LFS. Either:

1. `git lfs install`, then `git clone https://github.com/opencv/opencv_zoo`, and copy the two files here; or
2. open each `.onnx` file on GitHub and use "Download raw file".

Use the full-precision `2023feb.onnx` files, not the `int8` ones (the int8 hand pose model gives poor results).
