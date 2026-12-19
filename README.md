# Real-time detection and tracking pipeline in C++17

A multithreaded C++ program that reads frames from a camera, a phone stream or a video file, detects objects with a quantized YOLO11n model, tracks them with SORT, and reports how fast each stage runs. It runs on a laptop and on a Raspberry Pi 5.

It joins two earlier projects into one system: the C++ ONNX Runtime inference code from [edge-defect-inspect](https://github.com/Kareem-Ansari/edge-defect-inspect) and the tracker from [sort-cpp](https://github.com/Kareem-Ansari/sort-cpp).

## Design

```
capture thread --> [frame queue] --> detect thread --> [result queue] --> main thread
(camera or file)    bounded           (ONNX Runtime)     bounded           (SORT, drawing, output)
```

- **Three threads, one per stage.** The camera keeps being read while the model is busy with the previous frame.
- **Bounded queues.** If the detector is slower than the camera, an unbounded queue would grow forever and every frame would arrive later than the last. Each queue holds at most 4 items.
- **Two overflow policies** (`include/bounded_queue.hpp`):
  - *Drop oldest*, for a live camera or stream. A fresh frame is worth more than a stale one, so the oldest waiting frame is discarded and counted.
  - *Block*, for a video file. The reader waits, so every frame is processed and results repeat exactly.
- **Clean shutdown.** When the source ends, the capture thread closes the frame queue; the detect thread drains it and closes the result queue; the main thread drains that and joins both threads.
- **The main thread owns the window.** macOS only allows windows to be driven from the main thread, so tracking, drawing and display run there.
- **Letterboxing.** Camera frames are wide. They are scaled to fit the model's square input with the aspect ratio kept and padded with grey, and boxes are mapped back by removing the padding and dividing by the scale.
- **A one-loop baseline** (`--mode sequential`) does the same work on a single thread, to measure what the threads buy.

The queue is the only state shared between threads. Its tests run under ThreadSanitizer in CI, which fails the build on any data race.

## Layout

| Path | What it holds |
|---|---|
| `include/bounded_queue.hpp` | Thread-safe bounded queue: mutex, two condition variables, block or drop-oldest |
| `src/main.cpp` | The pipeline: threads, queues, timing, output |
| `src/detector.cpp` | ONNX Runtime inference, letterbox, box decoding, NMS |
| `src/tracker.cpp`, `kalman.cpp`, `hungarian.cpp` | SORT tracker, from sort-cpp |
| `tests/test_queue.cpp` | Queue tests, including 4 producers and 3 consumers at once |
| `tests/test_detector.cpp` | Letterbox, decoding and NMS tests (no model needed) |
| `scripts/export_model.py` | Downloads pretrained YOLO11n and exports it to ONNX |
| `scripts/quantize_int8.py` | Quantizes it to 8-bit, calibrated on frames from a video |
| `scripts/bench.sh` | Runs the benchmark matrix on one video |

## Build

Needs CMake, a C++17 compiler, OpenCV and Eigen.

- macOS: `brew install cmake opencv eigen`
- Raspberry Pi OS or Ubuntu: `sudo apt install -y cmake g++ libopencv-dev libeigen3-dev`

```bash
bash scripts/build.sh
```

## Prepare the model

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-scripts.txt
python scripts/export_model.py                  # models/yolo11n_fp32.onnx
python scripts/quantize_int8.py videos/walk.mp4 # models/yolo11n_int8.onnx
```

The detector is YOLO11n with its standard COCO weights (class 0 is "person"). The weights are published by Ultralytics under AGPL-3.0; they are downloaded by the script and not included in this repo.

## Run

```bash
./build/rt_track --source 0 --model models/yolo11n_int8.onnx --classes 0 --show          # a camera
./build/rt_track --source videos/walk.mp4 --model models/yolo11n_int8.onnx --classes 0 --out tracked.mp4
./build/rt_track --source videos/walk.mp4 --model models/yolo11n_int8.onnx --classes 0 --pace  # file played like a camera
./build/rt_track --help
```

`--source` takes a camera index, a file path, or a stream URL such as the one a phone camera app gives.
