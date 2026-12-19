# Real-time detection and tracking pipeline in C++17

A multithreaded C++ program that reads frames from a camera, a phone stream or a video file, detects objects with a quantized YOLO11n model, tracks them with SORT, and reports how fast each stage runs. It runs on a laptop and on a Raspberry Pi 5.

It joins two earlier projects into one system: the C++ ONNX Runtime inference code from [edge-defect-inspect](https://github.com/Kareem-Ansari/edge-defect-inspect) and the tracker from [sort-cpp](https://github.com/Kareem-Ansari/sort-cpp).

## Design

```
capture thread --> [frame queue] --> detect thread --> [result queue] --> main thread
(camera or file)    bounded           (ONNX Runtime)     bounded           (SORT, drawing, output)
```

- **Three threads, one per stage.** The camera keeps being read while the model is busy with the previous frame.
- **Bounded queues.** If the detector is slower than the camera, an unbounded queue would grow forever and every frame would arrive later than the last. Each queue holds at most 4 items by default (`--queue`).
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
python scripts/export_model.py --size 640              # models/yolo11n_fp32.onnx
python scripts/quantize_int8.py videos/pedestrians.avi # models/yolo11n_int8.onnx
```

The detector is YOLO11n with its standard COCO weights (class 0 is "person"). The weights are published by Ultralytics under AGPL-3.0; they are downloaded by the script and not included in this repo.

## Run

```bash
./build/rt_track --source 0 --model models/yolo11n_int8.onnx --classes 0 --show          # a camera
./build/rt_track --source videos/pedestrians.avi --model models/yolo11n_int8.onnx --classes 0 --out tracked.mp4
./build/rt_track --source videos/pedestrians.avi --model models/yolo11n_int8.onnx --classes 0 --pace  # file played like a camera
./build/rt_track --help
```

`--source` takes a camera index, a file path, or a stream URL such as the one a phone camera app gives.

## Results

Test video: `vtest.avi` from the OpenCV samples (795 frames, 768 x 576, 10 frames per second, people walking past a fixed camera). Model input 640 x 640, people only (`--classes 0`), ONNX Runtime 1.29 on CPU with its default thread count. No window or video writing during the benchmark. Every row is in `results/bench.csv`. The queue-size-4 rows come from `scripts/bench.sh`; the two queue-size-1 rows are the same paced command with `--queue 1` added.

```bash
mkdir -p videos
curl -L -o videos/pedestrians.avi https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi
bash scripts/bench.sh videos/pedestrians.avi "Raspberry Pi 5"
```

### Video played at its real frame rate (behaves like a camera)

`--pace` hands out frames at 10 per second and the frame queue drops the oldest frame when full. Latency is measured from the moment a frame is read to the moment its tracks are ready.

| Device | Model | Queue size | Frames dropped | Latency median | Latency 95th pct |
|---|---|---|---|---|---|
| Raspberry Pi 5 | FP32 | 4 | 335 of 795 (42%) | 526 ms | 569 ms |
| Raspberry Pi 5 | FP32 | 1 | 339 of 795 (43%) | 225 ms | 269 ms |
| Raspberry Pi 5 | INT8 | 4 | 0 | 75 ms | 76 ms |
| Raspberry Pi 5 | INT8 | 1 | 0 | 75 ms | 77 ms |
| Apple M4 | FP32 | 4 | 0 | 22 ms | 24 ms |
| Apple M4 | INT8 | 4 | 0 | 20 ms | 22 ms |

- **Quantization decides whether the Pi keeps up.** FP32 inference takes 168 ms and a frame arrives every 100 ms, so it cannot. INT8 takes 69 ms and processes every frame.
- **Queue size is a latency budget.** When the detector is behind, the queue stays full and every frame waits behind the ones ahead of it. Cutting the queue from 4 to 1 dropped the same share of frames and cut median latency from 526 ms to 225 ms.
- **Latency stays bounded.** With the blocking policy the same FP32 run sits at 1,045 ms, and on a live camera it would grow for as long as the camera runs.

### Video read as fast as possible (throughput)

| Device | Model | Three-thread pipeline | One-loop baseline | Inference per frame |
|---|---|---|---|---|
| Apple M4 | FP32 | 58.2 FPS | 53.4 FPS | 16.1 ms |
| Apple M4 | INT8 | 75.1 FPS | 63.1 FPS | 11.8 ms |
| Raspberry Pi 5 | FP32 | 5.7 FPS | 5.8 FPS | 167.1 ms |
| Raspberry Pi 5 | INT8 | 12.7 FPS | 12.7 FPS | 70.1 ms |

- **The threads add 9 to 19% on the M4 and nothing on the Pi.** On the Pi inference is over 90% of the work per frame and ONNX Runtime already uses all four cores for it, so there is nothing left to run in parallel. The threads are there so a slow detector never stalls the camera, not for speed.
- **INT8 is 2.2x faster than FP32 on the Pi** (12.7 against 5.7 FPS) and 1.3x on the M4.
- Tracking costs about 0.02 ms per frame; decoding and NMS about 1.4 ms on the Pi.

### Live camera

MacBook built-in camera, INT8, with the preview window open: 29.7 FPS (the camera's own rate), median latency 32 ms, no frames dropped.

### What was not measured

- **Accuracy.** This video has no ground-truth labels, so there are no detection or tracking scores here. Both models averaged 5.5 tracked people per frame, which only shows they behave alike. Tracker accuracy on MOT17 is in [sort-cpp](https://github.com/Kareem-Ansari/sort-cpp).
- **A camera on the Pi.** The Pi runs used the paced video file, not a live camera.
- **Other input sizes.** 640 was chosen because people in this video are about 80 pixels tall; a 320 input would be faster and miss more of them.
