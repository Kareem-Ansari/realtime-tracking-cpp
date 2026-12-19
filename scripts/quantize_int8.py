"""Quantize the ONNX detector to 8-bit, calibrating on frames from a video.

    python scripts/quantize_int8.py videos/walk.mp4
    python scripts/quantize_int8.py videos/walk.mp4 --model models/yolo11n_fp32.onnx --frames 200

Calibration frames are letterboxed exactly as the C++ program does it, so the
value ranges seen here match the ones seen at run time. The end of the
detection head stays in float: its output mixes box coordinates (0 to 320)
with class scores (0 to 1), and one 8-bit scale for both rounds every score to 0.
Needs: pip install onnx onnxruntime opencv-python numpy
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static


def letterbox(bgr, size):
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_x, pad_y = round((size - new_w) / 2 - 0.1), round((size - new_h) / 2 - 0.1)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(bgr, (new_w, new_h))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])


class VideoFrames(CalibrationDataReader):
    """Feeds evenly spaced frames from the video to the calibrator."""

    def __init__(self, video, input_name, size, count):
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise SystemExit(f"Could not read {video}")
        wanted = set(np.linspace(0, total - 1, min(count, total)).astype(int).tolist())
        self.items = []
        for i in range(total):
            ok, frame = cap.read()
            if not ok:
                break
            if i in wanted:
                self.items.append({input_name: letterbox(frame, size)})
        self.used = len(self.items)
        self.iterator = iter(self.items)

    def get_next(self):
        return next(self.iterator, None)


def head_nodes(path):
    """Names of the nodes between the last convolutions and the output."""
    graph = onnx.load(path).graph
    producer = {out: node for node in graph.node for out in node.output}
    stack, names = [graph.output[0].name], []
    while stack:
        node = producer.get(stack.pop())
        if node is None or node.op_type == "Conv" or node.name in names:
            continue
        names.append(node.name)
        stack.extend(node.input)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="a video of the kind of scene the camera will see")
    ap.add_argument("--model", default="models/yolo11n_fp32.onnx")
    ap.add_argument("--out", default="models/yolo11n_int8.onnx")
    ap.add_argument("--frames", type=int, default=200)
    args = ap.parse_args()

    model = onnx.load(args.model)
    inp = model.graph.input[0]
    size = inp.type.tensor_type.shape.dim[2].dim_value
    reader = VideoFrames(args.video, inp.name, size, args.frames)
    excluded = head_nodes(args.model)
    quantize_static(args.model, args.out, reader, quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=excluded)
    mb = lambda p: Path(p).stat().st_size / 1e6  # noqa: E731
    print(f"Calibrated on {reader.used} frames; kept {len(excluded)} head nodes in float")
    print(f"{args.model}: {mb(args.model):.1f} MB  ->  {args.out}: {mb(args.out):.1f} MB")


if __name__ == "__main__":
    main()
