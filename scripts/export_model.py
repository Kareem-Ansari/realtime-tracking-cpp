"""Download the pretrained YOLO11n detector and export it to ONNX.

    python scripts/export_model.py            # writes models/yolo11n_fp32.onnx

The weights are trained on COCO (80 everyday classes; class 0 is "person") and
are published by Ultralytics under the AGPL-3.0 license. They are downloaded
here and are not committed to this repo.
Needs: pip install ultralytics onnx
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=320, help="square input size in pixels")
args = ap.parse_args()

Path("models").mkdir(exist_ok=True)
model = YOLO("yolo11n.pt")  # downloaded on first use
exported = model.export(format="onnx", imgsz=args.size, opset=13, simplify=False, dynamic=False)
dest = Path("models") / "yolo11n_fp32.onnx"
shutil.move(exported, dest)
for leftover in (Path("yolo11n.pt"),):
    if leftover.exists():
        shutil.move(str(leftover), Path("models") / leftover.name)
print(f"Wrote {dest} ({dest.stat().st_size / 1e6:.1f} MB), input {args.size} x {args.size}")
