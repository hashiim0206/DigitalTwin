"""
finetune_detector.py
Fine-tunes YOLOv8 on aerial (drone) images so vehicles seen from directly
above are detected reliably. The COCO model used now misses many top-down
cars and labels north-south cars as "traffic light".

Dataset: VisDrone2019-DET (drone images with car, van, truck, bus labels).
Ultralytics downloads it automatically on first run (about 2 GB).

Needs a GPU. Options:
  * Google Colab (free T4): about 2 to 3 hours for 50 epochs at imgsz 640
  * A laptop GPU with 6 GB+ memory

Usage:
  pip install ultralytics
  python src/vision/finetune_detector.py --epochs 50
Then copy runs/detect/visdrone/weights/best.pt to models/yolov8n_visdrone.pt
and set DETECTOR in src/vision/extract_tracks.py (classes: see below).
"""

import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--model', default='yolov8n.pt', help='start from COCO weights')
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data='VisDrone.yaml', epochs=args.epochs, imgsz=args.imgsz,
                batch=16, name='visdrone', patience=15)
    # VisDrone classes: 0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van,
    # 5 truck, 6 tricycle, 7 awning-tricycle, 8 bus, 9 motor.
    # Vehicles for the twin: [3, 4, 5, 8, 9].
    metrics = model.val()
    print(metrics)


if __name__ == "__main__":
    main()
