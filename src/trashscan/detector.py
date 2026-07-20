import os
import numpy as np
from PIL import Image
from ultralytics import YOLO
from .utils import find_model


class Detector:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = find_model("YOLOv8m.pt")
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(
                f"YOLO model not found. Place YOLOv8m.pt in ./ or run 'trashscan download-models'"
            )
        self.model = YOLO(model_path)

    def detect(self, image: Image.Image, conf=0.15, iou=0.4, max_det=100):
        img_np = np.array(image)
        results = self.model(img_np, conf=conf, iou=iou, max_det=max_det)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        return boxes, img_np
