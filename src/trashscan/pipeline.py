import os
import cv2
import numpy as np
from PIL import Image
from .detector import Detector
from .classifier import Classifier


class Pipeline:
    def __init__(self, yolo_path=None, eff_path=None):
        self.detector = Detector(yolo_path)
        self.classifier = Classifier(eff_path)

    def run(self, image: Image.Image, conf=0.15, iou=0.4, max_det=100):
        boxes, img_np = self.detector.detect(image, conf, iou, max_det)
        detections = []
        img_result = img_np.copy()

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            crop = img_np[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_pil = Image.fromarray(crop)
            label, conf_val = self.classifier.predict(crop_pil)

            detections.append({
                "no": i + 1,
                "label": label,
                "conf": conf_val,
                "crop": crop_pil,
                "box": (x1, y1, x2, y2),
            })

            color = (0, 200, 83) if label == "organik" else (255, 61, 0)
            cv2.rectangle(img_result, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf_val:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(img_result, (x1, max(y1 - 20, 0)), (x1 + tw + 4, max(y1, 20)), color, -1)
            cv2.putText(img_result, text, (x1 + 2, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        return detections, img_result
