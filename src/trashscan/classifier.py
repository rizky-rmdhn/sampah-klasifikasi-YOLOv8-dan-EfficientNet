import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from PIL import Image
from .utils import find_model

CLASS_NAMES = ["anorganik", "organik"]


class Classifier:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = find_model("best_model.h5")
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(
                f"EfficientNet model not found. Place best_model.h5 in ./ or run 'trashscan download-models'"
            )

        base = EfficientNetB0(weights=None, include_top=False, input_shape=(224, 224, 3))
        x = base.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.3)(x)
        x = Dense(256, activation="relu")(x)
        x = Dropout(0.2)(x)
        out = Dense(2, activation="softmax")(x)
        self.model = Model(inputs=base.input, outputs=out)
        self.model.load_weights(model_path)
        self.model.trainable = False

    def predict(self, crop: Image.Image):
        crop_224 = crop.resize((224, 224))
        arr = np.expand_dims(preprocess_input(np.array(crop_224)), 0)
        pred = self.model.predict(arr, verbose=0)
        cls_id = int(np.argmax(pred[0]))
        conf = float(np.max(pred[0]) * 100)
        return CLASS_NAMES[cls_id], conf
