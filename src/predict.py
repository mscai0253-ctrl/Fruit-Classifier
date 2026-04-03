import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("model/fruit_model.h5")

# Load classes
with open("model/classes.txt") as f:
    class_names = [line.strip() for line in f.readlines()]

def predict_image(img):
    img = img.resize((100,100))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)

    index = np.argmax(pred)
    confidence = np.max(pred)

    return class_names[index], confidence