import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("best_model.h5")

# IMPORTANT: match this with your dataset classes
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

# =========================
# PREDICTION FUNCTION
# =========================
def predict_image(img_path):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(256, 256))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    class_idx = np.argmax(preds)
    confidence = preds[0][class_idx]

    return class_names[class_idx], confidence

# =========================
# UPLOAD FUNCTION
# =========================
def upload_image():
    file_path = filedialog.askopenfilename()

    if file_path:
        img = Image.open(file_path)
        img = img.resize((250, 250))
        img = ImageTk.PhotoImage(img)

        panel.config(image=img)
        panel.image = img

        label, conf = predict_image(file_path)

        result_label.config(
            text=f"Prediction: {label}\nConfidence: {conf:.2f}"
        )

# =========================
# GUI WINDOW
# =========================
root = tk.Tk()
root.title("Brain Tumor Detection")
root.geometry("400x500")

title = tk.Label(root, text="Brain Tumor Classifier", font=("Arial", 16))
title.pack(pady=10)

btn = tk.Button(root, text="Upload MRI Image", command=upload_image)
btn.pack(pady=10)

panel = tk.Label(root)
panel.pack()

result_label = tk.Label(root, text="", font=("Arial", 12))
result_label.pack(pady=20)

root.mainloop()