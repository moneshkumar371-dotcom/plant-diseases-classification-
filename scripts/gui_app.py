import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import os
import random
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Path to dataset
DATASET_PATH = r"C:\Users\manes\Downloads\Plant_Disease_Classifier\dataset\train"

# Load model
model = load_model('../model/crop_disease_model.h5')

# Class names (must match training order)
class_names = ['Pepper_Bacterial_spot', 'Pepperhealthy', 'Potato_Early_blight',
               'Potato_Late_blight', 'Potatohealthy', 'Tomato_Bacterial_spot',
               'Tomato_Late_blight', 'Tomato_healthy']

# Preprocess image (128x128)
def preprocess_image(file_path):
    try:
        img = image.load_img(file_path, target_size=(128, 128))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array / 255.0
    except Exception as e:
        print(f"Image preprocessing error: {e}")
        return None

# Predict
def predict_disease(file_path):
    image_array = preprocess_image(file_path)
    if image_array is not None:
        prediction = model.predict(image_array)
        predicted_class = np.argmax(prediction)
        return class_names[predicted_class]
    return "Error in image processing"

# Upload image
def upload_and_predict():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if file_path:
        show_image_and_predict(file_path)

# Pick random image
def predict_random_image():
    try:
        # Pick random class folder
        class_folder = random.choice(os.listdir(DATASET_PATH))
        class_path = os.path.join(DATASET_PATH, class_folder)
        # Pick random image from class
        img_file = random.choice(os.listdir(class_path))
        file_path = os.path.join(class_path, img_file)
        show_image_and_predict(file_path)
    except Exception as e:
        result_label.config(text=f"Error: {e}", fg="red")

# Show image and prediction
def show_image_and_predict(file_path):
    img = Image.open(file_path).resize((250, 250))
    img_tk = ImageTk.PhotoImage(img)
    panel.configure(image=img_tk)
    panel.image = img_tk
    result = predict_disease(file_path)
    result_label.config(text=f"Prediction: {result}", font=("Arial", 14), fg="black")

# GUI
window = tk.Tk()
window.title("Crop Disease Classifier")

btn_upload = tk.Button(window, text="Upload Image", command=upload_and_predict)
btn_upload.pack()

btn_random = tk.Button(window, text="Predict Random Image", command=predict_random_image)
btn_random.pack()

panel = tk.Label(window)
panel.pack()

result_label = tk.Label(window, text="", font=("Arial", 14))
result_label.pack()

window.mainloop()