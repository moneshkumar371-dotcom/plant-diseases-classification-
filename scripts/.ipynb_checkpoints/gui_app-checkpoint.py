import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load the trained model
model = load_model('../model/crop_disease_model.h5')

# Define class names (update based on your training)
class_names = ['Pepper_Bacterial_spot', 'Pepperhealthy', 'Potato_Early_blight',
               'Potato_Late_blight', 'Potatohealthy', 'Tomato_Bacterial_spot',
               'Tomato_Late_blight', 'Tomato_healthy']

# Predict function
def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    return predicted_class

# GUI
def upload_and_predict():
    file_path = filedialog.askopenfilename()
    if file_path:
        # Show image
        img = Image.open(file_path)
        img = img.resize((250, 250))
        img_tk = ImageTk.PhotoImage(img)
        panel.configure(image=img_tk)
        panel.image = img_tk

        # Prediction
        result = predict_disease(file_path)
        result_label.config(text=f"Prediction: {result}", font=("Arial", 14))

# Tkinter window
window = tk.Tk()
window.title("Crop Disease Classifier")

btn = tk.Button(window, text="Upload Image", command=upload_and_predict)
btn.pack()

panel = tk.Label(window)
panel.pack()

result_label = tk.Label(window, text="")
result_label.pack()

window.mainloop()