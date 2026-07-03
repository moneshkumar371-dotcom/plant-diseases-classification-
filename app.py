
import os
import random
import numpy as np
from shutil import copyfile
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# Load trained model
model = load_model("crop_disease_model.h5")

# Dataset path
DATASET_PATH = r"C:\Users\manes\Downloads\Plant_Disease_Classifier\dataset\train"

# Class names
class_names = [
    'Pepper_Bacterial_spot',
    'Pepperhealthy',
    'Potato_Early_blight',
    'Potato_Late_blight',
    'Potatohealthy',
    'Tomato_Bacterial_spot',
    'Tomato_Late_blight',
    'Tomato_healthy'
]

# Disease information
disease_info = {

    "Pepper Bacterial spot": {
        "cause": "Bacterial infection affecting pepper leaves.",
        "treatment": "Use copper sprays and remove infected leaves."
    },

    "Pepperhealthy": {
        "cause": "Plant is healthy.",
        "treatment": "No treatment required."
    },

    "Potato Early blight": {
        "cause": "Fungal disease caused by Alternaria.",
        "treatment": "Apply fungicide and avoid excess moisture."
    },

    "Potato Late blight": {
        "cause": "Serious disease caused by Phytophthora.",
        "treatment": "Remove infected plants and spray fungicide."
    },

    "Potatohealthy": {
        "cause": "Plant is healthy.",
        "treatment": "No treatment required."
    },

    "Tomato Bacterial spot": {
        "cause": "Bacterial disease affecting tomato plants.",
        "treatment": "Use disease-free seeds and copper sprays."
    },

    "Tomato Late blight": {
        "cause": "Water mold disease in tomatoes.",
        "treatment": "Apply fungicides and improve air circulation."
    },

    "Tomato healthy": {
        "cause": "Plant is healthy.",
        "treatment": "No treatment required."
    }
}

# Upload folder
UPLOAD_FOLDER = "static/uploads"

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create folder automatically
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Preprocess image
def preprocess_image(file_path):

    img = image.load_img(file_path, target_size=(128, 128))

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = img_array / 255.0

    return img_array


# Predict disease
def predict_disease(file_path):

    img_array = preprocess_image(file_path)

    prediction = model.predict(img_array)

    predicted_class = np.argmax(prediction)

    confidence = float(np.max(prediction)) * 100

    disease = class_names[predicted_class]

    disease = disease.replace("_", " ")

    return disease, round(confidence, 2)


# Main route
@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    confidence = None
    filename = None
    info = None

    # Upload image
    if request.method == "POST" and "file" in request.files:

        file = request.files["file"]

        if file and file.filename != "":

            filename = file.filename

            path = os.path.join(
                app.config['UPLOAD_FOLDER'],
                filename
            )

            file.save(path)

            prediction, confidence = predict_disease(path)

            info = disease_info.get(prediction)

    # Random image
    elif request.method == "POST" and request.form.get("random"):

        class_folder = random.choice(os.listdir(DATASET_PATH))

        class_path = os.path.join(DATASET_PATH, class_folder)

        img_file = random.choice(os.listdir(class_path))

        file_path = os.path.join(class_path, img_file)

        prediction, confidence = predict_disease(file_path)

        info = disease_info.get(prediction)

        filename = "random.jpg"

        save_path = os.path.join(
            app.config['UPLOAD_FOLDER'],
            filename
        )

        copyfile(file_path, save_path)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        filename=filename,
        info=info
    )


if __name__ == "__main__":
    app.run(debug=True)

