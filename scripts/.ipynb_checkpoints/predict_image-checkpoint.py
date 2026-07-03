import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import os

# Load the model
model = load_model('../model/crop_disease_model.h5')  # Adjust the path if needed

# Define class names (same order as used during training)
class_names = ['Pepper_Bacterial_spot', 'Pepper_healthy',
               'Potato_Early_blight', 'PotatoLate_blight', 'Potato_healthy',
               'Tomato_Bacterial_spot', 'TomatoEarly_blight', 'Tomato_healthy']

# Function to make a prediction
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))  # Resize as per your model
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    # Display image with predicted label
    plt.imshow(img)
    plt.title(f"Predicted: {predicted_class}")
    plt.axis('off')
    plt.show()

# Example usage
predict_image('../test_images/sample.jpg')  # Replace with your image path