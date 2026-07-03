import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# Load the model
model = load_model('../model/crop_disease_model.h5')

# Define class names
class_names = ['Pepper_Bacterial_spot', 'Pepper_healthy',
               'Potato_Early_blight', 'PotatoLate_blight', 'Potato_healthy',
               'Tomato_Bacterial_spot', 'TomatoEarly_blight', 'Tomato_healthy']

# Function to make a prediction
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(128, 128))  # Match training size
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize and add batch dim

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    # Display image with predicted label
    plt.imshow(img)
    plt.title(f"Predicted: {predicted_class}")
    plt.axis('off')
    plt.show()

# Example usage
predict_image('../test_images/sample.jpg')
