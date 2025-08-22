from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# Path to your specific image
image_path = r'C:\Users\User\Desktop\sumit.jpeg'  # <-- Change this to your image

# Constants
IMG_HEIGHT = 128
IMG_WIDTH = 128
CLASS_NAMES = ['Fresh', 'Slightly_Aged', 'Stale', 'Spoiled', 'Rotten']

# Model directory
model_base_path = r'C:\Users\User\AIFOOD\kmeans_saved_models'
required_models = ["AlexNet", "DenseNet121", "MobileNetV2", "Xception"]
model_files = [f for f in os.listdir(model_base_path) if f.endswith('.keras') and any(m in f for m in required_models)]

for model_file in model_files:
    model_path = os.path.join(model_base_path, model_file)
    model_name = os.path.splitext(model_file)[0]
    print(f"\n🔄 Testing with model: {model_name}")
    try:
        model = load_model(model_path)
        img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        prediction = model.predict(img_array)
        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        print(f"📸 {os.path.basename(image_path)} | Predicted: {predicted_class} | Probabilities: {prediction[0]}")
    except Exception as e:
        print(f"❌ Error processing {image_path} with {model_name}: {e}")
