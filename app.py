from flask import Flask, request, render_template
import os
import numpy as np
import xgboost as xgb
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.models import load_model
import pickle

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the saved base models
MODEL_PATHS = {
    'densenet121': 'models/DenseNet121_model.h5',
    'densenet201': 'models/densenet201_model.h5',
    'xception': 'models/xception_model.h5',
    'inceptionv3': 'models/inceptionv3_model.h5',
    'alexnet': 'models/alexnet_model.h5'
}
base_models = [load_model(path) for path in MODEL_PATHS.values()]

# Load the saved XGBoost model
with open('models/xgboost_ensemble_model.pkl', 'rb') as file:
    xgb_model = pickle.load(file)

class_names = ['Actinic keratoses','Basal cell carcinoma','Benign keratosis-like lesions',
               'Dermatofibroma','Melanocytic nevi', 'Melanoma','Vascular lesions']

# Function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Function to preprocess a single image
def preprocess_image(image_path, target_size=(224, 224)):
    img = load_img(image_path, target_size=target_size)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = preprocess_input(img_array)  # Normalize as per DenseNet
    return img_array

# Function to predict class for a single image
def predict_image_class(image_path, base_models, xgb_model):
    # Pre-process the image
    processed_image = preprocess_image(image_path)
    
    # Generate predictions from base models
    preds = [model.predict(processed_image, verbose=0) for model in base_models]
    
    # Create meta-features by concatenating predictions
    meta_features = np.concatenate(preds, axis=1)
    
    # Predict using the XGBoost model
    final_prediction = xgb_model.predict(meta_features)
    final_probabilities = xgb_model.predict_proba(meta_features)
    
    # Get the predicted class name and probability
    predicted_class = class_names[final_prediction[0]]
    predicted_probability = final_probabilities[0][final_prediction[0]]
    
    return predicted_class, predicted_probability, final_probabilities[0]

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    probability = None
    all_probabilities = None
    error = None
    image_url = None

    if request.method == 'POST':
        # Check if a file was uploaded
        if 'image' not in request.files:
            error = 'No image uploaded.'
        else:
            file = request.files['image']
            if file.filename == '':
                error = 'No image selected.'
            elif file and allowed_file(file.filename):
                try:
                    # Save the uploaded file
                    filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                    file.save(filename)
                    
                    # Predict
                    predicted_class, predicted_prob, probs = predict_image_class(filename, base_models, xgb_model)
                    
                    # Format results
                    prediction = predicted_class
                    probability = round(predicted_prob * 100, 2)
                    all_probabilities = {class_names[i]: round(float(prob) * 100, 2) for i, prob in enumerate(probs)}
                    image_url = f'uploads/{file.filename}'
                except Exception as e:
                    error = f'Error processing image: {str(e)}'
            else:
                error = 'Invalid file type. Allowed: png, jpg, jpeg.'

    return render_template('index.html', prediction=prediction, probability=probability,
                           all_probabilities=all_probabilities, error=error, image_url=image_url,
                           class_names=class_names)

if __name__ == '__main__':
    app.run(debug=True)