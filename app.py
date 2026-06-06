from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

app = Flask(__name__)

vgg_model=load_model("animal_disease_vgg16.h5")
vgg_labels=np.load("diseases.npy")


UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_disease(image_path, age, breed, symptoms):
    img=cv2.imread(image_path)
    img=cv2.resize(img, (224,224))
    img=np.expand_dims(img,axis=0)
    img=preprocess_input(img)
    vgg_pred=vgg_model.predict(img)
    vgg_label=vgg_labels[np.argmax(vgg_pred)]
    vgg_conf=np.max(vgg_pred)
    
    return {
        "label": vgg_label,
        "confidence": float(vgg_conf)
    }

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": True, "message": "No image uploaded"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": True, "message": "Empty filename"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        age = request.form.get('age')
        breed = request.form.get('breed')
        symptoms = request.form.get('symptoms')
        
        result = predict_disease(filepath, age, breed, symptoms)
        return jsonify(result)
    else:
        return jsonify({"error": True, "message": "Invalid file type"}), 400

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
