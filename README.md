# 🐶 Dog Skin Disease Prediction System

A Deep Learning-based web application that predicts skin diseases in dogs from uploaded images using a fine-tuned VGG16 Convolutional Neural Network (CNN). The system provides fast and accurate disease classification through an intuitive Flask-powered web interface.

---

## 📌 Project Overview

Skin diseases are among the most common health problems in dogs. Early identification of skin conditions can significantly improve treatment outcomes and reduce discomfort for pets.

This project leverages Transfer Learning with the VGG16 architecture to automatically classify dog skin diseases from images. Users can upload an image through a web interface, and the model predicts the most probable disease along with a confidence score.

---

## 🎯 Objectives

* Detect and classify dog skin diseases from images.
* Utilize Transfer Learning for improved performance on limited datasets.
* Provide a user-friendly web interface for image uploads and predictions.
* Assist pet owners and veterinary professionals in preliminary disease identification.

---

## 🛠️ Technologies Used

### Programming Language

* Python 3.11

### Deep Learning & Machine Learning

* TensorFlow
* Keras
* VGG16 (Transfer Learning)

### Computer Vision

* OpenCV
* NumPy

### Web Development

* Flask
* HTML5
* CSS3
* JavaScript

### Data Processing

* ImageDataGenerator
* Scikit-learn

---

## 🏗️ System Architecture

```text
User Uploads Image
         │
         ▼
Flask Web Application
         │
         ▼
Image Preprocessing
(Resize, Normalize)
         │
         ▼
Fine-Tuned VGG16 Model
         │
         ▼
Disease Prediction
         │
         ▼
Confidence Score
         │
         ▼
Result Display on Website
```

---

## 📂 Project Structure

```text
Dog-Skin-Disease-Prediction/
│
├── dataset/
│   ├── train/
│   ├── valid/
│   └── test/
│
├── uploads/
│
├── templates/
│   └── index.html
│
├── static/
│   └── styles.css
│
├── animal_disease_vgg16.h5
├── diseases.npy
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Information

The dataset consists of images of various dog skin diseases organized into:

* Training Set
* Validation Set
* Testing Set

Each disease category is stored in a separate folder following TensorFlow's directory structure.

Example:

```text
train/
│
├── Ringworm/
├── Mange/
├── Hotspot/
├── Flea_Allergy/
└── Healthy/
```

---

## 🧠 Model Architecture

### Base Model

VGG16 pre-trained on ImageNet

```python
VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)
```

### Custom Layers Added

```python
Flatten()
Dense(256, activation='relu')
Dropout(0.5)
Dense(num_classes, activation='softmax')
```

### Why VGG16?

* Excellent feature extraction capability
* Pre-trained on over 1.2 million images
* Strong performance on image classification tasks
* Suitable for transfer learning

---

## 🔄 Training Strategy

### Phase 1: Feature Extraction

* Freeze all VGG16 layers
* Train only custom classification layers

```python
for layer in base_model.layers:
    layer.trainable = False
```

### Phase 2: Fine-Tuning

* Unfreeze the last 8 layers
* Train with a smaller learning rate

```python
for layer in base_model.layers[-8:]:
    layer.trainable = True
```

### Optimizer

```python
Adam(learning_rate=0.0001)
```

### Loss Function

```python
Categorical Crossentropy
```

### Evaluation Metric

```python
Accuracy
```

---

## 📈 Data Augmentation

To improve model generalization:

```python
ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    zoom_range=0.2,
    rotation_range=20
)
```

Augmentation techniques include:

* Rescaling
* Horizontal Flipping
* Zooming
* Rotation

---

## 🖼️ Prediction Workflow

1. Open the web application.
2. Upload a dog skin image.
3. Click Predict.
4. Image is preprocessed.
5. VGG16 model performs classification.
6. Predicted disease and confidence score are displayed.

---

## 📊 Model Evaluation

The model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score

Example:

```python
classification_report(
    y_true,
    y_pred,
    target_names=class_names
)
```

---

## 📉 Accuracy Visualization

Training, validation, and testing accuracies are plotted using Matplotlib to monitor learning performance and detect overfitting.

Metrics Visualized:

* Training Accuracy
* Validation Accuracy
* Test Accuracy

---

## 🔒 Features

✅ Deep Learning-based Disease Detection

✅ Transfer Learning using VGG16

✅ Fine-Tuning for Improved Accuracy

✅ Web-Based User Interface

✅ Confidence Score Display

✅ Fast Predictions

✅ Easy Deployment

---

## ⚠️ Limitations

* Predictions depend on image quality.
* Limited to diseases included in the training dataset.
* Not a substitute for professional veterinary diagnosis.
* Performance may vary on unseen disease categories.

---

## 🔮 Future Enhancements

* Deploy on Cloud Platforms (AWS/Azure/GCP)
* Mobile Application Integration
* Multi-Model Ensemble Learning
* Veterinary Recommendation System
* Disease Severity Estimation
* Real-Time Camera-Based Prediction
* Explainable AI (Grad-CAM Visualization)

---

## 👨‍💻 Author

**Shripad Joshi**

Computer Engineering Student
Government Polytechnic Nagpur

### Skills

* Machine Learning
* Deep Learning
* Computer Vision
* Python Development
* Full Stack Development

---

## 📜 License

This project is licensed under the MIT License.

Feel free to use, modify, and distribute this project for educational and research purposes.

---

## ⭐ Support

If you found this project useful:

⭐ Star the repository

🍴 Fork the repository

📝 Share feedback and suggestions

---

**"Empowering Pet Healthcare Through Artificial Intelligence."**
