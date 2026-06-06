import os 
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report

image_size=224
batch_size=32

train_dir="C:/Users/joshi/Downloads/Animal Diseases Prediction/dataset/train"
val_dir="C:/Users/joshi/Downloads/Animal Diseases Prediction/dataset/valid"
test_dir="C:/Users/joshi/Downloads/Animal Diseases Prediction/dataset/test"

train_datagen=ImageDataGenerator(rescale=1./255, horizontal_flip=True, zoom_range=0.2, rotation_range=20)
val_datagen=ImageDataGenerator(rescale=1./255)
test_datagen=ImageDataGenerator(rescale=1./255)

train_generator=train_datagen.flow_from_directory(
    train_dir,
    target_size=(image_size,image_size),
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator=val_datagen.flow_from_directory(
    val_dir,
    target_size=(image_size,image_size),
    batch_size=batch_size,
    class_mode='categorical'
)

test_generator=test_datagen.flow_from_directory(
    test_dir, 
    target_size=(image_size,image_size),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

base_model=VGG16(weights='imagenet', include_top=False, input_shape=(image_size,image_size,3))

for layers in base_model.layers:
    layers.trainable=False
    
x = base_model.output
x = Flatten()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(.5)(x)   
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer=Adam(learning_rate=0.0001),
loss='categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-6)

history = model.fit(
    train_generator,
    epochs=45,
    validation_data=val_generator,
    callbacks=[early_stop, reduce_lr]
)

for layer in base_model.layers[-8:]:
    layer.trainable = True

model.compile(optimizer=Adam(learning_rate=1e-5),
              loss='categorical_crossentropy', metrics=['accuracy'])

history_finetune = model.fit(
    train_generator,
    epochs=20,   
    validation_data=val_generator,
    callbacks=[early_stop, reduce_lr]
)

y_true = test_generator.classes
y_pred = np.argmax(model.predict(test_generator), axis=1)

print(classification_report(y_true, y_pred, target_names=list(test_generator.class_indices.keys())))

train_acc = history_finetune.history['accuracy'][-1]
val_acc = history_finetune.history['val_accuracy'][-1]
test_loss, test_acc = model.evaluate(test_generator)

print(f"Training Accuracy: {train_acc*100:.2f}%")
print(f"Validation Accuracy: {val_acc*100:.2f}%")
print(f"Final Test Accuracy: {test_acc*100:.2f}%")


model.save("animal_disease_vgg16.pkl") 