import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

vgg_model=load_model("animal_disease_vgg16.h5")
vgg_labels=np.load("diseases.npy")

def predict_dis(image_path):
    img=cv2.imread(image_path)
    img=cv2.resize(img, (224,224))
    img=np.expand_dims(img,axis=0)
    img=preprocess_input(img)
    vgg_pred=vgg_model.predict(img)
    vgg_label=vgg_labels[np.argmax(vgg_pred)]
    vgg_conf=np.max(vgg_pred)*100

    #Printing the accuracy and pridiction
    print("Prediction Accuracy: ",vgg_conf)
    if vgg_label=="Healthy":
        print("Your Dog is Healthy!!!")
    else: 
        print(f"Your dog has been affected with {vgg_label} disease.\nConsult Doctor as soon as possible!!!")
    
def main():
    image=input("Enter the image path: ")
    predict_dis(image)  
    

while True:
    choose=input("Do you want to predict(y,n): ").lower()
    if choose=="y":
        main()
    else:
        print("Thank You!!!\nExiting the Program.....")  
        break   
