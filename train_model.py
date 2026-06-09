import cv2
import numpy as np
from PIL import Image
import os
import json

def train_model():
    dataset_dir = 'dataset'
    if not os.path.exists(dataset_dir):
        print(f"Dataset directory '{dataset_dir}' not found. Run capture_faces.py first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml");

    def getImagesAndLabels(path):
        imagePaths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]     
        faceSamples=[]
        ids = []

        if len(imagePaths) == 0:
            return faceSamples, ids

        for imagePath in imagePaths:
            PIL_img = Image.open(imagePath).convert('L') # convert it to grayscale
            img_numpy = np.array(PIL_img,'uint8')

            # filename format: User.ID.count.jpg
            try:
                id = int(os.path.split(imagePath)[-1].split(".")[1])
            except Exception as e:
                print(f"Skipping {imagePath} due to parsing error: {e}")
                continue
                
            faces = detector.detectMultiScale(img_numpy)

            for (x,y,w,h) in faces:
                faceSamples.append(img_numpy[y:y+h,x:x+w])
                ids.append(id)
        return faceSamples, ids

    print("\n[INFO] Training faces. It will take a few seconds. Wait ...")
    faces, ids = getImagesAndLabels(dataset_dir)
    
    if len(faces) == 0:
        print("[ERROR] No face images found in the dataset directory to train.")
        return
        
    recognizer.train(faces, np.array(ids))

    # Save the model into trainer/trainer.yml
    if not os.path.exists('trainer'):
        os.makedirs('trainer')
    recognizer.write('trainer/trainer.yml')

    print(f"\n[INFO] {len(np.unique(ids))} faces trained. Model saved to trainer/trainer.yml")

if __name__ == "__main__":
    train_model()
