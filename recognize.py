import cv2
import numpy as np
import os
import json

def recognize_faces():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    
    if not os.path.exists('trainer/trainer.yml'):
        print("Model file 'trainer/trainer.yml' not found. Run train_model.py first.")
        return
        
    recognizer.read('trainer/trainer.yml')
    cascadePath = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    faceCascade = cv2.CascadeClassifier(cascadePath);

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Initialize names dictionary
    names_file = "names.json"
    names = {}
    if os.path.exists(names_file):
        with open(names_file, 'r') as f:
            names = json.load(f)

    # Initialize and start realtime video capture
    cam = cv2.VideoCapture(0)
    cam.set(3, 640) # set video width
    cam.set(4, 480) # set video height

    # Define min window size to be recognized as a face
    minW = 0.1 * cam.get(3)
    minH = 0.1 * cam.get(4)

    print("[INFO] Starting face recognition. Press 'q' or 'ESC' to exit.")
    
    while True:
        ret, img = cam.read()
        if not ret:
            print("Failed to grab frame. Is your webcam connected?")
            break
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = faceCascade.detectMultiScale( 
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(int(minW), int(minH)),
        )

        for(x,y,w,h) in faces:
            cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

            id, confidence = recognizer.predict(gray[y:y+h,x:x+w])

            # Check if confidence is less them 100 ==> "0" is perfect match 
            if (confidence < 100):
                name = names.get(str(id), f"Unknown ID {id}")
                # Optional: convert confidence metric to a percentage (approx)
                confidence_text = f"  {round(100 - confidence)}%"
            else:
                name = "Unknown"
                confidence_text = f"  {round(100 - confidence)}%"
            
            cv2.putText(img, str(name), (x+5,y-5), font, 1, (255,255,255), 2)
            cv2.putText(img, str(confidence_text), (x+5,y+h-5), font, 1, (255,255,0), 1)  
        
        cv2.imshow('Face Recognition', img) 

        k = cv2.waitKey(10) & 0xff 
        if k == 27 or k == ord('q'):
            break

    print("\n[INFO] Exiting Program and cleanup stuff")
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize_faces()
