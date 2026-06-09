import cv2
import os
import json

def get_id_for_name(name, names_file="names.json"):
    if os.path.exists(names_file):
        with open(names_file, 'r') as f:
            names = json.load(f)
    else:
        names = {}

    if name in names.values():
        for k, v in names.items():
            if v == name:
                return int(k)
    
    new_id = str(len(names) + 1)
    names[new_id] = name
    with open(names_file, 'w') as f:
        json.dump(names, f)
    return int(new_id)

def capture_faces():
    name = input("Enter the name of the person: ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    face_id = get_id_for_name(name)
    
    dataset_dir = "dataset"
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    cam = cv2.VideoCapture(0)
    print(f"Look at the camera, capturing faces for {name}...")
    
    count = 0
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to grab frame. Is your webcam connected?")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            count += 1
            # Save the captured face image to dataset
            file_path = os.path.join(dataset_dir, f"User.{face_id}.{count}.jpg")
            cv2.imwrite(file_path, gray[y:y+h, x:x+w])

            cv2.imshow('Capturing Faces', frame)

        # Wait for 100 milliseconds or check if user pressed 'q'
        k = cv2.waitKey(100) & 0xFF
        if k == ord('q') or k == 27:
            break
        elif count >= 30: # Take 30 face samples and stop
            break

    print(f"Captured {count} face samples for {name}.")
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_faces()
