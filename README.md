# Face Detection & Recognition Project

This is **Project 1** for the Syntecxhub Week 3 Internship Task.
It uses OpenCV's Haar Cascades for face detection and the LBPH (Local Binary Patterns Histograms) algorithm from `opencv-contrib-python` for face recognition. 

This approach was chosen as a reliable and lightweight alternative to the `face_recognition` / `dlib` library, which often encounters build issues on Windows machines.

## Prerequisites
- Python 3.x
- A working webcam

## Installation

1. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
venv\Scripts\activate
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Register a Face (Capture)
To add a new person to the recognition database, run:
```bash
python capture_faces.py
```
- You will be prompted to enter a name.
- Look into your webcam. The script will automatically capture 30 samples of your face.
- Press `q` to stop early if needed.
- The face images are saved in the `dataset/` directory.

### 2. Train the Model
After registering one or more faces, you need to train the recognition model:
```bash
python train_model.py
```
- This script reads all the images from `dataset/`, extracts features, and creates a trained model.
- The model is saved as `trainer/trainer.yml`.

### 3. Real-Time Face Recognition
Run the main script to start recognizing faces from your webcam feed:
```bash
python recognize.py
```
- This will open your webcam and draw a bounding box around any detected faces.
- It will label the face with the registered name and display the confidence percentage.
- Press `q` or `ESC` to close the window and exit the program.
