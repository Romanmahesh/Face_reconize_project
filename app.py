from flask import Flask, render_template, request, redirect, url_for
import cv2 as cv
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
DATASET_PATH = "tranning_images"
HAAR_PATH = "haarcascade_frontalface_default.xml"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load face recognizer and cascade
face_cascade = cv.CascadeClassifier(HAAR_PATH)
recognizer = cv.face.LBPHFaceRecognizer_create()

# Train once when app starts
def train_model():
    print("Training model...")
    faces, labels, labels_to_name = [], [], {}
    current_label = 0

    for person_name in os.listdir(DATASET_PATH):
        person_folder_path = os.path.join(DATASET_PATH, person_name)
        if not os.path.isdir(person_folder_path):
            continue

        labels_to_name[current_label] = person_name

        for image_name in os.listdir(person_folder_path):
            image_path = os.path.join(person_folder_path, image_name)
            image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
            if image is None:
                continue

            face_rects = face_cascade.detectMultiScale(image, 1.1, 5)
            for (x, y, w, h) in face_rects:
                face_roi = image[y:y+h, x:x+w]
                face_resized = cv.resize(face_roi, (200, 200))
                faces.append(face_resized)
                labels.append(current_label)

        current_label += 1

    if not faces:
        raise ValueError("No faces found in training images!")

    recognizer.train(faces, np.array(labels))
    print("✅ Model trained successfully.")
    return labels_to_name

labels_to_name = train_model()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        return redirect(url_for("index"))

    filename = datetime.now().strftime("%Y%m%d%H%M%S") + ".jpg"
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    image = cv.imread(file_path)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    face_rects = face_cascade.detectMultiScale(gray, 1.1, 5)

    if len(face_rects) == 0:
        message = "❌ No face detected!"
    else:
        for (x, y, w, h) in face_rects:
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv.resize(face_roi, (200, 200))

            label, confidence = recognizer.predict(face_resized)
            person_name = labels_to_name[label]
            text = f"{person_name} ({round(confidence, 2)})"

            cv.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv.putText(image, text, (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        
        message = f" Detected: {person_name} (Confidence: {round(confidence, 2)})"

    result_path = os.path.join(RESULT_FOLDER, filename)
    cv.imwrite(result_path, image)

    # 👇 Add these lines
    credit = "Made by Mahesh Lamsal | Using Haar Cascade & LBPH Algorithm"
    return render_template(
        "result.html",
        image_path=result_path.replace("\\", "/"),
        message=message,
        credit=credit
    )


    return render_template("result.html", image_path=result_path.replace("\\", "/"), message=message)


if __name__ == "__main__":
    app.run(debug=True)

