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
MODEL_PATH = "face_model.yml"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load Haar Cascade
face_cascade = cv.CascadeClassifier(HAAR_PATH)

# Load or train model
recognizer = cv.face.LBPHFaceRecognizer_create()
labels_to_name = {}

if os.path.exists(MODEL_PATH):
    recognizer.read(MODEL_PATH)
    # NOTE: You’ll need to ensure `labels_to_name` mapping is saved/loaded as well if needed
    print("✅ Loaded existing model.")
else:
    print("⚠️ No pre-trained model found. You can train it locally and upload `face_model.yml`.")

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
            person_name = labels_to_name.get(label, "Unknown")
            text = f"{person_name} ({round(confidence, 2)})"

            cv.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv.putText(image, text, (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        
        message = f"Detected: {person_name} (Confidence: {round(confidence, 2)})"

    result_path = os.path.join(RESULT_FOLDER, filename)
    cv.imwrite(result_path, image)

    credit = "Made by Mahesh Lamsal | Using Haar Cascade & LBPH Algorithm"
    return render_template(
        "result.html",
        image_path=result_path.replace("\\", "/"),
        message=message,
        credit=credit
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
