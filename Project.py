import cv2 as cv
import numpy as np
import os

# Load Haar cascade
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")

# Dataset path
dataset_path = r"D:\Evolve IT\vvs\tranning_images"

# Create recognizer
recognizer = cv.face.LBPHFaceRecognizer_create()

faces = []
labels = []
labels_to_name = {}
current_label = 0

# --- TRAINING PHASE ---
for person_name in os.listdir(dataset_path):
    person_folder_path = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder_path):
        continue  # skip files

    labels_to_name[current_label] = person_name
    
    for image_name in os.listdir(person_folder_path):
        image_path = os.path.join(person_folder_path, image_name)
        image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

        if image is None:
            print("Warning: unable to read", image_path)
            continue

        face_rects = face_cascade.detectMultiScale(image, 1.1, 5)
        for (x, y, w, h) in face_rects:
            face_roi = image[y:y+h, x:x+w]
            face_resized = cv.resize(face_roi, (200, 200))
            faces.append(face_resized)
            labels.append(current_label)
    
    current_label += 1

if len(faces) == 0:
    raise ValueError("No faces found in training data!")

faces = np.array(faces)
labels = np.array(labels)

recognizer.train(faces, labels)
print("✅ Training complete.")

# --- TEST PHASE ---
test_image = cv.imread(r"D:\Evolve IT\vvs\test-images\kohli.png")
if test_image is None:
    raise FileNotFoundError("❌ Test image not found. Check path.")

test_gray = cv.cvtColor(test_image, cv.COLOR_BGR2GRAY)
face_rects = face_cascade.detectMultiScale(test_gray, scaleFactor=1.1, minNeighbors=5)

for (x, y, w, h) in face_rects:
    face_roi = test_gray[y:y+h, x:x+w]
    face_resized = cv.resize(face_roi, (200, 200))
    
    label, confidence = recognizer.predict(face_resized)
    person_name = labels_to_name[label]

    text = f"{person_name} ({round(confidence, 2)})"
    cv.rectangle(test_image, (x, y), (x+w, y+h), (0, 0, 255), 2)
    cv.putText(test_image, text, (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

cv.imshow("Result", test_image)
cv.waitKey(0)
cv.destroyAllWindows()

