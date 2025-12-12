import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math
import os

# Video capture
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

# Get the current directory
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, "Model", "keras_model.h5")
labels_path = os.path.join(current_dir, "Model", "labels.txt")

# Load classifier
classifier = Classifier(model_path, labels_path)

# Full sentence labels
labels = [
    "Hello, how are you?",
    "I love you very much",
    "No, I don't agree",
    "Okay, I understand",
    "Please help me",
    "Thank you for your help",
    "Yes, that's correct"
]

# Parameters
offset = 20
imgSize = 300

while True:
    success, img = cap.read()
    if not success:
        continue
    imgOutput = img.copy()
    hands, img = detector.findHands(img)
    
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # Safe cropping: prevent going outside the image boundaries
        x1, y1 = max(0, x-offset), max(0, y-offset)
        x2, y2 = min(img.shape[1], x+w+offset), min(img.shape[0], y+h+offset)
        imgCrop = img[y1:y2, x1:x2]

        # Resize with white background
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        aspectRatio = (y2-y1) / (x2-x1)

        if aspectRatio > 1:
            k = imgSize / (y2-y1)
            wCal = math.ceil(k * (x2-x1))
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = math.ceil((imgSize - wCal) / 2)
            imgWhite[:, wGap:wCal+wGap] = imgResize
        else:
            k = imgSize / (x2-x1)
            hCal = math.ceil(k * (y2-y1))
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = math.ceil((imgSize - hCal) / 2)
            imgWhite[hGap:hCal+hGap, :] = imgResize

        # Prediction
        prediction, index = classifier.getPrediction(imgWhite, draw=False)

        # Draw results
        cv2.rectangle(imgOutput, (x1, y1-70), (x1+600, y1-10), (0,255,0), cv2.FILLED)
        cv2.putText(imgOutput, labels[index], (x1, y1-30), cv2.FONT_HERSHEY_COMPLEX, 1.5, (0,0,0), 2)
        cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0,255,0), 4)

        cv2.imshow('ImageCrop', imgCrop)
        cv2.imshow('ImageWhite', imgWhite)

    cv2.imshow('Image', imgOutput)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()