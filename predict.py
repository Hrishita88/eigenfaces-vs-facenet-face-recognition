import sys
import cv2, joblib
import numpy as np

# python predict.py photo.jpg
# needs model.joblib from face_recognition.py

h = w = 300
pca, lda, clf, class_names = joblib.load("model.joblib")

img = cv2.imread(sys.argv[1])
if img is None:
    sys.exit("could not read the image")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# crop face
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = face_cascade.detectMultiScale(gray, 1.1, 5)
if len(faces) > 0:
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    gray = gray[fy:fy+fh, fx:fx+fw]
else:
    print("no face found, using the whole image")

v = cv2.resize(gray, (h, w)).flatten()
prob = clf.predict_proba(lda.transform(pca.transform([v])))[0]

# top 3
for i in np.argsort(prob)[::-1][:3]:
    print("%s: %.0f%%" % (class_names[i], prob[i]*100))
