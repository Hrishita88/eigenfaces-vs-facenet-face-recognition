import os, cv2, torch
import numpy as np
from facenet_pytorch import InceptionResnetV1
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# same dataset as face_recognition.py, but the features come from a pretrained FaceNet
# instead of PCA

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def crop_face(gray, img):
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0:
        return img
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return img[fy:fy+fh, fx:fx+fw]

dir_name = "dataset/faces"
model = InceptionResnetV1(pretrained="vggface2").eval()

x = []; y = []; class_names = []
person_id = 0
for person_name in os.listdir(dir_name):
    dir_path = os.path.join(dir_name, person_name)
    class_names.append(person_name)
    for image_name in os.listdir(dir_path):
        img = cv2.imread(os.path.join(dir_path, image_name))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face = crop_face(gray, img)
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (160, 160))
        # facenet wants values between -1 and 1
        face = (face.astype(np.float32) - 127.5) / 128.0
        face = torch.tensor(face).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            embedding = model(face)[0].numpy()
        x.append(embedding)
        y.append(person_id)
    person_id += 1
    print("done", person_name)

x = np.array(x)
y = np.array(y)
print(x.shape, y.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, random_state = 42, stratify = y)

clf = SVC(kernel="linear", probability=True).fit(x_train, y_train)
y_pred = clf.predict(x_test)
print("Accuracy:", np.mean(y_pred == y_test)*100)
print(classification_report(y_test, y_pred, target_names=class_names))

# cross validation
scores = cross_val_score(SVC(kernel="linear"), x, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
print("Cross validation accuracy: %.1f%% (+/- %.1f)" % (scores.mean()*100, scores.std()*100))
