import cv2, torch
import numpy as np
from facenet_pytorch import InceptionResnetV1, MTCNN

model = InceptionResnetV1(pretrained="vggface2").eval()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
mtcnn = MTCNN(keep_all=True, device="cpu")

def find_faces(img, detector="haar", min_size=0):
    # img is BGR, returns a list of boxes (x, y, w, h)
    # detector is "haar" (OpenCV, fast) or "mtcnn" (slower, better with turned faces)
    if detector == "mtcnn":
        boxes, probs = mtcnn.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if boxes is None:
            return []
        faces = []
        for (x1, y1, x2, y2), p in zip(boxes, probs):
            x1 = max(int(x1), 0); y1 = max(int(y1), 0)
            if p > 0.9 and x2 - x1 >= min_size:
                faces.append((x1, y1, int(x2) - x1, int(y2) - y1))
        return faces
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return [tuple(f) for f in face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(min_size, min_size))]

def crop_face(img, detector="haar"):
    # returns the biggest face or the whole image if none found
    faces = find_faces(img, detector)
    if len(faces) == 0:
        return img
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return img[fy:fy+fh, fx:fx+fw]

def get_embedding(img, crop=True, detector="haar"):
    # img is BGR (like cv2.imread gives)
    if crop:
        img = crop_face(img, detector)
    face = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (160, 160))
    face = (face.astype(np.float32) - 127.5) / 128.0
    face = torch.tensor(face).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        e = model(face)[0].numpy()
    return e / np.linalg.norm(e)
