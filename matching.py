import numpy as np
import joblib

# finding who a face is, used by app.py and webcam.py

def distances_to_people(e, db_emb, db_names):
    # closest distance to every person, from closest to farthest
    d = np.linalg.norm(np.array(db_emb) - e, axis=1)
    best = {}
    for name, dist in zip(db_names, d):
        best[name] = min(dist, best.get(name, 9))
    return sorted(best.items(), key=lambda x: x[1])

def who_is_it(e, db_emb, db_names, threshold):
    # the closest person, or Unknown if nobody is close enough
    name, dist = distances_to_people(e, db_emb, db_names)[0]
    if dist < threshold:
        return name, dist
    return "Unknown", dist

# the database file also remembers which face detector made the embeddings,
# because the photos must be cropped the same way when a new face is compared
def load_db(path="face_db.joblib"):
    data = joblib.load(path)
    detector = data[3] if len(data) > 3 else "haar"   # old databases have no detector saved, they used haar
    return list(data[0]), list(data[1]), data[2], detector

def save_db(db_emb, db_names, threshold, detector, path="face_db.joblib"):
    joblib.dump((np.array(db_emb), db_names, threshold, detector), path)
