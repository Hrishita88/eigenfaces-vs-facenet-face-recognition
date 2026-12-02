import os, cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from embed import get_embedding
from matching import save_db

# Recognising people the model was never trained on.
# No training: every person is just a few saved embeddings, and a new face
# is matched to the closest one. If nothing is close enough it says unknown.

detector = "mtcnn"   # how the face is found in the photos, "haar" is faster but misses turned faces

rng = np.random.RandomState(42)

def identify(e, db_emb, db_names):
    d = np.linalg.norm(db_emb - e, axis=1)
    i = np.argmin(d)
    return db_names[i], d[i]

# ---------- the 9 people from dataset/faces ----------
dir_name = "dataset/faces"
emb9 = {}
for person in sorted(os.listdir(dir_name)):
    emb9[person] = [get_embedding(cv2.imread(os.path.join(dir_name, person, f)), detector=detector) for f in sorted(os.listdir(os.path.join(dir_name, person)))]
    print("done", person)

# ---------- LFW: lots of other people ----------
print("loading LFW (first time it downloads about 200 MB)")
lfw = fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.0)
imgs = (lfw.images * 255).astype(np.uint8) if lfw.images.max() <= 1.0 else lfw.images.astype(np.uint8)
lfw_emb = [get_embedding(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), crop=False) for im in imgs]
lfw_y = lfw.target
print("LFW:", len(lfw_emb), "images,", len(lfw.target_names), "people")

# ---------- 1. new people: enroll 5 photos each, test on the rest ----------
db_emb = []; db_names = []; probes = []; probe_names = []
for p in range(len(lfw.target_names)):
    idx = np.where(lfw_y == p)[0]
    rng.shuffle(idx)
    for i in idx[:5]:
        db_emb.append(lfw_emb[i]); db_names.append(p)
    for i in idx[5:]:
        probes.append(lfw_emb[i]); probe_names.append(p)
db_emb = np.array(db_emb)
correct = sum(identify(e, db_emb, db_names)[0] == n for e, n in zip(probes, probe_names))
print("\n1) NEW people (never trained, 5 photos each):")
print("   %d people, %d test photos, accuracy %.1f%%" % (len(lfw.target_names), len(probes), correct*100/len(probes)))

# ---------- 2. open set: the 9 people are known, LFW people are strangers ----------
db_emb = []; db_names = []; known = []; known_names = []
for person, es in emb9.items():
    es = list(es); rng.shuffle(es)
    n_ref = int(len(es) * 0.6)
    for e in es[:n_ref]:
        db_emb.append(e); db_names.append(person)
    for e in es[n_ref:]:
        known.append(e); known_names.append(person)
db_emb = np.array(db_emb)

known_res = [identify(e, db_emb, db_names) for e in known]
stranger_d = np.array([identify(e, db_emb, db_names)[1] for e in lfw_emb])
known_d = np.array([r[1] for r in known_res])
known_ok = np.array([r[0] == n for r, n in zip(known_res, known_names)])

# harder strangers: one of the 9 is left out of the database, so that person is
# unknown but looks like the others (same kind of photos)
hard_d = []
for left_out in emb9:
    keep = [i for i, n in enumerate(db_names) if n != left_out]
    ref_emb = db_emb[keep]; ref_names = [db_names[i] for i in keep]
    for e in emb9[left_out]:
        hard_d.append(identify(e, ref_emb, ref_names)[1])
hard_d = np.array(hard_d)

print("\n2) 9 known people vs strangers, for different thresholds (distance):")
print("   thr    known right   LFW strangers accepted   look-alike strangers accepted")
best = None
for thr in [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]:
    tp = np.mean((known_d < thr) & known_ok)
    fp = np.mean(stranger_d < thr)
    fph = np.mean(hard_d < thr)
    print("   %.2f   %5.1f%%        %5.1f%%                   %5.1f%%" % (thr, tp*100, fp*100, fph*100))
    if best is None or (tp - max(fp, fph)) > best[0]:
        best = (tp - max(fp, fph), thr)
threshold = best[1]
print("   using threshold", threshold)

# how far away are the three groups from the database?
print("\n   distance to the closest person in the database (median, 5th and 95th percentile):")
print("   known people (right name):  %.2f  %.2f  %.2f" % tuple(np.percentile(known_d[known_ok], [50, 5, 95])))
print("   LFW strangers:              %.2f  %.2f  %.2f" % tuple(np.percentile(stranger_d, [50, 5, 95])))
print("   look-alike strangers:       %.2f  %.2f  %.2f" % tuple(np.percentile(hard_d, [50, 5, 95])))

os.makedirs("images", exist_ok=True)
bins = np.linspace(0, 1.5, 46)
plt.figure(figsize=(8, 4))
plt.hist(known_d[known_ok], bins=bins, alpha=0.7, label="known people (right name)")
plt.hist(hard_d, bins=bins, alpha=0.7, label="look-alike strangers")
plt.hist(stranger_d, bins=bins, alpha=0.7, label="LFW strangers")
plt.axvline(threshold, color="black", linestyle="--")
plt.text(threshold + 0.01, plt.ylim()[1] * 0.9, "threshold %.1f" % threshold)
plt.xlabel("distance to the closest person in the database")
plt.ylabel("number of photos")
plt.legend()
plt.tight_layout()
plt.savefig("images/distances.png")

# ---------- final database: all photos of the 9 people ----------
db_emb = []; db_names = []
for person, es in emb9.items():
    for e in es:
        db_emb.append(e); db_names.append(person)
save_db(db_emb, db_names, threshold, detector)
print("saved face_db.joblib")
