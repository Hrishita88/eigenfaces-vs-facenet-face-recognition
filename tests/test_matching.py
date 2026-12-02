import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import joblib
from matching import distances_to_people, who_is_it, load_db, save_db

# small fake database: 3 people, 2 embeddings each (random numbers with length 1)
rng = np.random.RandomState(0)

def unit(v):
    return v / np.linalg.norm(v)

base = {name: unit(rng.randn(512)) for name in ["Ann", "Bob", "Cara"]}
db_emb = []; db_names = []
for name, v in base.items():
    for _ in range(2):
        db_emb.append(unit(v + 0.005 * rng.randn(512)))
        db_names.append(name)

def test_finds_the_right_person():
    for name, v in base.items():
        found, dist = who_is_it(unit(v + 0.005 * rng.randn(512)), db_emb, db_names, 0.8)
        assert found == name
        assert dist < 0.3

def test_stranger_is_unknown():
    stranger = unit(np.random.RandomState(99).randn(512))
    found, dist = who_is_it(stranger, db_emb, db_names, 0.8)
    assert found == "Unknown"
    assert dist > 0.8   # the closest person is still reported, it is just too far

def test_threshold_decides():
    # a face at distance about 0.5 from Ann is accepted with 0.8 but not with 0.3
    q = unit(base["Ann"] + 0.5 * unit(rng.randn(512)))
    assert who_is_it(q, db_emb, db_names, 0.8)[0] == "Ann"
    assert who_is_it(q, db_emb, db_names, 0.3)[0] == "Unknown"

def test_every_person_once_and_sorted():
    result = distances_to_people(base["Bob"], db_emb, db_names)
    names = [n for n, d in result]
    dists = [d for n, d in result]
    assert sorted(names) == ["Ann", "Bob", "Cara"]
    assert dists == sorted(dists)
    assert names[0] == "Bob"

def test_new_person_is_recognised_after_adding():
    new = unit(np.random.RandomState(5).randn(512))
    assert who_is_it(new, db_emb, db_names, 0.8)[0] == "Unknown"
    db_emb.append(new); db_names.append("Dan")      # the same as add person does
    assert who_is_it(unit(new + 0.005 * rng.randn(512)), db_emb, db_names, 0.8)[0] == "Dan"
    db_emb.pop(); db_names.pop()

def test_database_remembers_the_detector(tmp_path):
    f = str(tmp_path / "db.joblib")
    save_db(db_emb, db_names, 0.8, "mtcnn", f)
    emb, names, thr, det = load_db(f)
    assert det == "mtcnn" and thr == 0.8
    assert names == db_names and len(emb) == len(db_emb)

def test_old_database_without_a_detector_uses_haar(tmp_path):
    f = str(tmp_path / "old.joblib")
    joblib.dump((np.array(db_emb), db_names, 0.8), f)   # the old format, 3 parts
    emb, names, thr, det = load_db(f)
    assert det == "haar" and len(names) == len(db_names)
