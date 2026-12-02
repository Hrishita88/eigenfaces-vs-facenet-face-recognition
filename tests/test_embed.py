import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# these need torch and facenet-pytorch (and the FaceNet weights, about 100 MB, downloaded
# the first time), so they are skipped if facenet-pytorch is not installed
pytest.importorskip("facenet_pytorch")
from embed import get_embedding, crop_face

def photo(seed):
    # a fake picture, there are no real photos in the repo
    return np.random.RandomState(seed).randint(0, 255, (200, 200, 3)).astype(np.uint8)

def test_embedding_has_512_numbers_of_length_1():
    e = get_embedding(photo(1))
    assert e.shape == (512,)
    assert abs(np.linalg.norm(e) - 1) < 1e-4

def test_same_picture_gives_same_embedding():
    d = np.linalg.norm(get_embedding(photo(2)) - get_embedding(photo(2)))
    assert d < 1e-4

def test_different_pictures_give_different_embeddings():
    d = np.linalg.norm(get_embedding(photo(3)) - get_embedding(photo(4)))
    assert d > 0.1

def test_no_face_keeps_the_whole_picture():
    blank = np.full((150, 120, 3), 128, np.uint8)
    assert crop_face(blank).shape == blank.shape

def test_both_detectors_find_nothing_in_a_blank_picture():
    from embed import find_faces
    blank = np.full((200, 200, 3), 128, np.uint8)
    assert find_faces(blank, "haar") == []
    assert find_faces(blank, "mtcnn") == []

def test_mtcnn_crop_keeps_the_whole_picture_when_no_face():
    blank = np.full((150, 120, 3), 128, np.uint8)
    assert crop_face(blank, "mtcnn").shape == blank.shape

def test_embedding_works_with_mtcnn_too():
    e = get_embedding(photo(7), detector="mtcnn")
    assert e.shape == (512,) and abs(np.linalg.norm(e) - 1) < 1e-4
