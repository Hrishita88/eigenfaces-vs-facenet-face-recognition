import cv2
import numpy as np
import streamlit as st
from embed import get_embedding, crop_face, find_faces
from matching import distances_to_people, load_db, save_db

# run with: streamlit run app.py
# needs face_db.joblib from open_set.py

st.title("Face Recognition")
st.write("Upload a photo. It is matched against the people saved in the database, and if nobody is close enough it says unknown.")

db_emb, db_names, threshold, detector = load_db()

def read_image(file):
    data = np.frombuffer(file.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)   # None if it is not a real image

# ---------- add a new person ----------
st.sidebar.header("Add a new person")
new_name = st.sidebar.text_input("Name")
new_files = st.sidebar.file_uploader("3 to 5 photos of them", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
if st.sidebar.button("Add"):
    if new_name and len(new_files) >= 1:
        added = 0
        for f in new_files:
            img = read_image(f)
            if img is None:
                st.sidebar.warning("Could not read " + f.name)
                continue
            db_emb.append(get_embedding(img, detector=detector))
            db_names.append(new_name)
            added += 1
        if added > 0:
            save_db(db_emb, db_names, threshold, detector)
            st.sidebar.success("Added %s with %d photos" % (new_name, added))
    else:
        st.sidebar.warning("Write a name and add at least one photo")

st.caption("People in the database: " + ", ".join(sorted(set(db_names))))

# ---------- recognise ----------
file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
if file is not None:
    img = read_image(file)
    if img is None:
        st.error("Could not read this file, try another jpg or png.")
        st.stop()

    n_faces = len(find_faces(img, detector))
    if n_faces == 0:
        st.warning("No face found, using the whole image.")
    elif n_faces > 1:
        st.warning("Found %d faces, using the biggest one." % n_faces)

    face = crop_face(img, detector)
    st.image(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), width=250)

    e = get_embedding(img, detector=detector)
    top3 = distances_to_people(e, db_emb, db_names)[:3]

    if top3[0][1] < threshold:
        st.subheader("This looks like " + top3[0][0])
    else:
        st.subheader("Unknown person")
        st.write("Closest was %s but it is too far (%.2f, needs to be under %.2f)." % (top3[0][0], top3[0][1], threshold))

    st.write("Closest people (smaller distance is better):")
    for name, dist in top3:
        st.write("%s: %.2f" % (name, dist))

st.caption("Only for learning. Accuracy depends a lot on photo quality, and similar looking people can be mixed up. Face detector: " + detector + ".")
