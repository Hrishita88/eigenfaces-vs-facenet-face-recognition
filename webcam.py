import sys
import cv2
from embed import get_embedding, find_faces
from matching import who_is_it, load_db, save_db

# python webcam.py            (uses the webcam)
# python webcam.py video.mp4  (or a video file)
# use the buttons in the window with the mouse
# needs face_db.joblib from open_set.py

db_emb, db_names, threshold, detector = load_db()

source = 0
if len(sys.argv) > 1:
    source = sys.argv[1]
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    sys.exit("could not open the webcam / video")

window = "Face recognition"
click = None

def mouse(event, x, y, flags, param):
    global click
    if event == cv2.EVENT_LBUTTONDOWN:
        click = (x, y)

cv2.namedWindow(window)
cv2.setMouseCallback(window, mouse)

def draw_button(frame, text, rect, color):
    x1, y1, x2, y2 = rect
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    cv2.putText(frame, text, (x1 + 12, y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def clicked(rect):
    if click is None:
        return False
    return rect[0] <= click[0] <= rect[2] and rect[1] <= click[1] <= rect[3]

add_btn = (10, 10, 190, 50)
quit_btn = (200, 10, 290, 50)
save_btn = (10, 10, 110, 50)
cancel_btn = (120, 10, 240, 50)

mode = "live"       # live, naming or saving
new_name = ""
target = None       # where the unknown face was when add person was clicked
saved = 0
message = ""
message_frames = 0
frame_count = 0
results = []

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # the embedding is slow on a cpu, so only look at every 5th frame
    if frame_count % 5 == 0:
        faces = find_faces(frame, detector, min_size=60)
        results = []
        for (fx, fy, fw, fh) in faces:
            e = get_embedding(frame[fy:fy+fh, fx:fx+fw], crop=False)
            name, dist = who_is_it(e, db_emb, db_names, threshold)
            results.append((fx, fy, fw, fh, name, dist, e))

        # saving a new person: take the embedding of the face closest to where it was
        if mode == "saving" and len(results) > 0:
            r = min(results, key=lambda r: (r[0] + r[2]/2 - target[0])**2 + (r[1] + r[3]/2 - target[1])**2)
            if abs(r[0] + r[2]/2 - target[0]) < r[2]:
                db_emb.append(r[6]); db_names.append(new_name)
                saved += 1
                if saved == 5:
                    save_db(db_emb, db_names, threshold, detector)
                    message = "Added " + new_name
                    message_frames = 60
                    mode = "live"
    frame_count += 1

    for (fx, fy, fw, fh, name, dist, e) in results:
        color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), color, 2)
        cv2.putText(frame, "%s (%.2f)" % (name, dist), (fx, max(fy-10, 70)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # buttons
    if mode == "live":
        draw_button(frame, "Add person", add_btn, (160, 90, 0))
        draw_button(frame, "Quit", quit_btn, (70, 70, 70))
        if clicked(quit_btn):
            break
        if clicked(add_btn):
            unknown = [r for r in results if r[4] == "Unknown"]
            if len(unknown) == 0:
                message = "No unknown face on screen"
                message_frames = 45
            else:
                r = max(unknown, key=lambda r: r[2])
                target = (r[0] + r[2]/2, r[1] + r[3]/2)
                new_name = ""
                mode = "naming"
    elif mode == "naming":
        draw_button(frame, "Save", save_btn, (0, 130, 0))
        draw_button(frame, "Cancel", cancel_btn, (70, 70, 70))
        cv2.putText(frame, "Type a name: " + new_name + "_", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Only add people who agree to it", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if clicked(cancel_btn):
            mode = "live"
        if clicked(save_btn):
            if new_name.strip() == "" or new_name.lower() == "unknown":
                message = "Type a name first"
                message_frames = 45
            else:
                new_name = new_name.strip()
                mode = "saving"
                saved = 0
    else:
        cv2.putText(frame, "Saving %s: %d/5 (move your head a little)" % (new_name, saved), (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    click = None

    if message_frames > 0:
        cv2.putText(frame, message, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        message_frames -= 1
    elif mode == "live":
        cv2.putText(frame, "Red box = unknown person. Click Add person to save them.", (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow(window, frame)
    key = cv2.waitKey(1) & 0xFF

    # typing the name
    if mode == "naming" and key != 255:
        if key == 8:
            new_name = new_name[:-1]
        elif 32 <= key < 127 and len(new_name) < 20:
            new_name += chr(key)
        elif key == 13:
            click = (save_btn[0] + 1, save_btn[1] + 1)
        elif key == 27:
            mode = "live"

    # closed the window with the x
    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
