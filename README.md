# Face Recognition: Eigenfaces vs FaceNet, with Unknown-Person Detection

By Hrishita Babaria

![tests](https://github.com/Hrishita88/eigenfaces-vs-facenet-face-recognition/actions/workflows/tests.yml/badge.svg)

A face recognition project in two parts. First, an eigenfaces model that I built from scratch (PCA, LDA and an MLP) to identify 9 people (Bollywood actors). Second, a pretrained FaceNet that also recognises people it was never trained on and says "unknown" for strangers. It comes with a Streamlit web app, a live webcam mode with buttons, automated tests and a full report.

Full write-up with all the numbers and examples: [REPORT.md](REPORT.md) (also as [REPORT.pdf](REPORT.pdf))

**Summary:** the eigenfaces model I built from scratch gets about 68% on 9 people. A pretrained FaceNet gets 100% on the same photos, and recognises 62 people it never saw (99.8%) with just 5 photos each. It also says "unknown" for strangers.

![Pipeline](images/pipeline.png)

![Eigenfaces](images/eigenfaces.png)

## What it does
1. Reads each image, makes it grayscale, crops the face with OpenCV and resizes it to 300x300.
2. Splits the data into train (75%) and test (25%).
3. PCA with 150 components gives the eigenfaces.
4. LDA on top of the PCA features.
5. An MLP (two hidden layers of 10) does the classification.
6. Prints the accuracy, a report for each person and a confusion matrix.
7. Runs 5-fold cross validation and saves the model so `predict.py` can use it.

## Results
![Results](images/results.png)

394 images, 99 of them in the test set.

| | No face crop | With face crop |
|---|---|---|
| 5-fold cross validation | about 65% | about 68% (68.4% when repeated 5 times) |

On a single test split I got around 64-72% with the MLP, 66-73% with SVM and 68-70% with kNN. The numbers change a little every time I run it, because the data is small.

Cropping the face gave a small improvement, maybe because the model looks less at hair and background. The confusion matrix is in `images/confusion_matrix.png`.

### Eigenfaces vs pretrained FaceNet
I also tried a pretrained FaceNet (`facenet_model.py`). It turns each face into a 512 number embedding and I train a linear SVM on those, with the same split and cross validation.

| | 5-fold cross validation | Test split |
|---|---|---|
| PCA + LDA + MLP (eigenfaces) | about 68% | about 64-72% |
| FaceNet embeddings + SVM | 100% | 100% |

That is a big gap, so I checked if it was fake. About a fifth of the photos have a near-duplicate, so I grouped those together and ran cross validation again, and it still gave 100%. I think this dataset is just easy for FaceNet: 9 very different people, and FaceNet was trained on millions of faces (the celebrity dataset it was trained on may even include some of them, I did not check). So I would not expect 100% on harder photos.

### People outside the 9 (open set)
The SVM can only pick one of the 9, so any stranger gets one of their names. To fix that I stopped training a classifier (`open_set.py`). Every person is just a few saved FaceNet embeddings, and a new face is matched to the closest one. If the closest one is too far, the answer is "unknown". A new person can be added with a few photos, with no training.

I tested it on LFW, a public dataset with other people:

| Test | Result |
|---|---|
| 62 LFW people the model never saw, 5 photos enrolled each, 2713 test photos | 99.8% correct |
| Strangers from LFW, wrongly accepted as one of the 9 | 0% |
| One of the 9 hidden from the database (a stranger that looks like the others), wrongly accepted | 1.3% |
| The 9 known people, matched to the right name | 98.7% |

The distance threshold (0.8) was picked with the last two rows. My first guess of 0.9 let in 22% of the look-alike strangers, which is why I added that test. The known people number is a bit optimistic because some photos of the same person are almost duplicates. When I picked the threshold on one set of photos and tested on another (20 random splits, see the report), 0.8 gave 97.5% of known people matched and 2.7% of look-alike strangers accepted, so those are the more honest numbers. LFW is mostly famous Western people, so I would expect lower numbers on harder photos.

### Real people (me and a friend)
Most of the data above comes from the internet (the actor photos and LFW), so I also added two real people with the webcam mode: myself and a friend who agreed to take part (5 captures each, and only the face numbers are saved, no photos). Both are far from everyone else in the database (at least 0.93, where the threshold is 0.8) and from each other (1.10), and leaving out one capture at a time still matched each person correctly (10 of 10). This is a weak test, because the 5 captures were taken within a few seconds and are almost identical, so it shows that adding a person works but not how well they are recognised on another day or in other lighting. The details are in the report (section 5.10). The database with their data is not in this repository.

## Files
| File | What it does |
|---|---|
| `face_recognition.py` | The eigenfaces model (PCA, LDA, MLP), with cross validation |
| `facenet_model.py` | Same dataset with pretrained FaceNet embeddings and an SVM |
| `open_set.py` | Recognising new people and saying "unknown", tested on LFW |
| `embed.py` | Small helper that finds the face (Haar or MTCNN) and turns it into a FaceNet embedding |
| `matching.py` | Finds the closest person for an embedding, or "Unknown", and loads/saves the database (used by the app and the webcam) |
| `app.py` | Streamlit web app |
| `predict.py` | Top 3 guesses for one photo from the command line |
| `webcam.py` | Live webcam mode with buttons, draws a box and the name around each face and can add new people |
| `make_charts.py` | Makes the chart in `images/results.png` and the two diagrams |
| `experiments.py` | The extra tests for the report (separate threshold test, ROC, robustness, speed, ...) |
| `REPORT.md` | The full report: methods, all the numbers, examples and limits |
| `tests/` | Automated tests (run with `python -m pytest`) |

## How to run
```bash
pip install -r requirements.txt
python face_recognition.py
python predict.py path/to/photo.jpg
```
I tested everything with Python 3.12 and the exact library versions in the requirements files.

Photos go in `dataset/faces/<person name>/`. I have not uploaded the images. I got the dataset from here: https://github.com/robaita/introduction_to_machine_learning/blob/main/dataset.zip

For the FaceNet part:
```bash
pip install -r requirements_facenet.txt
pip install --no-deps facenet-pytorch==2.6.0
python facenet_model.py
```
The first run downloads the pretrained weights (about 100 MB). `pip check` will complain about facenet-pytorch's version limits (that is why it is installed with `--no-deps`), but it works fine with these versions.

Open set recognition (needs internet the first time, it downloads LFW, about 200 MB):
```bash
python open_set.py
```
This prints the tests above, saves the chart `images/distances.png` and saves `face_db.joblib`. It uses the MTCNN face detector by default (`detector = "mtcnn"` at the top of the file, "haar" gives the numbers in the tables above), and then the threshold it picks is 0.75 instead of 0.8. The database remembers which detector it was made with, and the app and the webcam use the same one. A database you made earlier (with Haar) keeps working as it is until you run `open_set.py` again, and then you add yourself again. Careful: it rebuilds `face_db.joblib` from the 9 original people, so anyone you added later in the app or the webcam is removed.

Web app:
```bash
streamlit run app.py
```
![Web app](images/app_home.png)

Upload a photo and it shows who it looks like, or "Unknown person":

![Web app result](images/app_unknown.png)

On the left side you can add a new person with a name and a few photos. If the photo has more than one face it uses the biggest one and tells you, and if the file is not a real image it shows an error instead of crashing.

The saved models (`*.joblib`) are not in this repo, they are made when you run the scripts. Run `open_set.py` once before starting the app, because the app needs `face_db.joblib`.

Webcam mode:
```bash
python webcam.py
```
It draws a box around every face with the name and the distance (green if it knows the person, red for "Unknown"). You can also pass a video file, like `python webcam.py video.mp4`. It needs `face_db.joblib` (from `open_set.py`). To keep it fast on a normal laptop it only checks every 5th frame.

![Webcam window](images/webcam_layout.png)

The window has buttons you click with the mouse:
- **Add person**: when a red "Unknown" box is on screen, click it, type a name in the window and click **Save**. It takes 5 frames of that face (move your head a little between them) and from then on the webcam and the app recognise them. **Cancel** (or Esc) goes back.
- **Quit**: closes the window.

Only the face numbers (embeddings) are saved in `face_db.joblib`, not the photos, and nothing is recorded. Only add people who agree to it.

The web app screenshots were taken from a copy of the database with only the 9 actors, using a plain gray picture (here the app says "Unknown person"), so no real faces are shown. The webcam picture is a schematic.

`predict.py` shows the top 3 guesses for one photo. Run `face_recognition.py` once first so the model gets saved.

Tests:
```bash
pip install -r requirements_dev.txt
python -m pytest
```
There are 17 tests. 10 of them (the matching rule with known person, "Unknown" and adding a new person, the database file, the scripts and the requirements files) run everywhere. The other 7 check the FaceNet embedding and the two face detectors, and are skipped if `facenet-pytorch` is not installed.

The extra tests from the report (separate threshold test, ROC, robustness, speed, number of PCA components) can be run one part at a time: `python experiments.py facenet`, `robust`, `speed`, `eigen`, `detector` or `added`.

## What I learned
- The dataset had 56 duplicate copies of photos (files named "- Copy"). If a photo and its copy end up one in train and one in test, the test accuracy looks better than it should, so I removed them before measuring anything.
- Eigenfaces only look at raw pixels, so lighting and pose affect the result a lot.
- With only about 44 photos per person, one train/test split is not enough, so I used cross validation.

## Limitations
- I only tested on 9 Bollywood actors and on LFW, which is mostly famous Western people. Face recognition can work worse for some skin tones, ages and photo conditions, so my numbers may not hold for other people.
- The photos are mostly clear, front facing pictures. In my tests heavy blur, very bright photos and rotated faces lowered the accuracy (details in the report). I did not test masks or glasses.
- Similar looking people can be mixed up, and the "unknown" threshold is a trade-off: a stricter one rejects more strangers but also misses some real matches.
- Face detection: the Haar cascade misses turned faces (when I rotated the test photos by 30 degrees it missed 87% of them). MTCNN finds them (98%) but is about 2.7 times slower, so it is the default for new databases and the Haar one stays available.

## License
MIT, see `LICENSE`.

## Privacy
This is a learning project. The photos are not included, and I would not use it to identify people without their permission. Anyone you add to the app or the webcam is saved only on your own computer, in `face_db.joblib`, as numbers (embeddings) and not as photos.

## Next
- Test on harder photos (more people, worse lighting and angles).
