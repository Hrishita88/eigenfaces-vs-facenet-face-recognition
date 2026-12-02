# Face Recognition with Eigenfaces and FaceNet: from 9 known people to recognising new ones

**Hrishita Babaria**

## Abstract
I built a face recognition system in three steps. First, a classic eigenfaces pipeline (PCA, LDA and a small neural network) that I wrote with scikit-learn and OpenCV. It identifies 9 people with about 68% accuracy in repeated cross validation (single test splits ranged from 64% to 73%). Second, I replaced the hand-built features with a pretrained FaceNet, which reaches 100% on the same photos. Third, I changed the design so the system is not locked to 9 people: each person is a few saved face embeddings, a new face is matched to the closest one, and if nothing is close enough the answer is "unknown". On 62 people from the public LFW dataset that the system never saw, it identified the right person 99.8% of the time with only 5 enrolled photos each. I also built a web app and a live webcam mode, enrolled two real people with the webcam (section 5.10), and I checked the numbers with separate tuning and test photos, confidence intervals, ROC curves, robustness tests (dark, blurry, rotated photos), a comparison of two face detectors (Haar and MTCNN) and timings. This report explains the methods, shows all the numbers I measured, and lists the limits of the results.

## 1. Goal
The first goal was to recognise 9 people from their photos using PCA and a neural network. While testing I found a problem: a classifier can only choose between the people it was trained on, so a stranger always gets one of the 9 names. So the second goal was to recognise people outside the 9, and to say "unknown" when a face is not in the database.

## 2. Data
| | |
|---|---|
| People | 9 Bollywood actors |
| Photos | 394 after cleaning (Aamir 50, Ajay 34, Akshay 50, Alia 50, Amitabh 25, Deepika 50, Disha 50, Farhan 35, Ileana 50) |
| Source | the dataset from the course material: https://github.com/robaita/introduction_to_machine_learning/blob/main/dataset.zip |
| Real people | Me and a friend who agreed to take part, added with the live webcam mode: 5 captures each, only the face numbers are stored and no photos (section 5.10) |
| Extra data | LFW (Labeled Faces in the Wild), a public research dataset, used only to test strangers and new people: 3023 photos of 62 people (everyone with at least 20 photos) |

**Cleaning.** The folders contained 56 copies of photos (files named "- Copy"). If a photo is in the training set and its copy is in the test set, the model is tested on something it has already seen, so I removed them. After that there were 394 photos. I did not measure how much this changed the accuracy.

The photos themselves are not published with the project (see the privacy note at the end).

## 3. Methods

![Pipeline](images/pipeline.png)

### 3.1 Eigenfaces (the part I built from scratch)
1. Read each photo in grayscale, find the face with OpenCV's Haar cascade (if none is found, keep the whole photo), resize to 300x300 and flatten, so each photo becomes a vector of 90,000 numbers.
2. Split into 295 training and 99 test photos (75/25, the same share of each person in both).
3. **PCA** with 150 components (whitened) on the training set. The components, shown as images, are the "eigenfaces".

   ![Eigenfaces](images/eigenfaces.png)

4. **LDA** on the PCA features to separate the people better.
5. **MLP** classifier with two hidden layers of 10 neurons. I also tried an SVM and kNN on the same features.
6. To compare fairly I also used 5-fold stratified cross validation, with PCA and LDA fitted inside each fold (so the test fold never leaks into them).

### 3.2 Pretrained FaceNet
FaceNet is a deep network that turns a face into a vector of 512 numbers (an embedding), so that photos of the same person are close together and photos of different people are far apart. I used `InceptionResnetV1` pretrained on VGGFace2 from the `facenet-pytorch` package. A face is cropped (with the Haar cascade in most of the experiments, and MTCNN in section 5.9), resized to 160x160, scaled to the range -1 to 1, and its embedding is normalised to length 1. A linear SVM on these embeddings is the FaceNet classifier. I did not train or fine-tune FaceNet itself.

### 3.3 Recognising people outside the 9 (open set)
I stopped using a classifier. Each person is just their saved embeddings. For a new face I compute its embedding and find the **closest saved embedding** (Euclidean distance). If that distance is below a **threshold**, the answer is that person. If not, the answer is **"unknown"**. A new person is added by saving a few embeddings, with no training. The threshold was chosen with the experiments in section 4.4. The database file also remembers which face detector (Haar or MTCNN) was used to crop the faces, because a new face has to be cropped in the same way (section 5.9).

## 4. Results

### 4.1 Eigenfaces on the 9 people
The numbers change a little between runs, because the PCA solver is randomised and the data is small, so I report ranges from my runs.

| Setting | Result |
|---|---|
| MLP, single test split (99 photos) | 64-72% over several runs |
| SVM, same split | 66-73% |
| kNN (k=3), same split | 68-70% |
| 5-fold cross validation, no face crop | 65.5% (+/- 9.0) |
| 5-fold cross validation, with face crop | 69.3% (+/- 5.2) and 71.6% (+/- 4.6) in two runs, 68.4% when repeated 5 times (section 5.8) |

Cropping the face helped by about 3-6 points (65.5% without the crop against 68-72% with it) and made the folds more consistent, probably because the model sees less hair and background.

**Where it goes wrong.** This is the confusion matrix of one MLP run on the test split (65 of 99 correct, 65.7%):

![Confusion matrix](images/confusion_matrix.png)

The most common mistakes were Deepika predicted as Disha (4 times), Ajay as Aamir (4), and Akshay as Alia (3) or Disha (3). With only about 44 photos per person, and eigenfaces looking at raw pixels, this is what I expected: lighting, pose and expression change the pixels more than the identity does.

### 4.2 FaceNet on the same 9 people
| Test | Result |
|---|---|
| Single test split (99 photos) | 100% |
| 5-fold cross validation | 100% (+/- 0.0) |
| Cross validation with near-duplicate photos grouped together | 100% |

100% is suspicious, so I checked it. 88 of the 394 photos (22%) have a near-twin (embedding distance under 0.3), so I put those twins in the same group and ran cross validation again, so a photo and its twin are never split between train and test. It was still 100%. In that check (done on the uncropped photos) the closest pair of photos from two different people was at distance 0.72, which is farther than the distance from a typical photo to its nearest neighbour, which is always the same person (median 0.47). So the 9 people are simply easy to separate for FaceNet. I would not expect 100% on harder photos, and FaceNet's training data may even include some of these people (I did not check).

![Results](images/results.png)

In the left chart, the "no face crop" bar is one 5-fold cross validation (65.5%) and the "face crop" bar is the cross validation repeated 5 times (68.4%, section 5.8). The right chart uses the Haar detector (section 5.9 has the MTCNN version).

### 4.3 People the system has never seen
I enrolled 5 photos each of the 62 LFW people (no training) and tested on all their other photos.

| | |
|---|---|
| People | 62 |
| Test photos | 2713 |
| Correct person found | **99.8%** |

### 4.4 Choosing the "unknown" threshold
Three groups of photos were measured against the database of the 9 people (60% of each person's photos as the database, 40% as test):

- **known people:** the held-out 40% of the 9 people;
- **LFW strangers:** all 3023 LFW photos (mostly Western public figures);
- **look-alike strangers:** one of the 9 is removed from the database and tested as a stranger. This person looks like the others (same kind of photos), so it is a harder test.

| Threshold | Known people matched to the right name | LFW strangers wrongly accepted | Look-alike strangers wrongly accepted |
|---|---|---|---|
| 0.60 | 75.3% | 0.0% | 0.0% |
| 0.70 | 92.4% | 0.0% | 0.0% |
| 0.75 | 96.2% | 0.0% | 0.3% |
| **0.80** | **98.7%** | **0.0%** | **1.3%** |
| 0.85 | 100.0% | 0.0% | 9.6% |
| 0.90 | 100.0% | 0.0% | 22.1% |
| 1.00 | 100.0% | 1.5% | 61.4% |

My first idea was 0.9, which matches all the known people and also let in 22% of the look-alike strangers. The look-alike test is what showed this problem. I picked **0.8** as the best balance (section 5.1 checks this again with separate photos).

How far each group is from the database:

| Distance to the closest person | median | 5th percentile | 95th percentile |
|---|---|---|---|
| Known people (right name) | 0.51 | 0.21 | 0.72 |
| LFW strangers | 1.17 | 1.05 | 1.28 |
| Look-alike strangers | 0.97 | 0.82 | 1.13 |

![Distances](images/distances.png)

## 5. Additional experiments
I ran more tests to check how solid the numbers are. They are all in `experiments.py`. Everything used the same photos as before (9 actors and LFW), and the random draws are repeated several times, so I report the average and the spread.

### 5.1 Is the threshold choice honest? (separate tuning and test photos)
In section 4.4 I chose the threshold on the same photos that I reported. To check that, I split each person's photos into 50% database, 25% tuning and 25% test, and split the LFW people into a tuning group and a test group. I picked the best threshold on the tuning part only and measured on the test part. I repeated this with 20 random splits.

| | Threshold tuned on the tuning part | Fixed at 0.8 |
|---|---|---|
| Threshold | 0.76 +/- 0.03 (between 0.70 and 0.81) | 0.80 |
| Known people matched to the right name | 95.1% +/- 2.6 | 97.5% +/- 1.0 |
| LFW strangers wrongly accepted | 0.0% +/- 0.0 | 0.0% +/- 0.0 |
| Look-alike strangers wrongly accepted | 1.1% +/- 1.6 | 2.7% +/- 2.1 |

Two things came out of this. The numbers on separate test photos are a bit worse than my single-split numbers in section 4.4 (97.5% and 2.7% instead of 98.7% and 1.3%), so those were slightly optimistic. Also, the best threshold moves between 0.70 and 0.81 depending on the split, so there is no single perfect value. I kept 0.8, which is inside that range. A lower threshold trades a few missed matches for fewer false accepts.

### 5.2 Confidence intervals
A single accuracy number from a small test set can be misleading, so these are 95% confidence intervals (Wilson):

| Result | Interval |
|---|---|
| FaceNet on the 9 people, 99 of 99 right | 96.3% to 100% |
| Eigenfaces MLP, 65 of 99 right | 55.9% to 74.3% |
| 62 new LFW people, about 2708 of 2713 right | 99.6% to 99.9% |

The eigenfaces interval is wide (about 56% to 74%), so "65%" should not be read too precisely. The gap to FaceNet is still clear.

### 5.3 How many photos does a person need?
I put 1, 2, 3, 5 or 10 photos of each person in the database and tested on all their other photos (10 random draws each).

| Photos per person | 62 LFW people | The 9 actors |
|---|---|---|
| 1 | 98.0% +/- 1.9 | 97.0% +/- 1.9 |
| 2 | 99.4% +/- 0.1 | 98.5% +/- 1.1 |
| 3 | 99.6% +/- 0.1 | 99.4% +/- 0.5 |
| 5 | 99.7% +/- 0.1 | 99.6% +/- 0.5 |
| 10 | 99.8% +/- 0.1 | 99.9% +/- 0.2 |

![Photos per person and people in the database](images/enrollment.png)

One photo is already enough for about 97-98%, and the gain flattens after about 3 photos. The actor numbers are a little optimistic because some of their photos are near-duplicates. The photos in this dataset are fairly similar to each other, so for a webcam with different lighting I would still add 5 or more varied photos (see the 0.73 example in section 6).

### 5.4 Known people against strangers (ROC)
Half of each person's photos is the database, the other half is tested. A stranger photo is "accepted" when its distance is below the threshold.

| | vs LFW strangers | vs look-alike strangers |
|---|---|---|
| AUC | 1.000 | 0.996 |
| Equal error rate | 0.0% | 2.3% |
| Known people matched at 1% false accepts | 100% | 98.0% |
| Known people matched at 0.1% false accepts | 100% | 92.9% |

![ROC curve](images/roc.png)

(A false accept rate of exactly 0 is drawn at 10^-4 because of the log scale.) Against ordinary strangers the two groups are completely separable. Against look-alikes it is very good but not perfect, which matches the earlier look-alike results.

### 5.5 How many people in the database?
I enrolled 5 photos each for 5, 10, 20, 40 and 62 LFW people (10 random draws each) and tested on their other photos. Accuracy went from 99.90% (5 people) to 99.69% (62 people), a very small drop (right chart in the figure above). I only tested up to 62 people, so I cannot say what happens with thousands.

### 5.6 Robustness: dark, blurry and rotated photos
I changed the 198 test photos of the 9 actors in different ways and checked them against the database (196 photos), at threshold 0.8. "Face not found" means the OpenCV detector found no face, and in that case my test used the whole image instead.

| Change | Matched right at 0.8 | Closest name right (any distance) | Face not found |
|---|---|---|---|
| Original photo | 98.0% | 100% | 0.5% |
| Mirrored | 97.5% | 100% | 1.0% |
| Darker (40% brightness) | 95.5% | 100% | 0.5% |
| Brighter (160%) | 88.4% | 99.0% | 0.5% |
| Low contrast | 94.9% | 100% | 1.0% |
| Blur (9x9) | 95.5% | 100% | 1.0% |
| Blur (21x21) | 75.8% | 93.9% | 0.5% |
| Rotated 15 degrees | 95.5% | 99.0% | 20.2% |
| Rotated 30 degrees | 86.4% | 96.0% | 87.4% |
| Low resolution (40 px) | 90.4% | 98.5% | 0.5% |
| JPEG quality 10 | 91.4% | 98.5% | 0.5% |
| Noise (sigma 25) | 89.9% | 99.5% | 1.0% |

![Robustness](images/robustness.png)

FaceNet holds up reasonably well: most changes cost between 3 and 10 points, and the closest name is almost always still right. Heavy blur is the worst case (75.8%), and over-bright photos also hurt. In these cases the name is usually still the closest one, but the distance gets larger than 0.8, so the face is called "Unknown". The detector is the weak point for rotation: at 30 degrees it finds no face in 87% of the photos. My test then used the whole image, which still worked well, but in webcam mode a face that is not detected gets no box at all.

### 5.7 Speed
Measured on my laptop CPU (Intel, 6 threads, no GPU):

| | Time |
|---|---|
| Face detection on a 640x480 frame | 11 ms +/- 1 |
| FaceNet embedding of one face | 51 ms +/- 6 |
| A frame the webcam mode processes, with 1 / 2 / 3 faces | 61 / 110 / 160 ms |
| Average per frame in webcam mode (it processes every 5th frame) | 12 / 22 / 32 ms |

So the processing alone would allow about 80 frames per second with one face, or about 30 with three faces. This leaves out the camera and drawing the window, and every 5th frame takes about 60 ms, so a small stutter is possible. The FaceNet weights are 112 MB, one embedding is 512 numbers (2 KB), and the database of the 394 photos is 788 KB.

### 5.8 Eigenfaces: repeated cross validation and number of components
To get a steadier eigenfaces number I repeated 5-fold cross validation 5 times with different shuffles (150 components): the mean is **68.4%**, the folds vary by +/- 6.1 points, and the 5 repeats gave 71.3%, 66.5%, 69.5%, 65.2% and 69.5%. I think "about 68%" is the best single number for the eigenfaces model.

| PCA components | Cross validation accuracy |
|---|---|
| 30 | 51.0% +/- 5.0 |
| 50 | 59.7% +/- 5.8 |
| 100 | 69.6% +/- 4.7 |
| 150 | 71.3% +/- 5.8 |
| 200 | 65.2% +/- 5.2 |

![PCA components](images/pca_components.png)

Too few components lose information (30 gives only 51%), and the accuracy is best around 100-150 components. With a spread of about 5 points, 100 and 150 are not clearly different, and the drop at 200 may also be partly noise, so I kept 150.

### 5.9 Face detector: Haar against MTCNN
The detector is the step that finds the face before FaceNet. All the numbers above used OpenCV's Haar cascade. Section 5.6 showed that it misses turned faces, so I added MTCNN (from `facenet-pytorch`) as a second detector and compared both with the same photos and the same FaceNet. The comparison is in `experiments.py` (`python experiments.py detector`).

**Normal photos.** Both detectors find the face in almost every photo (Haar 99.0%, MTCNN 100% of the 394 photos). Half of each person's photos is the database, and the rest is tested at threshold 0.8, 20 random splits:

| | Haar | MTCNN |
|---|---|---|
| Known people matched to the right name | 97.8% +/- 0.8 | 98.7% +/- 0.7 |
| Closest name right (any distance) | 99.9% | 100.0% |
| Look-alike strangers wrongly accepted | 2.8% +/- 2.0 | 3.5% +/- 1.0 |
| LFW strangers wrongly accepted | 0.0% | 0.0% |

On normal photos they are about equal. MTCNN matches slightly more known people and accepts slightly more look-alikes, and both differences are within the spread between splits.

**Turned faces and faces in a bigger picture.** The 198 test photos were changed as in section 5.6. "In a 640x480 picture" puts a 150 px face in the middle of a webcam-sized picture. Same database and threshold 0.8 for both:

| Change | Haar: face found | Haar: matched right at 0.8 | MTCNN: face found | MTCNN: matched right at 0.8 |
|---|---|---|---|---|
| Original photo | 99.5% | 98.0% | 100.0% | 99.0% |
| Rotated 15 degrees | 79.8% | 95.5% | 99.5% | 96.0% |
| Rotated 30 degrees | 12.6% | 86.4% | 98.0% | 91.9% |
| Rotated 45 degrees | 9.6% | 63.1% | 81.3% | 69.2% |
| Darker (40% brightness) | 99.5% | 95.5% | 100.0% | 97.0% |
| Blur (9x9) | 99.0% | 95.5% | 100.0% | 96.5% |
| Small face in a 640x480 picture | 100.0% | 97.5% | 100.0% | 99.0% |
| Small face, tilted 25 degrees | 37.9% | **37.4%** | 100.0% | **92.9%** |

![Haar against MTCNN](images/detector.png)

This is where MTCNN helps. When a face is tilted in a bigger picture, like in front of a webcam, Haar finds it in only 38% of the cases and the person is matched correctly only 37% of the time. MTCNN finds it every time and matches 93%. For photos rotated by 30 degrees, Haar finds the face in 13% of the photos and MTCNN in 98%. (The rotated photos still get matched fairly often with Haar, because my test then uses the whole picture, but in the webcam mode a face that is not found gets no box at all.)

**Speed.** On a 640x480 picture, detection takes 21 ms +/- 1 with Haar and 57 ms +/- 4 with MTCNN, about 2.7 times slower. (Section 5.7 quotes 11 ms for Haar because the webcam mode only looks for faces of at least 60 px, which is faster.) With one face, a processed webcam frame costs about 72 ms with Haar and about 108 ms with MTCNN (detection plus the 51 ms embedding). The webcam mode processes every 5th frame, so the average is about 14 ms and 22 ms per frame, but the processed frame itself can cause a small visible stutter.

**What I changed.** MTCNN is now the detector for newly built databases (`open_set.py` has `detector = "mtcnn"`, and "haar" gives the old behaviour). The database file remembers which detector made its embeddings, and the app and the webcam use that same detector when they look at a new face, because the faces must be cropped in the same way. A database made earlier (without a saved detector) still works and uses Haar, so nothing broke.

**Threshold for MTCNN.** I repeated the experiment of section 4.4 with MTCNN (one split, 9 actors against LFW and look-alike strangers). The 62 new LFW people were identified 99.8% of the time, the same as before, because those photos are not cropped by the detector.

| Threshold | Known people matched | LFW strangers accepted | Look-alike strangers accepted |
|---|---|---|---|
| 0.70 | 94.3% | 0.0% | 0.0% |
| **0.75** | **96.8%** | **0.0%** | **0.8%** |
| 0.80 | 99.4% | 0.0% | 4.3% |
| 0.90 | 100.0% | 0.0% | 21.3% |

The best balance with MTCNN is **0.75** (lower than 0.8), and this is the threshold saved in a new database. Distance to the closest person (median, 5th and 95th percentile): known people 0.49, 0.23 and 0.71; LFW strangers 1.17, 1.05 and 1.27; look-alike strangers 0.99, 0.81 and 1.14. As in section 4.4, this threshold was chosen on one split and not checked again with separate test photos (section 5.1), so it carries the same small optimism.

### 5.10 Two real people, enrolled with a webcam
Until now all the data came from the internet (the actor photos and LFW). To also try the system on real people, I added two people with the webcam mode: myself and a friend who agreed to take part. Each was added with the **Add person** button (5 captures, taken over a few seconds), so only 5 face embeddings per person are stored, and no photos. I measured them with `python experiments.py added`, which needs my own `face_db.joblib`. That file is not in the repository because it contains face data of real people, and I leave the names out of this report on purpose.

| | Me | My friend |
|---|---|---|
| Captures stored | 5 | 5 |
| Distance between a person's own captures (average / largest) | 0.12 / 0.14 | 0.17 / 0.23 |
| Closest of the 9 actors | 0.93 | 1.08 |
| Closest to the other real person | 1.10 | 1.10 |
| One capture left out: matched to the right person (threshold 0.8) | 5 of 5 | 5 of 5 |

Both of them are far from everybody else in the database (0.93 or more, where the threshold is 0.8) and far from each other (1.10). I also ran the live webcam mode on myself and it showed my name, but that was a quick look and not a measurement.

This is a weaker test than the ones above, and I want to be clear about that. The 5 captures were taken within a few seconds, so they are almost the same picture: two captures of the same person are only 0.12-0.17 apart, while two dataset photos of the same actor are 0.76 apart on average, because those photos were taken in different situations. So "5 of 5" only shows that adding a person works and that the real people are well separated from the others. It does not show how well they are recognised on another day or in other lighting. That needs separate test photos, which is the next step.

## 6. Examples
These come from the real app and webcam code. The two examples with someone already in the database use photos that are saved in it, so they are not fair accuracy tests. They only show that the app works.

| Input | What the app showed |
|---|---|
| A photo of someone already in the database (a video clip of two of the actors) | the right name, with distances of about 0.25-0.35 |
| A stranger from LFW | "Unknown person", closest was Deepika at distance 1.01 (needs to be under 0.8) |
| A plain gray image | "Unknown person", closest was Aamir at 1.11 |
| A stranger in a video clip | red "Unknown" box with distances of about 1.08-1.11 |
| A new person (5 LFW photos added in the app), then a **different** photo of them | "This looks like New Person" at distance **0.73** |
| A photo with two faces | warning "Found 2 faces, using the biggest one", then the match |
| A text file renamed to .jpg | error "Could not read this file" instead of a crash |

The 0.73 for the new person is worth noting: it is under the threshold of 0.8, but close to the 95th percentile (0.72) of correct matches. With only 5 enrolled photos, the margin is smaller than for the people with 25-50 photos, and adding more photos with different lighting and angles makes it more robust.

## 7. The application
- **Web app** (Streamlit): upload a photo (the face is found with the detector saved in the database), see the name or "Unknown person" and the three closest people with their distances. A sidebar form adds a new person from a name and a few photos.

![Web app](images/app_home.png)

![Web app result](images/app_unknown.png)

These screenshots come from a copy of the database with only the 9 actors, using a plain gray picture (so the app says "Unknown person"), so no real faces are shown.

- **Webcam mode**: a live window that draws a green box and name around known people and a red box for unknown ones. It has clickable buttons: **Add person** (click it while a red box is on screen, type a name in the window, click **Save**, and it takes 5 frames of that face), **Cancel** and **Quit**. It only checks every 5th frame to stay fast on a laptop. I tested the full add-person flow on a video file with scripted mouse clicks and typing, and then on my own webcam.

![Webcam window](images/webcam_layout.png)

## 8. Limitations
- Only 9 actors plus LFW were tested. LFW is mostly famous Western people, and face recognition can work worse for some skin tones, ages and photo conditions, so these numbers may not hold for other people.
- The photos I looked at are mostly clear and front facing. Bad lighting, side angles, masks or sunglasses will lower the accuracy.
- The threshold in section 4.4 was chosen on the same data that I report. Section 5.1 repeats it with separate tuning and test photos, and the numbers there are a bit worse (97.5% of known people matched and 2.7% of look-alike strangers accepted at 0.8). The "known people" numbers are also a little optimistic because some photos of the same person are almost duplicates.
- Look-alike people can still be accepted (1.3% in my first test and 2.7% on separate test photos at the chosen threshold), and the threshold trades missed matches against false matches.
- The two real people in section 5.10 were enrolled from captures taken within a few seconds, so my test with them is weak. I have not yet tested them with photos from other days or other lighting.
- Three pairs of exactly identical photos (same content, different file names, each pair inside one person's folder) are still in the dataset. I found them after the experiments were done and did not remove them, because that would change every number in this report. The effect should be very small (6 of 394 photos).
- Sections 3 to 5.8 use the Haar cascade for face detection, which misses turned faces. MTCNN fixes most of that (section 5.9) and is now the default for new databases, but it is about 2.7 times slower, and its threshold (0.75) was tuned on one split only.
- The eigenfaces results are noisy (my single-split runs ranged over about 8 points, and the 95% interval for one 99-photo test is about 56% to 74%) because of the small data, so the cross validation numbers (about 68%) are the ones to trust.
- With the Haar detector, rotated faces are the weak point: at 30 degrees it misses 87% of the photos (section 5.6). MTCNN misses only 2% (section 5.9).

## 9. Reproducing the results
Everything was run with Python 3.12 and the exact versions in `requirements.txt` and `requirements_facenet.txt`. The random seeds are fixed (42) except the randomised PCA solver in the eigenfaces script, which is why those numbers move slightly.

```bash
pip install -r requirements.txt
python face_recognition.py          # eigenfaces, cross validation
pip install -r requirements_facenet.txt
pip install --no-deps facenet-pytorch==2.6.0
python facenet_model.py             # FaceNet on the 9 people
python open_set.py                  # new people, unknown (downloads LFW, 200 MB)
python experiments.py facenet       # extra tests: threshold, ROC, ...
python experiments.py robust        # dark, blurry, rotated photos
python experiments.py speed         # timings
python experiments.py eigen         # repeated cross validation, number of PCA components
python experiments.py detector      # Haar against MTCNN
python experiments.py added         # people added with the webcam (needs your own face_db.joblib)
streamlit run app.py                # web app
python webcam.py                    # webcam mode
```
The project also has 17 automated tests (`pip install -r requirements_dev.txt`, then `python -m pytest`). They check the matching rule that the app and the webcam use (finding a known person, saying "Unknown" for a stranger, recognising a newly added person), the FaceNet embedding, that every script has no syntax errors, and that the requirements are pinned. I also checked that the tests can fail: when I broke the matching rule on purpose, 4 of the 7 matching tests failed (the other 3 check the sorting and the database file, which that rule does not touch).

The numbers in sections 3 to 5.8 were made with the Haar detector. To reproduce them with `open_set.py`, set `detector = "haar"` at the top of the file (the default is now `"mtcnn"`).

Note: `open_set.py` rebuilds `face_db.joblib` from the 9 original people, so it removes anyone added later in the app or webcam.

## 10. Privacy and ethics
This is a learning project. The photos are not included, and the system should not be used to identify people without their permission. Only face embeddings (lists of numbers) are saved, not photos, and everything runs on the local computer. The saved models and database files are kept out of the repository.

## 11. Conclusion and next steps
Building eigenfaces myself showed why it struggles with lighting and pose (about 68% in repeated cross validation). A pretrained FaceNet is much better (100% on the 9 people, 99.8% on 62 new people), and the bigger lesson was in the design: a classifier cannot say "unknown", but a distance threshold on embeddings can, and testing it with look-alike strangers showed that my first threshold was too loose. Next steps: an independent test with photos of real people taken on other days and in other lighting, and re-checking the MTCNN threshold with separate test photos.
