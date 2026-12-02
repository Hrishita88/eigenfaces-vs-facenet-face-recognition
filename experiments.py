import sys, os, time, platform, cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from embed import get_embedding, crop_face, face_cascade

# extra tests for the report, run one part at a time:
#   python experiments.py facenet   (threshold, confidence intervals, photos per person, ROC, gallery size)
#   python experiments.py robust    (what happens with dark, blurry, rotated photos...)
#   python experiments.py speed     (how fast it is)
#   python experiments.py eigen     (eigenfaces: repeated cross validation, number of PCA components)
#   python experiments.py detector  (haar against mtcnn for finding the face)
#   python experiments.py added     (the people added later with the webcam or the app, needs your own face_db.joblib)
# the plots are saved in images/

part = sys.argv[1] if len(sys.argv) > 1 else "facenet"
dir_name = "dataset/faces"
people = sorted(os.listdir(dir_name))
os.makedirs("images", exist_ok=True)

paths = []; y9 = []
for p, person in enumerate(people):
    for f in sorted(os.listdir(os.path.join(dir_name, person))):
        paths.append(os.path.join(dir_name, person, f)); y9.append(p)
paths = np.array(paths); y9 = np.array(y9)

blue = "#2a78d6"; orange = "#eb6834"; aqua = "#1baf7a"; ink2 = "#52514e"

def wilson(k, n, z=1.96):
    # 95% interval for an accuracy of k right out of n
    p = k / n
    d = 1 + z*z/n
    c = p + z*z/(2*n)
    w = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (c - w)/d, (c + w)/d

def dist(P, G):
    # embeddings have length 1, so this is the same as the euclidean distance
    return np.sqrt(np.maximum(2 - 2 * P @ G.T, 0))

def half_split(seed=42):
    # half of every person's photos is the database, the other half is for testing
    r = np.random.RandomState(seed)
    gal = []; probe = []
    for p in range(len(people)):
        idx = r.permutation(np.where(y9 == p)[0])
        gal += list(idx[:len(idx)//2]); probe += list(idx[len(idx)//2:])
    return np.array(gal), np.array(probe)


# ======================================================================
if part == "facenet":
    from sklearn.datasets import fetch_lfw_people

    if os.path.exists("emb_cache.npz"):
        c = np.load("emb_cache.npz")
        emb9 = c["emb9"]; lfw_emb = c["lfw_emb"]; lfw_y = c["lfw_y"]
    else:
        emb9 = np.array([get_embedding(cv2.imread(p)) for p in paths])
        lfw = fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.0)
        imgs = (lfw.images * 255).astype(np.uint8) if lfw.images.max() <= 1.0 else lfw.images.astype(np.uint8)
        lfw_emb = np.array([get_embedding(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), crop=False) for im in imgs])
        lfw_y = lfw.target
        np.savez("emb_cache.npz", emb9=emb9, lfw_emb=lfw_emb, lfw_y=lfw_y)
    n_lfw = lfw_y.max() + 1
    print("embeddings:", emb9.shape, lfw_emb.shape, "LFW people:", n_lfw)

    # ---------- 1. threshold chosen on one part of the photos, tested on another ----------
    # every person's photos are split 50% database / 25% tuning / 25% test, and the LFW people
    # are split in two groups (tuning / test). repeated 20 times with different random splits.
    print("\n1) threshold tuned on the tuning part, results on the separate test part (20 random splits)")
    grid = np.arange(0.5, 1.2, 0.01)
    chosen = []; res = {"known": [], "lfw": [], "look": []}; res8 = {"known": [], "lfw": [], "look": []}
    for seed in range(20):
        r = np.random.RandomState(seed)
        gal = []; tune = []; test = []
        for p in range(9):
            idx = r.permutation(np.where(y9 == p)[0])
            a = len(idx) // 2; b = a + len(idx) // 4
            gal += list(idx[:a]); tune += list(idx[a:b]); test += list(idx[b:])
        gal = np.array(gal); tune = np.array(tune); test = np.array(test)
        G = emb9[gal]; Gy = y9[gal]
        lp = r.permutation(n_lfw)
        lfw_tune = np.isin(lfw_y, lp[:n_lfw//2]); lfw_test = ~lfw_tune

        def scores(probe_idx, lfw_mask):
            P = emb9[probe_idx]; Py = y9[probe_idx]
            D = dist(P, G)
            d_known = D.min(1); right = Gy[D.argmin(1)] == Py
            d_lfw = dist(lfw_emb[lfw_mask], G).min(1)
            d_look = []
            for q in range(9):
                d_look += list(dist(P[Py == q], G[Gy != q]).min(1))
            return d_known, right, d_lfw, np.array(d_look)

        dk, rt, dl, dh = scores(tune, lfw_tune)
        best = None
        for thr in grid:
            s = np.mean((dk < thr) & rt) - max(np.mean(dl < thr), np.mean(dh < thr))
            if best is None or s > best[0] + 1e-9:
                best = (s, thr)
        thr = best[1]; chosen.append(thr)
        dk, rt, dl, dh = scores(test, lfw_test)
        res["known"].append(np.mean((dk < thr) & rt)); res["lfw"].append(np.mean(dl < thr)); res["look"].append(np.mean(dh < thr))
        res8["known"].append(np.mean((dk < 0.8) & rt)); res8["lfw"].append(np.mean(dl < 0.8)); res8["look"].append(np.mean(dh < 0.8))
    print("   threshold chosen on the tuning part: %.2f +/- %.2f (min %.2f, max %.2f)" % (np.mean(chosen), np.std(chosen), min(chosen), max(chosen)))
    for name, label in [("known", "known people matched right"), ("lfw", "LFW strangers accepted"), ("look", "look-alike strangers accepted")]:
        print("   test part, tuned threshold:  %-30s %5.1f%% +/- %.1f" % (label, np.mean(res[name])*100, np.std(res[name])*100))
    for name, label in [("known", "known people matched right"), ("lfw", "LFW strangers accepted"), ("look", "look-alike strangers accepted")]:
        print("   test part, fixed 0.8:        %-30s %5.1f%% +/- %.1f" % (label, np.mean(res8[name])*100, np.std(res8[name])*100))

    # ---------- 2. confidence intervals ----------
    print("\n2) 95% confidence intervals (Wilson)")
    for label, k, n in [("FaceNet on the 9 people, 99 test photos, all right", 99, 99),
                        ("eigenfaces MLP on the 9 people, 65 of 99 right", 65, 99),
                        ("62 new LFW people, 99.8% of 2713 right (about 2708)", 2708, 2713)]:
        lo, hi = wilson(k, n)
        print("   %-55s %.1f%% to %.1f%%" % (label, lo*100, hi*100))

    # ---------- 3. how many photos does a person need? ----------
    print("\n3) accuracy against the number of photos enrolled per person (10 random draws each)")
    ks = [1, 2, 3, 5, 10]
    acc_lfw = []; acc_9 = []
    for k in ks:
        a1 = []; a2 = []
        for seed in range(10):
            r = np.random.RandomState(seed)
            for emb, y, n_p, out in [(lfw_emb, lfw_y, n_lfw, a1), (emb9, y9, 9, a2)]:
                gal = []; probe = []
                for p in range(n_p):
                    idx = r.permutation(np.where(y == p)[0])
                    gal += list(idx[:k]); probe += list(idx[k:])
                gal = np.array(gal); probe = np.array(probe)
                pred = y[gal][dist(emb[probe], emb[gal]).argmin(1)]
                out.append(np.mean(pred == y[probe]))
        acc_lfw.append(a1); acc_9.append(a2)
        print("   %2d photo(s): LFW 62 people %5.1f%% +/- %.1f   |   the 9 actors %5.1f%% +/- %.1f" % (k, np.mean(a1)*100, np.std(a1)*100, np.mean(a2)*100, np.std(a2)*100))

    # ---------- 4. ROC ----------
    print("\n4) known people vs strangers (half of each person's photos is the database)")
    gal, probe = half_split(42)
    G = emb9[gal]; Gy = y9[gal]; P = emb9[probe]; Py = y9[probe]
    D = dist(P, G); d_known = D.min(1); right = Gy[D.argmin(1)] == Py
    d_lfw = dist(lfw_emb, G).min(1)
    d_look = []
    for q in range(9):
        d_look += list(dist(P[Py == q], G[Gy != q]).min(1))
    d_look = np.array(d_look)
    thrs = np.linspace(0, 1.6, 801)
    tpr = np.array([np.mean((d_known < t) & right) for t in thrs])
    plt.figure(figsize=(6.5, 4.2), facecolor="#fcfcfb")
    for d_s, name, col in [(d_lfw, "LFW strangers", aqua), (d_look, "look-alike strangers", orange)]:
        fpr = np.array([np.mean(d_s < t) for t in thrs])
        auc = np.trapezoid(tpr, fpr)
        eer_i = np.argmin(np.abs(fpr - (1 - tpr)))
        far1 = tpr[fpr <= 0.01].max()
        far01 = tpr[fpr <= 0.001].max() if np.any(fpr <= 0.001) else float("nan")
        print("   vs %-22s AUC %.4f | equal error rate %.1f%% | matched at 1%% false accepts: %.1f%% | at 0.1%%: %.1f%%" % (name, auc, (fpr[eer_i] + 1 - tpr[eer_i])/2*100, far1*100, far01*100))
        plt.plot(np.maximum(fpr, 1e-4), tpr, color=col, linewidth=2, label="%s (AUC %.3f)" % (name, auc))
    plt.xscale("log"); plt.xlabel("false accept rate (strangers accepted)"); plt.ylabel("known people matched right")
    plt.ylim(0, 1.02); plt.grid(color="#e4e3df"); plt.legend(loc="lower right"); plt.title("ROC: known people vs strangers", loc="left", fontweight="bold")
    plt.tight_layout(); plt.savefig("images/roc.png", dpi=130, facecolor="#fcfcfb"); plt.close()

    # ---------- 5. how many people in the database ----------
    print("\n5) accuracy against the number of people in the database (LFW, 5 photos each, 10 random draws)")
    sizes = [5, 10, 20, 40, 62]; acc_size = []
    for n in sizes:
        a = []
        for seed in range(10):
            r = np.random.RandomState(seed)
            chosen_p = r.permutation(n_lfw)[:n]
            gal = []; probe = []
            for p in chosen_p:
                idx = r.permutation(np.where(lfw_y == p)[0])
                gal += list(idx[:5]); probe += list(idx[5:])
            gal = np.array(gal); probe = np.array(probe)
            pred = lfw_y[gal][dist(lfw_emb[probe], lfw_emb[gal]).argmin(1)]
            a.append(np.mean(pred == lfw_y[probe]))
        acc_size.append(a)
        print("   %2d people: %5.2f%% +/- %.2f" % (n, np.mean(a)*100, np.std(a)*100))

    # plot for 3 and 5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4), facecolor="#fcfcfb")
    ax1.errorbar(ks, [np.mean(a)*100 for a in acc_lfw], [np.std(a)*100 for a in acc_lfw], color=blue, marker="o", linewidth=2, capsize=3, label="62 LFW people")
    ax1.errorbar(ks, [np.mean(a)*100 for a in acc_9], [np.std(a)*100 for a in acc_9], color=orange, marker="o", linewidth=2, capsize=3, label="the 9 actors")
    ax1.set_xlabel("photos per person in the database"); ax1.set_ylabel("people identified right (%)"); ax1.set_ylim(80, 101)
    ax1.set_title("More photos per person", loc="left", fontweight="bold"); ax1.legend(loc="lower right")
    ax2.errorbar(sizes, [np.mean(a)*100 for a in acc_size], [np.std(a)*100 for a in acc_size], color=blue, marker="o", linewidth=2, capsize=3)
    ax2.set_xlabel("people in the database (5 photos each)"); ax2.set_ylabel("people identified right (%)"); ax2.set_ylim(90, 100.5)
    ax2.set_title("More people in the database", loc="left", fontweight="bold")
    for ax in (ax1, ax2):
        ax.grid(color="#e4e3df"); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig("images/enrollment.png", dpi=130, facecolor="#fcfcfb")
    print("\nsaved images/roc.png and images/enrollment.png")


# ======================================================================
if part == "robust":
    c = np.load("emb_cache.npz")
    emb9 = c["emb9"]
    gal, probe = half_split(42)
    G = emb9[gal]; Gy = y9[gal]
    print("%d photos in the database, %d test photos" % (len(gal), len(probe)))

    def rotate(img, angle):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    def small(img, size):
        h, w = img.shape[:2]
        return cv2.resize(cv2.resize(img, (size, size)), (w, h))
    def jpeg(img, q):
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    rng = np.random.RandomState(0)
    def noise(img, sigma):
        return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)

    tests = [("original photo", lambda im: im),
             ("mirrored", lambda im: cv2.flip(im, 1)),
             ("darker (40% brightness)", lambda im: cv2.convertScaleAbs(im, alpha=0.4)),
             ("brighter (160%)", lambda im: cv2.convertScaleAbs(im, alpha=1.6)),
             ("low contrast", lambda im: cv2.convertScaleAbs(im, alpha=0.5, beta=60)),
             ("blur (9x9)", lambda im: cv2.GaussianBlur(im, (9, 9), 0)),
             ("blur (21x21)", lambda im: cv2.GaussianBlur(im, (21, 21), 0)),
             ("rotated 15 degrees", lambda im: rotate(im, 15)),
             ("rotated 30 degrees", lambda im: rotate(im, 30)),
             ("low resolution (40 px)", lambda im: small(im, 40)),
             ("JPEG quality 10", lambda im: jpeg(im, 10)),
             ("noise (sigma 25)", lambda im: noise(im, 25))]
    imgs = [cv2.imread(paths[i]) for i in probe]
    names = []; right_at_08 = []; right_any = []; no_face = []
    for name, f in tests:
        r_08 = 0; r_any = 0; nf = 0
        for im, y in zip(imgs, y9[probe]):
            t = f(im)
            g = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
            if len(face_cascade.detectMultiScale(g, 1.1, 5)) == 0:
                nf += 1
            d = dist(get_embedding(t)[None], G)[0]
            i = d.argmin()
            if Gy[i] == y:
                r_any += 1
                if d[i] < 0.8:
                    r_08 += 1
        n = len(imgs)
        names.append(name); right_at_08.append(r_08/n*100); right_any.append(r_any/n*100); no_face.append(nf/n*100)
        print("   %-26s matched right at 0.8: %5.1f%% | nearest name right: %5.1f%% | no face found: %4.1f%%" % (name, r_08/n*100, r_any/n*100, nf/n*100))
    order = np.argsort(right_at_08)
    plt.figure(figsize=(7.5, 4.6), facecolor="#fcfcfb")
    plt.barh([names[i] for i in order], [right_at_08[i] for i in order], color=blue, height=0.6)
    for k, i in enumerate(order):
        plt.text(right_at_08[i] + 1, k, "%d%%" % round(right_at_08[i]), va="center", fontsize=9, color="#0b0b0b")
    plt.xlim(0, 112); plt.xlabel("known people matched to the right name at threshold 0.8 (%)")
    plt.title("Robustness: the same test photos after changes", loc="left", fontweight="bold")
    for s in ("top", "right"): plt.gca().spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig("images/robustness.png", dpi=130, facecolor="#fcfcfb")
    print("saved images/robustness.png")


# ======================================================================
if part == "speed":
    import torch
    print("computer:", platform.processor(), "| cpu threads for torch:", torch.get_num_threads(), "| no gpu used")
    canvas = np.full((480, 640, 3), 90, np.uint8)
    face = cv2.resize(cv2.imread(paths[0]), (300, 300))
    canvas[90:390, 170:470] = face
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    get_embedding(face, crop=False)   # warm up
    face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    t_det = []; t_emb = []
    for _ in range(30):
        t = time.perf_counter(); faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60)); t_det.append(time.perf_counter() - t)
    fx, fy, fw, fh = faces[0]
    for _ in range(30):
        t = time.perf_counter(); get_embedding(canvas[fy:fy+fh, fx:fx+fw], crop=False); t_emb.append(time.perf_counter() - t)
    t_det = np.array(t_det)*1000; t_emb = np.array(t_emb)*1000
    print("face detection on a 640x480 frame:  %.0f ms +/- %.0f (median %.0f)" % (t_det.mean(), t_det.std(), np.median(t_det)))
    print("FaceNet embedding of one face:      %.0f ms +/- %.0f (median %.0f)" % (t_emb.mean(), t_emb.std(), np.median(t_emb)))
    for n in [1, 2, 3]:
        proc = np.median(t_det) + n * np.median(t_emb)
        print("a processed frame with %d face(s):   %.0f ms, webcam mode checks every 5th frame, so on average %.0f ms per frame (about %.0f fps)" % (n, proc, proc/5, 1000/(proc/5)))
    for f in os.listdir(os.path.expanduser("~/.cache/torch/checkpoints")) if os.path.exists(os.path.expanduser("~/.cache/torch/checkpoints")) else []:
        print("model file %s: %.0f MB" % (f, os.path.getsize(os.path.join(os.path.expanduser("~/.cache/torch/checkpoints"), f)) / 1e6))
    c = np.load("emb_cache.npz")
    print("one embedding is %d numbers = %.1f KB, the 9 actors (394 photos) = %.0f KB" % (c["emb9"].shape[1], c["emb9"].shape[1]*4/1024, c["emb9"].nbytes/1024))


# ======================================================================
if part == "eigen":
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_score
    import warnings
    warnings.filterwarnings("ignore")

    x = []
    for p in paths:
        gray = cv2.cvtColor(crop_face(cv2.imread(p)), cv2.COLOR_BGR2GRAY)
        x.append(cv2.resize(gray, (300, 300)).flatten())
    x = np.array(x, dtype=np.float32)
    print("pixels:", x.shape)

    def model(n):
        return make_pipeline(PCA(n_components=n, svd_solver="randomized", whiten=True, random_state=42),
                             LinearDiscriminantAnalysis(),
                             MLPClassifier(random_state=1, hidden_layer_sizes=(10, 10), max_iter=1000))

    print("\nrepeated cross validation, 150 components (5 folds x 5 repeats)")
    scores = cross_val_score(model(150), x, y9, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42))
    rep = scores.reshape(5, 5).mean(1)
    print("   mean %.1f%%, spread between folds +/- %.1f, the 5 repeats gave %s" % (scores.mean()*100, scores.std()*100, ", ".join("%.1f%%" % (v*100) for v in rep)))

    print("\nnumber of PCA components (5-fold cross validation)")
    comps = [30, 50, 100, 150, 200]; m = []; s = []
    for n in comps:
        sc = cross_val_score(model(n), x, y9, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
        m.append(sc.mean()*100); s.append(sc.std()*100)
        print("   %3d components: %.1f%% +/- %.1f" % (n, m[-1], s[-1]))
    plt.figure(figsize=(6, 4), facecolor="#fcfcfb")
    plt.errorbar(comps, m, s, color=blue, marker="o", linewidth=2, capsize=3)
    plt.xlabel("number of PCA components (eigenfaces)"); plt.ylabel("cross validation accuracy (%)"); plt.ylim(40, 90)
    plt.grid(color="#e4e3df"); plt.title("Eigenfaces: number of components", loc="left", fontweight="bold")
    for sp in ("top", "right"): plt.gca().spines[sp].set_visible(False)
    plt.tight_layout(); plt.savefig("images/pca_components.png", dpi=130, facecolor="#fcfcfb")
    print("saved images/pca_components.png")


# ======================================================================
if part == "detector":
    # haar (opencv) against mtcnn for finding the face before FaceNet
    from embed import find_faces, get_embedding
    if os.path.exists("emb_cache.npz"):
        lfw_emb = np.load("emb_cache.npz")["lfw_emb"]
    else:
        from sklearn.datasets import fetch_lfw_people
        lfw = fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.0)
        imgs = (lfw.images * 255).astype(np.uint8) if lfw.images.max() <= 1.0 else lfw.images.astype(np.uint8)
        lfw_emb = np.array([get_embedding(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), crop=False) for im in imgs])
    dets = ["haar", "mtcnn"]

    def embed_found(img, det):
        # (was a face found, embedding), the whole image is used if no face is found
        faces = find_faces(img, det)
        if len(faces) == 0:
            return False, get_embedding(img, crop=False)
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return True, get_embedding(img[fy:fy+fh, fx:fx+fw], crop=False)

    # ---------- 1. the original photos ----------
    all_imgs = [cv2.imread(p) for p in paths]
    emb_all = {}
    print("1) the 394 original photos")
    for det in dets:
        t = time.perf_counter()
        res = [embed_found(im, det) for im in all_imgs]
        emb_all[det] = np.array([e for f, e in res])
        print("   %-6s face found in %5.1f%% of the photos (%.0f s for all)" % (det, np.mean([f for f, e in res])*100, time.perf_counter() - t))

    # ---------- 2. recognition with 20 random half splits ----------
    print("\n2) half of each person's photos is the database, threshold 0.8, 20 random splits")
    def metrics(E, seed):
        gal, probe = half_split(seed)
        G = E[gal]; Gy = y9[gal]; P = E[probe]; Py = y9[probe]
        D = dist(P, G); right = Gy[D.argmin(1)] == Py; dk = D.min(1)
        look = []
        for q in range(9):
            look += list(dist(P[Py == q], G[Gy != q]).min(1))
        return np.mean((dk < 0.8) & right), np.mean(right), np.mean(np.array(look) < 0.8), np.mean(dist(lfw_emb, G).min(1) < 0.8)
    for det in dets:
        m = np.array([metrics(emb_all[det], s) for s in range(20)])
        print("   %-6s known matched right %5.1f%% +/- %.1f | closest name right %5.1f%% | look-alike strangers accepted %4.1f%% +/- %.1f | LFW strangers accepted %4.1f%%" % (
            det, m[:, 0].mean()*100, m[:, 0].std()*100, m[:, 1].mean()*100, m[:, 2].mean()*100, m[:, 2].std()*100, m[:, 3].mean()*100))

    # ---------- 3. turned faces and faces in a bigger picture ----------
    gal, probe = half_split(42)
    Gy = y9[gal]; Py = y9[probe]
    probe_imgs = [all_imgs[i] for i in probe]
    def rotate(img, angle):
        h, w = img.shape[:2]
        return cv2.warpAffine(img, cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0), (w, h), borderMode=cv2.BORDER_REPLICATE)
    def in_frame(img, angle=0):
        # the face (150 px) in the middle of a 640x480 picture, like a webcam
        c = np.full((480, 640, 3), 90, np.uint8)
        f = rotate(cv2.resize(img, (150, 150)), angle)
        c[165:315, 245:395] = f
        return c
    tests = [("original photo", lambda im: im),
             ("rotated 15 degrees", lambda im: rotate(im, 15)),
             ("rotated 30 degrees", lambda im: rotate(im, 30)),
             ("rotated 45 degrees", lambda im: rotate(im, 45)),
             ("darker (40% brightness)", lambda im: cv2.convertScaleAbs(im, alpha=0.4)),
             ("blur (9x9)", lambda im: cv2.GaussianBlur(im, (9, 9), 0)),
             ("small face in a 640x480 picture", lambda im: in_frame(im)),
             ("small face, tilted 25 degrees", lambda im: in_frame(im, 25))]
    print("\n3) same test photos (198) changed, database = the other half, threshold 0.8")
    rows = {det: [] for det in dets}
    for name, f in tests:
        line = "   %-32s" % name
        for det in dets:
            G = emb_all[det][gal]
            found = 0; r08 = 0; near = 0
            for im, y in zip(probe_imgs, Py):
                ok, e = embed_found(f(im), det)
                found += ok
                d = dist(e[None], G)[0]; i = d.argmin()
                if Gy[i] == y:
                    near += 1
                    if d[i] < 0.8:
                        r08 += 1
            n = len(probe_imgs)
            rows[det].append((name, found/n*100, r08/n*100, near/n*100))
            line += " | %-5s found %5.1f%%, right at 0.8 %5.1f%%, closest right %5.1f%%" % (det, found/n*100, r08/n*100, near/n*100)
        print(line)

    # ---------- 4. speed ----------
    canvas = in_frame(all_imgs[0])
    print("\n4) face detection time on a 640x480 picture (median of 20, after warming up)")
    for det in dets:
        find_faces(canvas, det)
        ts = []
        for _ in range(20):
            t = time.perf_counter(); find_faces(canvas, det); ts.append((time.perf_counter() - t) * 1000)
        print("   %-6s %.0f ms (spread %.0f)" % (det, np.median(ts), np.std(ts)))

    # ---------- plot ----------
    names = [r[0] for r in rows["haar"]]
    y = np.arange(len(names))
    plt.figure(figsize=(8, 4.8), facecolor="#fcfcfb")
    plt.barh(y - 0.2, [r[2] for r in rows["haar"]], height=0.38, color=blue, label="Haar (OpenCV)")
    plt.barh(y + 0.2, [r[2] for r in rows["mtcnn"]], height=0.38, color=orange, label="MTCNN")
    plt.yticks(y, names); plt.gca().invert_yaxis()
    plt.xlim(0, 105); plt.xlabel("known people matched to the right name at threshold 0.8 (%)")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    plt.title("Face detector: Haar against MTCNN", loc="left", fontweight="bold")
    for s in ("top", "right"): plt.gca().spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig("images/detector.png", dpi=130, facecolor="#fcfcfb")
    print("saved images/detector.png")


# ======================================================================
if part == "added":
    # the people that were added later with the webcam or the app (everyone who is not one of the 9 actors)
    from matching import load_db
    emb, names, thr, det = load_db()
    emb = np.array(emb); names = np.array(names)
    added = [n for n in sorted(set(names)) if n not in people]
    print("detector saved in the database:", det, "| threshold:", thr, "| people added later:", len(added))

    spread = []
    for a in people:
        E = emb[names == a]
        spread.append(dist(E, E)[np.triu_indices(len(E), 1)].mean())
    print("for comparison: two dataset photos of the same actor are on average %.2f apart" % np.mean(spread))

    for a in added:
        idx = np.where(names == a)[0]
        E = emb[idx]
        own = dist(E, E)[np.triu_indices(len(E), 1)]
        actors_emb = emb[np.isin(names, people)]
        others_emb = emb[(names != a) & ~np.isin(names, people)]
        line = "%s: %d captures | distance between its own captures: average %.2f, largest %.2f | closest actor: %.2f" % (a, len(E), own.mean(), own.max(), dist(E, actors_emb).min())
        if len(others_emb) > 0:
            line += " | closest other added person: %.2f" % dist(E, others_emb).min()
        print(line)
        # leave one capture out: is that capture still matched to the right person with the other captures?
        ok = 0
        for i in idx:
            keep = np.ones(len(names), bool); keep[i] = False
            d = dist(emb[i][None], emb[keep])[0]; j = d.argmin()
            ok += (names[keep][j] == a) and (d[j] < thr)
        print("   leave one capture out: %d of %d matched to the right person under the threshold" % (ok, len(idx)))
