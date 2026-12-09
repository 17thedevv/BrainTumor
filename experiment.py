"""Duplicate-cluster-disjoint nested feature-fusion experiment."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import graycomatrix, graycoprops, hog
import torch
from torch import nn

METHODS = ("texture", "cnn", "fusion")
C_GRID = (0.1, 1.0, 10.0)


def load_manifest(path):
    images, groups, labels = [], [], []
    diagnoses, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group, label = (row[k].strip() for k in ("cluster_id", "label"))
            if group.lower() in {"", "na", "n/a", "nan", "none", "null", "unknown"} or not label:
                raise ValueError("Missing genuine cluster_id or label")
            if diagnoses.setdefault(group, label) != label:
                raise ValueError("Conflicting labels for cluster")
            with Image.open(path.parent / row["path"]) as im:
                if len(im.getbands()) != 1:
                    raise ValueError("Expected single-channel image")
                a = np.asarray(im.convert("F").resize((48, 48), Image.Resampling.BILINEAR))
            if not np.isfinite(a).all() or np.ptp(a) == 0:
                raise ValueError("Invalid or constant image")
            a = np.round(255 * (a - a.min()) / np.ptp(a)).astype("uint8")
            digest = hashlib.sha256(a.tobytes()).digest()
            if digest in seen:
                raise ValueError("Duplicate model input")
            seen.add(digest)
            images.append(a)
            groups.append(group)
            labels.append(label)
    classes, y = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Need at least two classes")
    return np.stack(images), np.array(groups), y, classes.tolist()


def texture(a):
    matrix = graycomatrix(a // 16, [1, 3], [0, np.pi/4, np.pi/2, 3*np.pi/4],
                          levels=16, symmetric=True, normed=True)
    glcm = [graycoprops(matrix, p).ravel() for p in ("contrast", "homogeneity", "energy", "correlation")]
    return np.concatenate([hog(a, pixels_per_cell=(8, 8), cells_per_block=(2, 2)), *glcm])


def build_model(class_count):
    encoder = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 3)),
                            nn.Flatten(), nn.Linear(144, 32), nn.ReLU())
    model = nn.Sequential(encoder, nn.Linear(32, class_count))
    return model


def representations(x, fixed, y, train, held, seed, epochs, device, return_model=False):
    torch.manual_seed(seed)
    model = build_model(len(np.unique(y[train]))).to(device)
    encoder = model[0]
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    rng = np.random.default_rng(seed)

    def batch(ids):
        return torch.from_numpy(x[ids, None]).to(device, dtype=torch.float32) / 255

    for _ in range(epochs):
        for ids in np.array_split(rng.permutation(train), math.ceil(len(train)/32)):
            opt.zero_grad()
            nn.functional.cross_entropy(model(batch(ids)), torch.from_numpy(y[ids]).long().to(device)).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        def features(ids):
            z = np.concatenate([encoder(batch(chunk)).cpu().numpy()
                                for chunk in np.array_split(ids, math.ceil(len(ids)/64))])
            return (fixed[ids], z, np.column_stack((fixed[ids], z)))
        pairs = list(zip(features(train), features(held)))
        return (model, pairs) if return_model else pairs


def predict(pair, target, c):
    model = make_pipeline(StandardScaler(), SVC(C=c, kernel="linear", class_weight="balanced"))
    return model.fit(pair[0], target).predict(pair[1])


def run(args):
    if args.epochs < 1 or args.folds < 2:
        raise ValueError("epochs >= 1 and folds >= 2 required")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x, groups, y, classes = load_manifest(args.manifest)
    fixed = np.stack([texture(a) for a in x])
    clusters, first = np.unique(groups, return_index=True)
    diagnosis = y[first]
    k = min(args.folds, min(Counter(diagnosis).values()))
    if k < 2:
        raise ValueError("Insufficient clusters for outer CV")
    rows, skips, audit = [], [], []

    def indices(p):
        return np.flatnonzero(np.isin(groups, clusters[p]))

    def counts(p):
        return {c: {"clusters": int(sum(diagnosis[p] == i)), "slices": int(sum(y[indices(p)] == i))}
                for i, c in enumerate(classes)}

    def checked_pair(left, right):
        if set(left) & set(right):
            raise AssertionError("Duplicate-cluster overlap")
        return indices(left), indices(right)

    outer = StratifiedKFold(k, shuffle=True, random_state=args.seed)
    for fold, (pool, test) in enumerate(outer.split(clusters, diagnosis)):
        rng = np.random.default_rng(args.seed + fold)
        orders = [rng.permutation(pool[diagnosis[pool] == c]) for c in range(len(classes))]
        prior = set()
        for pct in (25, 50, 100):
            sub = np.concatenate([order[:math.ceil(len(order)*pct/100)] for order in orders])
            if not prior.issubset(sub):
                raise AssertionError("Non-nested subsets")
            prior = set(sub)
            tr, te = checked_pair(sub, test)
            record = dict(fold=fold, pct=pct, train=counts(sub), test=counts(test),
                          train_clusters=clusters[sub].tolist(), test_clusters=clusters[test].tolist())
            audit.append(record)
            inner_k = min(3, min(Counter(diagnosis[sub]).values()))
            if inner_k < 2:
                skips.append([fold, pct, "fewer than two training clusters in a class"])
                continue
            seed = args.seed + 1000*fold + 5*pct
            scores = np.zeros((3, len(C_GRID)))
            inner = StratifiedKFold(inner_k, shuffle=True, random_state=seed)
            record["inner"] = []
            for i, (a, b) in enumerate(inner.split(sub, diagnosis[sub])):
                it, iv = checked_pair(sub[a], sub[b])
                record["inner"].append(dict(train=clusters[sub[a]].tolist(), validation=clusters[sub[b]].tolist(),
                                            seed=seed+i))
                pairs = representations(x, fixed, y, it, iv, seed+i, args.epochs, args.device)
                for m, pair in enumerate(pairs):
                    for j, c in enumerate(C_GRID):
                        scores[m, j] += f1_score(y[iv], predict(pair, y[it], c), average="macro")
            pairs = representations(x, fixed, y, tr, te, seed+10, args.epochs, args.device)
            record["refit_seed"] = seed+10
            for m, pair in enumerate(pairs):
                c = C_GRID[np.argmax(scores[m])]
                pred = predict(pair, y[tr], c)
                rows.append(dict(fold=fold, pct=pct, method=METHODS[m], C=c,
                                 macro_f1=f1_score(y[te], pred, average="macro"),
                                 recall=recall_score(y[te], pred, average=None).tolist(),
                                 confusion=confusion_matrix(y[te], pred).tolist()))
    summary = []
    for pct in (25, 50, 100):
        for method in METHODS:
            vals = [r["macro_f1"] for r in rows if r["pct"] == pct and r["method"] == method]
            if vals:
                summary.append(dict(pct=pct, method=method, folds=len(vals), mean=np.mean(vals),
                                    sd=np.std(vals, ddof=1) if len(vals)>1 else None))
    report = dict(seed=args.seed, epochs=args.epochs, device=args.device, outer_folds=k,
                  requested_folds=args.folds, classes=classes, counts=counts(np.arange(len(clusters))),
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  versions={p: version(p) for p in ("torch","Pillow","scikit-image","scikit-learn","numpy")},
                  python=platform.python_version(), splits=audit, skipped=skips, folds=rows, summary=summary)
    with args.out.open("x", encoding="utf8") as out:
        report["evaluation_unit"] = "image; duplicate clusters disjoint; patient identity unknown"
        json.dump(report, out, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    run(parser.parse_args())
