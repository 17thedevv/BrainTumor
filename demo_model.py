"""Build a demo checkpoint from the recorded fold 0 training subset."""
import argparse
import hashlib
import json
from pathlib import Path
import checkpoint
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from experiment import load_manifest, representations, texture, METHODS


def train(manifest, results, output):
    if output.exists():
        raise FileExistsError(output)
    report = json.loads(results.read_text())
    x, groups, y, classes = load_manifest(manifest)
    if hashlib.sha256(x.tobytes()).hexdigest() != report['input_sha256']:
        raise ValueError('Input differs from the evaluated dataset')
    split = next(s for s in report['splits'] if s['fold'] == 0 and s['pct'] == 100)
    train_ids = np.flatnonzero(np.isin(groups, split['train_clusters']))
    test_ids = np.flatnonzero(np.isin(groups, split['test_clusters']))
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fixed = np.stack([texture(a) for a in x])
    model, pairs = representations(x, fixed, y, train_ids, test_ids,
                                  split['refit_seed'], report['epochs'], 'cpu', return_model=True)
    classifiers = {}
    for method, pair in zip(METHODS, pairs):
        row = next(r for r in report['folds'] if r['fold'] == 0 and r['pct'] == 100 and r['method'] == method)
        classifier = make_pipeline(StandardScaler(), SVC(C=row['C'], kernel='linear', class_weight='balanced'))
        classifier.fit(pair[0], y[train_ids])
        actual = confusion_matrix(y[test_ids], classifier.predict(pair[1])).tolist()
        if actual != row['confusion']:
            raise ValueError(f'{method}: checkpoint differs from recorded fold. Check versions and input.')
        classifiers[method] = classifier
    payload = dict(model=model.cpu(), classifiers=classifiers, classes=classes,
                   metadata=dict(fold=0, train_images=len(train_ids), held_out_images=len(test_ids),
                                 epochs=report['epochs'], versions=report['versions'],
                                 evaluation='duplicate clusters disjoint; patient identity unknown'))
    output.parent.mkdir(exist_ok=True, parents=True)
    checkpoint.save(payload, output)
    print(payload['metadata'])


def predict(payload, image):
    a = np.asarray(image.convert('L').resize((48, 48), resample=Image.Resampling.BILINEAR)).astype(float)
    if not np.isfinite(a).all() or np.ptp(a) == 0:
        raise ValueError('Ảnh không có biến thiên mức xám hợp lệ.')
    a = np.round(255 * (a-a.min()) / np.ptp(a)).astype('uint8')
    with torch.no_grad():
        payload['model'].eval()
        z = payload['model'][0](torch.from_numpy(a[None,None]).float()/255).numpy()
    handcrafted = texture(a)[None]
    features = (handcrafted, z, np.column_stack((handcrafted, z)))
    return {m:payload['classes'][int(payload['classifiers'][m].predict(v)[0])]
            for m,v in zip(METHODS,features)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--results', type=Path, default=Path('results/experiment.json'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/demo.npz'))
    args = parser.parse_args()
    train(args.manifest, args.results, args.out)
