"""Portable numeric checkpoint for CNN plus linear multiclass SVMs."""
import json
from pathlib import Path
import numpy as np
import torch
from experiment import build_model


class LinearSVM:
    def __init__(self, mean, scale, coefficients, intercepts, classes):
        self.mean = mean
        self.scale = scale
        self.coefficients = coefficients
        self.intercepts = intercepts
        self.classes = classes

    def predict(self, features):
        scaled = (features-self.mean)/self.scale
        scores = scaled @ self.coefficients.T + self.intercepts
        votes = np.zeros((len(features),len(self.classes)),dtype=int)
        pair = 0
        for left in range(len(self.classes)):
            for right in range(left+1,len(self.classes)):
                positive = scores[:,pair] > 0
                votes[:,left] += positive
                votes[:,right] += ~positive
                pair += 1
        return self.classes[np.argmax(votes,axis=1)]


def save(payload, path):
    arrays = {'metadata':np.array(json.dumps(payload['metadata'])),
              'classes':np.array(payload['classes'])}
    for key,value in payload['model'].state_dict().items():
        arrays['weights/'+key] = value.detach().cpu().numpy()
    for method,pipeline in payload['classifiers'].items():
        scaler,svm = pipeline.steps[0][1],pipeline.steps[1][1]
        if len(svm.classes_) != 4 or svm.kernel != 'linear':
            raise ValueError('Portable format expects four classes and a linear SVM')
        for name,value in [('mean',scaler.mean_),('scale',scaler.scale_),
                           ('coef',svm.coef_),('intercept',svm.intercept_),('classes',svm.classes_)]:
            arrays[method+'/'+name] = value
    path = Path(path)
    with path.open('xb') as stream:
        np.savez_compressed(stream,**arrays)


def load(path):
    with np.load(path,allow_pickle=False) as data:
        classes = data['classes'].tolist()
        model = build_model(len(classes))
        model.load_state_dict({key[8:]:torch.from_numpy(data[key].copy()) for key in data.files if key.startswith('weights/')})
        model.eval()
        classifiers = {}
        for method in ('texture','cnn','fusion'):
            classifiers[method] = LinearSVM(*[data[method+'/'+k].copy() for k in ('mean','scale','coef','intercept','classes')])
        return dict(model=model,classifiers=classifiers,classes=classes,
                    metadata=json.loads(data['metadata'].item()))
