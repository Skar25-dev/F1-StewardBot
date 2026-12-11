# evaluar.py — evaluación con validación cruzada agrupada por vídeo/incidente
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedKFold
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = Path(__file__).resolve().parent / "accidentes"

tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
dataset = datasets.ImageFolder(data_dir, transform=tf)


def grupo(ruta):
    """Agrupa los fotogramas que probablemente vienen del mismo incidente."""
    nombre = Path(ruta).stem
    m = re.match(r"(video\d+)_frame\d+", nombre)       # video10_frame12 -> video10
    if m:
        return m.group(1)
    m = re.match(r"frame_([a-z]+)_\d+", nombre)         # frame_monza_174 -> monza
    if m:
        return m.group(1)
    m = re.match(r"frame_(\d+)", nombre)                # frame_1550 -> bloque de 100
    if m:
        return "num_" + str(int(m.group(1)) // 100)
    return nombre


# 1. Características de ResNet-152 preentrenada (sin la capa final)
model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Identity()
model = model.to(device).eval()

feats = []
with torch.no_grad():
    for x, _ in DataLoader(dataset, batch_size=32, shuffle=False):
        feats.append(model(x.to(device)).cpu().numpy())
X = np.vstack(feats)
y = np.array(dataset.targets)
grupos = np.array([grupo(p) for p, _ in dataset.samples])
print(f"{len(y)} imágenes, {len(set(grupos))} grupos")
print(f"Acierto de la clase mayoritaria: {max(np.bincount(y)) / len(y):.3f}")


def validar(splits, titulo):
    accs, y_true, y_pred = [], [], []
    for tr, te in splits:
        clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        p = clf.predict(X[te])
        accs.append(float((p == y[te]).mean()))
        y_true.extend(y[te])
        y_pred.extend(p)
    print(f"\n=== {titulo} ===")
    print("acierto por pliegue:", [round(a, 3) for a in accs])
    print(f"acierto medio: {np.mean(accs):.3f}")
    return np.array(y_true), np.array(y_pred)


# 2. Con fuga: separación al azar de imágenes (como quien no agrupa)
azar = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
validar(azar.split(X, y), "AL AZAR (con fuga entre fotogramas parecidos)")

# 3. Sin fuga: los grupos nunca se reparten entre entrenamiento y prueba
agrupado = GroupKFold(n_splits=5)
yt, yp = validar(agrupado.split(X, y, grupos), "AGRUPADO por vídeo/incidente (sin fuga)")
print(classification_report(yt, yp, target_names=dataset.classes, digits=3))
print(confusion_matrix(yt, yp))