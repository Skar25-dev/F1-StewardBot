import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torchvision import models, transforms, datasets
from pathlib import Path
import numpy as np

# =========================
# CONFIG
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = Path("resultados")
OUTPUT_DIR.mkdir(exist_ok=True)

data_dir = Path(__file__).resolve().parent / "accidentes"

# =========================
# 1. TRANSFORM (igual que entrenamiento)
# =========================
data_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =========================
# 2. DATASET (IMPORTANTE: mismo que entrenamiento)
# =========================
dataset = datasets.ImageFolder(root=data_dir, transform=data_transform)
loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

# =========================
# 3. RECONSTRUIR MODELO (CLAVE)
# =========================
model = models.resnet152(weights=None)  # igual arquitectura

num_ftrs = model.fc.in_features
model.fc = torch.nn.Linear(num_ftrs, 2)

model.load_state_dict(torch.load("StewardBot.pth", map_location=device))
model = model.to(device)
model.eval()

# =========================
# 4. PREDICCIONES
# =========================
y_true = []
y_pred = []

with torch.no_grad():
    for inputs, labels in loader:
        inputs = inputs.to(device)

        outputs = model(inputs)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        y_pred.extend(preds)
        y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# =========================
# 5. MATRIZ DE CONFUSIÓN
# =========================
cm = confusion_matrix(y_true, y_pred)

plt.figure()
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=dataset.classes)
disp.plot(cmap="Blues", values_format="d")

plt.title("Matriz de Confusión")
plt.savefig(OUTPUT_DIR / "matriz_confusion.png", dpi=300)
plt.close()

print("✔ Métricas generadas en /resultados")