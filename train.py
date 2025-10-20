from pathlib import Path
import random
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# ---------- 1) Réglages généraux ----------
SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LR = 1e-3
NUM_WORKERS = 0  # sous Windows, 0 est le plus robuste; essaie 2 si tout va bien
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
CKPT_PATH = MODEL_DIR / "mnist_cnn.pt"

# ---------- 2) Reproductibilité minimale ----------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ---------- 3) Choix du device (+ nom GPU si dispo) ----------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Device: CUDA -> {gpu_name}")
else:
    print("Device: CPU")

# ---------- 4) Dataset & DataLoader ----------
# Normalisation standard des pixels MNIST
transform = transforms.Compose([
    transforms.ToTensor(),                     # [0,1]
    transforms.Normalize((0.1307,), (0.3081,)) # centrage/réduction par stats MNIST
])

train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
val_ds   = datasets.MNIST(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type=="cuda"))
val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False, num_workers=NUM_WORKERS, pin_memory=(DEVICE.type=="cuda"))

# ---------- 5) Modèle : petit CNN adapté à 28x28 ----------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  # 28x28 -> 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                 # 28x28 -> 14x14
            nn.Conv2d(32, 64, 3, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.MaxPool2d(2)                  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)               # 10 classes (chiffres 0..9)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN().to(DEVICE)

# ---------- 6) Optimiseur, loss, AMP (accélération GPU) ----------
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type=="cuda"))  # active l'AMP uniquement sur GPU

# ---------- 7) Fonctions utilitaires ----------
@torch.no_grad()
def evaluate():
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in val_loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total

def train_one_epoch(epoch: int):
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for x, y in pbar:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        # Mixed Precision pour accélérer sur GPU et réduire la VRAM
        with torch.cuda.amp.autocast(enabled=(DEVICE.type=="cuda")):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

# ---------- 8) Boucle d'entraînement + sauvegarde du meilleur ----------
best_acc = 0.0
for epoch in range(1, EPOCHS + 1):
    train_one_epoch(epoch)
    val_loss, val_acc = evaluate()
    print(f"Validation - loss: {val_loss:.4f} | acc: {val_acc:.2%}")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "acc": best_acc,
            "epoch": epoch
        }, CKPT_PATH)
        print(f"Checkpoint sauvegardé -> {CKPT_PATH} (acc={best_acc:.2%})")

print(f"Terminé. Meilleure accuracy: {best_acc:.2%}")
