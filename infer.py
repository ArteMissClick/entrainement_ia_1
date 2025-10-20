from pathlib import Path
import torch
from torch import nn
from torchvision import datasets, transforms
from PIL import Image, ImageOps
import numpy as np

# ---------- 1) Réglages ----------
MODEL_PATH = Path("models/mnist_cnn.pt")

# ---------- 2) Redéfinir la même architecture ----------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ---------- 3) Chargement du modèle ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(MODEL_PATH, map_location=device)
model = SimpleCNN().to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

print(f"Modèle chargé (epoch {checkpoint['epoch']}, acc={checkpoint['acc']:.2%})")

# ---------- 4) Préparer une image ----------
def preprocess_image(img):
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    return transform(img).unsqueeze(0)  # shape (1,1,28,28)

# ---------- 5) Tester une image MNIST aléatoire ----------
def test_random_mnist():
    test_ds = datasets.MNIST(root="data", train=False, download=True)
    img, label = test_ds[0]  # tu peux changer l'index ici
    x = preprocess_image(img).to(device)
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()
    img.show()  # affiche l'image
    print(f"Vérité terrain : {label} | Prédiction : {pred}")

# ---------- 6) Tester une image personnelle ----------
def test_custom_image(path):
    img = Image.open(path)
    x = preprocess_image(img).to(device)
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()
    img.show()
    print(f"Prédiction pour '{path}': {pred}")

# ---------- 7) Exécution ----------
if __name__ == "__main__":
    # Test sur MNIST
    test_random_mnist()

    # Si tu veux tester une image personnelle :
    # test_custom_image("mon_image.png")
