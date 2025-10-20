from pathlib import Path
import torch
from torch import nn
from torchvision import datasets, transforms
from PIL import Image, ImageOps, ImageFilter, ImageChops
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

# --- Prétraitement robuste pour image perso ---
def preprocess_custom(path: str, debug_save=False):
    # 1) Lire en niveaux de gris
    img = Image.open(path).convert("L")

    # 2) Inversion auto si fond clair (noir sur blanc)
    mean_val = np.array(img).mean()
    if mean_val > 127:
        img = ImageOps.invert(img)

    # 3) Binarisation (Otsu approx simple)
    arr = np.array(img)
    thr = int(arr.mean())  # simple seuil global; suffisant ici
    arr = (arr > thr).astype(np.uint8) * 255  # chiffre blanc sur fond noir
    img = Image.fromarray(arr, mode="L")

    # 4) Recadrage au contenu non noir
    bbox = img.getbbox()
    if bbox is None:
        raise ValueError("Aucun chiffre détecté (image quasi vide).")
    img = img.crop(bbox)

    # 5) Redimensionner : côté max -> 20 px (comme MNIST)
    w, h = img.size
    if w > h:
        new_w, new_h = 20, max(1, int(round(20 * h / w)))
    else:
        new_h, new_w = 20, max(1, int(round(20 * w / h)))
    img = img.resize((new_w, new_h), Image.BILINEAR)

    # 6) Épaissir légèrement si trait trop fin
    img = img.filter(ImageFilter.MaxFilter(size=3))  # dilate le blanc

    # 7) Coller sur canevas 28x28 puis centrer par centre de masse
    canvas = Image.new("L", (28, 28), color=0)
    # position initiale au centre
    x0 = (28 - new_w) // 2
    y0 = (28 - new_h) // 2
    canvas.paste(img, (x0, y0))

    # Calcul du centre de masse et recentrage fin
    c_arr = np.array(canvas, dtype=np.float32)
    ys, xs = np.nonzero(c_arr > 0)
    if len(xs) > 0:
        cx = xs.mean()
        cy = ys.mean()
        shift_x = int(round(14 - cx))
        shift_y = int(round(14 - cy))
        canvas = ImageChops.offset(canvas, shift_x, shift_y)  # nécessite import
    # Normalisation MNIST
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    x = tfm(canvas).unsqueeze(0)

    if debug_save:
        canvas.save("debug_preprocessed.png")
    return x

def predict_tensor(x):
    x = x.to(device)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]
        pred = int(torch.argmax(prob).item())
        conf = float(prob[pred].item())
    return pred, conf

def test_custom_image(path: str):
    x = preprocess_custom(path)
    pred, conf = predict_tensor(x)
    print(f"Image '{path}' -> Prédiction: {pred} (confiance {conf:.2%})")

# ---------- 7) Exécution ----------
if __name__ == "__main__":
    # Test sur MNIST
    test_custom_image("numberr.png")

    # Si tu veux tester une image personnelle :
    # test_custom_image("mon_image.png")
