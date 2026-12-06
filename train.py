"""
Trains a 3-class screen classifier (black / broken / content) with ResNet18.
Run prepare_data.py first.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DATA_DIR = Path("data/dataset")
EPOCHS = 10
BATCH_SIZE = 16

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Device: {device}")

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# Augmentation on train only: phone photos change a lot in angle, light and zoom
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize,
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize,
])


class WithPaths(datasets.ImageFolder):
    """ImageFolder that also returns the file path (to separate YOUR real photos)."""

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, label, self.samples[index][0]


train_data = WithPaths(DATA_DIR / "train", transform=train_transform)
val_data = WithPaths(DATA_DIR / "val", transform=val_transform)
classes = train_data.classes  # alphabetical: ['black', 'broken', 'content']
print(f"Classes: {classes}")
Path("classes.json").write_text(json.dumps(classes))

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

# Class weights: classes with fewer images count more in the loss
counts = torch.bincount(torch.tensor(train_data.targets), minlength=len(classes)).float()
class_weight = (counts.sum() / (len(classes) * counts)).to(device)
print(f"Train images per class: {dict(zip(classes, counts.int().tolist()))}")

# Pretrained ResNet18: freeze everything except the last block (layer4) and the new head
model = models.resnet18(weights="IMAGENET1K_V1")
for param in model.parameters():
    param.requires_grad = False
for param in model.layer4.parameters():
    param.requires_grad = True
model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss(weight=class_weight)
optimizer = optim.Adam([
    {"params": model.layer4.parameters(), "lr": 1e-4},
    {"params": model.fc.parameters(), "lr": 1e-3},
])


def evaluate():
    model.eval()
    correct = total = real_correct = real_total = 0
    confusion = torch.zeros(len(classes), len(classes), dtype=torch.int)
    with torch.no_grad():
        for images, labels, paths in val_loader:
            preds = model(images.to(device)).argmax(1).cpu()
            for label, pred, path in zip(labels, preds, paths):
                confusion[label, pred] += 1
                correct += int(label == pred)
                total += 1
                if Path(path).name.startswith("real_"):
                    real_correct += int(label == pred)
                    real_total += 1
    return correct / total, (real_correct / real_total if real_total else None), confusion


best_score = -1.0
for epoch in range(EPOCHS):
    model.train()
    # Frozen layers must keep their pretrained BatchNorm statistics: with tiny batches
    # they drift and make accuracy jump around from epoch to epoch
    for frozen in (model.bn1, model.layer1, model.layer2, model.layer3):
        frozen.eval()
    running_loss = 0.0
    for images, labels, _ in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    acc, real_acc, confusion = evaluate()
    real_text = f"{real_acc:.1%}" if real_acc is not None else "n/a (no real photos yet)"
    print(f"Epoch {epoch + 1}/{EPOCHS} - loss {running_loss / len(train_loader):.4f} "
          f"- val acc {acc:.1%} - YOUR photos acc {real_text}")

    # keep the best model (prefer accuracy on your real photos when you have them)
    score = real_acc if real_acc is not None else acc
    if score >= best_score:
        best_score = score
        torch.save(model.state_dict(), "model.pth")
        best_confusion = confusion

print("\nBest model saved to model.pth")
print("Confusion matrix (rows = true class, columns = predicted):")
print(f"          {classes}")
for name, row in zip(classes, best_confusion.tolist()):
    print(f"{name:8}  {row}")
