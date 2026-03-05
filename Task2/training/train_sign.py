import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from collections import Counter

# =========================
# 1️⃣ Device Configuration
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# 2️⃣ Image Transformations
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

# =========================
# 3️⃣ Load Dataset
# =========================
train_data = datasets.ImageFolder("dataset/train", transform=transform)
val_data = datasets.ImageFolder("dataset/val", transform=transform)

print("Classes:", train_data.classes)

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
val_loader = DataLoader(val_data, batch_size=8, shuffle=False)

# =========================
# 4️⃣ Fast Class Count
# =========================
targets = train_data.targets
class_counts_dict = Counter(targets)
class_counts = [class_counts_dict[i] for i in range(len(train_data.classes))]

print("Class counts:", class_counts)

total_samples = sum(class_counts)
class_weights = [total_samples / c for c in class_counts]
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

# =========================
# 5️⃣ Load Pretrained Model
# =========================
model = models.resnet18(weights="DEFAULT")

# Freeze feature layers
for param in model.parameters():
    param.requires_grad = False

# Modify final layer
model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))
model = model.to(device)

# =========================
# 6️⃣ Loss & Optimizer
# =========================
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# =========================
# 7️⃣ Training Loop
# =========================
epochs = 3
best_acc = 0

for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # =========================
    # Validation
    # =========================
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(f"Epoch [{epoch+1}/{epochs}] "
          f"Loss: {running_loss:.4f} "
          f"Val Accuracy: {accuracy:.2f}%")

    # Save best model
    if accuracy > best_acc:
        best_acc = accuracy
        os.makedirs("model", exist_ok=True)
        torch.save(model.state_dict(), "model/sign_model.pth")

print("Training Complete.")
print("Best Validation Accuracy:", best_acc)