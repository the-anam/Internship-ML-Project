import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from collections import Counter

# =========================
# 1️⃣ Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# 2️⃣ Image Transformations
# =========================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

# =========================
# 3️⃣ Load Dataset
# =========================
train_data = datasets.ImageFolder("dataset/train", transform=transform)
val_data = datasets.ImageFolder("dataset/val", transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

print("Classes:", train_data.classes)

# =========================
# 4️⃣ Handle Class Imbalance
# =========================
targets = train_data.targets
class_counts_dict = Counter(targets)
class_counts = [class_counts_dict[i] for i in range(len(train_data.classes))]

total_samples = sum(class_counts)
class_weights = [total_samples / c for c in class_counts]
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

print("Class counts:", class_counts)

# =========================
# 5️⃣ Custom CNN Model
# =========================
class NationalityCNN(nn.Module):
    def __init__(self, num_classes):
        super(NationalityCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = NationalityCNN(len(train_data.classes)).to(device)

# =========================
# 6️⃣ Loss & Optimizer
# =========================
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# 7️⃣ Training Loop
# =========================
epochs = 10
best_acc = 0

for epoch in range(epochs):

    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # Validation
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
          f"Loss: {running_loss:.2f} "
          f"Val Accuracy: {accuracy:.2f}%")

    if accuracy > best_acc:
        best_acc = accuracy
        os.makedirs("model", exist_ok=True)
        torch.save(model.state_dict(), "model/nationality_model.pth")

print("Training Complete.")
print("Best Validation Accuracy:", best_acc)