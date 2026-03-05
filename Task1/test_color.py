import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sys

# =========================
# 1️⃣ Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 2️⃣ Image Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# =========================
# 3️⃣ Load Model
# =========================
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("model/color_model.pth", map_location=device))
model = model.to(device)
model.eval()

class_names = ['blue_car', 'other_car']

# =========================
# 4️⃣ Load Image
# =========================
image_path = input("Enter image path: ")

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# =========================
# 5️⃣ Predict
# =========================
with torch.no_grad():
    outputs = model(image)
    _, predicted = torch.max(outputs, 1)

prediction = class_names[predicted.item()]

print("Prediction:", prediction)