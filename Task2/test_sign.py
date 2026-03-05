import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import datetime
import os

# =========================
# 1️⃣ Time Restriction
# =========================
current_hour = datetime.datetime.now().hour

if not (18 <= current_hour < 22):
    print("Model only works from 6 PM to 10 PM.")
    exit()

# =========================
# 2️⃣ Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# 3️⃣ Load Model
# =========================
class_names = ['A', 'B', 'C', 'D', 'E', 'H', 'L', 'O', 'T', 'Y']

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

model.load_state_dict(torch.load("model/sign_model.pth", map_location=device))
model = model.to(device)
model.eval()

# =========================
# 4️⃣ Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# =========================
# 5️⃣ Load Image
# =========================
image_path = input("Enter image path: ")

if not os.path.exists(image_path):
    print("Invalid path.")
    exit()

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# =========================
# 6️⃣ Prediction
# =========================
with torch.no_grad():
    outputs = model(image)
    _, predicted = torch.max(outputs, 1)

prediction = class_names[predicted.item()]

print("Predicted Sign:", prediction)