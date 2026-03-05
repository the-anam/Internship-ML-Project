import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

from dress_color import detect_dress_color

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# Class Names
# =========================
nationality_classes = ['African', 'Indian', 'Other', 'UnitedStates']
emotion_classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
age_classes = ['0-18', '19-35', '36-60', '60+']

# =========================
# Model Architectures (Same as Training)
# =========================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes, img_size):
        super(SimpleCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * img_size * img_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# =========================
# Load Models
# =========================

nationality_model = SimpleCNN(len(nationality_classes), 16).to(device)
nationality_model.load_state_dict(torch.load("model/nationality_model.pth", map_location=device))
nationality_model.eval()

emotion_model = SimpleCNN(len(emotion_classes), 6).to(device)
emotion_model.load_state_dict(torch.load("model/emotion_model.pth", map_location=device))
emotion_model.eval()

age_model = SimpleCNN(len(age_classes), 16).to(device)
age_model.load_state_dict(torch.load("model/age_model.pth", map_location=device))
age_model.eval()

# =========================
# Transforms
# =========================
transform_128 = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

transform_48 = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor()
])

# =========================
# Prediction Function
# =========================
def predict(image_path):

    if not os.path.exists(image_path):
        print("Invalid image path.")
        return

    image = Image.open(image_path).convert("RGB")

    # Nationality
    img_nat = transform_128(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output_nat = nationality_model(img_nat)
        _, pred_nat = torch.max(output_nat, 1)
    nationality = nationality_classes[pred_nat.item()]

    # Emotion
    img_emo = transform_48(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output_emo = emotion_model(img_emo)
        _, pred_emo = torch.max(output_emo, 1)
    emotion = emotion_classes[pred_emo.item()]

    print("\n--- RESULT ---")
    print("Nationality:", nationality)
    print("Emotion:", emotion)

    # Conditional Logic
    if nationality == "Indian":
        # Age
        img_age = transform_128(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output_age = age_model(img_age)
            _, pred_age = torch.max(output_age, 1)
        age_group = age_classes[pred_age.item()]

        color = detect_dress_color(image_path)

        print("Age Group:", age_group)
        print("Dress Color:", color)

    elif nationality == "UnitedStates":
        img_age = transform_128(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output_age = age_model(img_age)
            _, pred_age = torch.max(output_age, 1)
        age_group = age_classes[pred_age.item()]

        print("Age Group:", age_group)

    elif nationality == "African":
        color = detect_dress_color(image_path)
        print("Dress Color:", color)

    elif nationality == "Other":
        pass


# =========================
# Run
# =========================
if __name__ == "__main__":
    image_path = input("Enter image path: ")
    predict(image_path)