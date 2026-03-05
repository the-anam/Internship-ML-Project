import torch
import torch.nn as nn
import librosa
import numpy as np
import os

# =========================
# Base Directory
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# Labels
# =========================
gender_labels = ["Male", "Female"]
age_labels = ["Young (18-40)", "Middle (41-60)", "Senior (60+)"]
emotion_labels = ["Neutral", "Calm", "Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]

# =========================
# Model Architecture
# =========================
class VoiceModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(VoiceModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# =========================
# Load Models
# =========================
input_size = 40

gender_model = VoiceModel(input_size, 2).to(device)
gender_model.load_state_dict(
    torch.load(os.path.join(BASE_DIR, "model", "gender_model.pth"), map_location=device)
)
gender_model.eval()

age_model = VoiceModel(input_size, 3).to(device)
age_model.load_state_dict(
    torch.load(os.path.join(BASE_DIR, "model", "age_model.pth"), map_location=device)
)
age_model.eval()

emotion_model = VoiceModel(input_size, 8).to(device)
emotion_model.load_state_dict(
    torch.load(os.path.join(BASE_DIR, "model", "emotion_model.pth"), map_location=device)
)
emotion_model.eval()

# =========================
# Feature Extraction
# =========================
def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc.T, axis=0)

    # Normalize same way as training (simple standardization)
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)

    return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).to(device)

# =========================
# Prediction Logic
# =========================
def predict(file_path):

    if not os.path.exists(file_path):
        return "Invalid file path."

    features = extract_features(file_path)

    # -------- Gender --------
    with torch.no_grad():
        gender_out = gender_model(features)
        _, gender_pred = torch.max(gender_out, 1)

    gender = gender_labels[gender_pred.item()]

    if gender == "Female":
        return "Upload male voice."

    # -------- Age --------
    with torch.no_grad():
        age_out = age_model(features)
        _, age_pred = torch.max(age_out, 1)

    age_group = age_labels[age_pred.item()]

    # -------- If Senior → Emotion --------
    if age_group == "Senior (60+)":

        with torch.no_grad():
            emotion_out = emotion_model(features)
            _, emotion_pred = torch.max(emotion_out, 1)

        emotion = emotion_labels[emotion_pred.item()]

        return (
            f"Gender: Male\n"
            f"Age Group: {age_group}\n"
            f"Status: Senior Citizen\n"
            f"Emotion: {emotion}"
        )

    else:
        return (
            f"Gender: Male\n"
            f"Age Group: {age_group}"
        )

# =========================
# CLI Mode
# =========================
if __name__ == "__main__":
    file_path = input("Enter voice file path (.wav): ")
    print("\n--- RESULT ---")
    print(predict(file_path))