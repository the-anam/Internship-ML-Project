import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# =========================
# Load Dataset
# =========================


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "..", "dataset", "processed_voice_data.npz")

data = np.load(data_path)
X = data["X"]
gender = data["gender"]
age = data["age"]
emotion = data["emotion"]

print("Dataset Loaded:", X.shape)

# =========================
# Normalize Features
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_gender_train, y_gender_test = train_test_split(X, gender, test_size=0.2, random_state=42)
_, _, y_age_train, y_age_test = train_test_split(X, age, test_size=0.2, random_state=42)
_, _, y_emotion_train, y_emotion_test = train_test_split(X, emotion, test_size=0.2, random_state=42)

# Convert to torch
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_gender_train = torch.tensor(y_gender_train)
y_age_train = torch.tensor(y_age_train)
y_emotion_train = torch.tensor(y_emotion_train)

# =========================
# Simple Neural Network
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# Training Function
# =========================
def train_model(y_train, num_classes, model_name):

    model = VoiceModel(X.shape[1], num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    X_train_device = X_train.to(device)
    y_train_device = y_train.to(device)

    for epoch in range(20):

        outputs = model(X_train_device)
        loss = criterion(outputs, y_train_device)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch+1) % 5 == 0:
            print(f"{model_name} Epoch [{epoch+1}/20], Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), f"model/{model_name}.pth")
    print(f"{model_name} model saved.\n")


# =========================
# Create model folder
# =========================
os.makedirs("model", exist_ok=True)

# =========================
# Train All Models
# =========================
train_model(y_gender_train, 2, "gender_model")
train_model(y_age_train, 3, "age_model")
train_model(y_emotion_train, 8, "emotion_model")

print("All models trained successfully.")