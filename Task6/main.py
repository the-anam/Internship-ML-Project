import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
from datetime import datetime

# =========================
# Paths
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

AGE_MODEL_PATH = os.path.join(BASE_DIR, "..", "Task3", "model", "age_model.pth")
GENDER_MODEL_PATH = os.path.join(BASE_DIR, "..", "Task4", "model", "gender_model.pth")

LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "visit_log.csv")

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# Classes
# =========================
age_classes = ['0-18', '19-35', '36-60', '60+']
gender_classes = ['Female', 'Male']

# =========================
# CNN Architecture
# =========================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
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
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# =========================
# Load Models
# =========================
age_model = SimpleCNN(len(age_classes)).to(device)
age_model.load_state_dict(torch.load(AGE_MODEL_PATH, map_location=device))
age_model.eval()

gender_model = SimpleCNN(len(gender_classes)).to(device)
gender_model.load_state_dict(torch.load(GENDER_MODEL_PATH, map_location=device))
gender_model.eval()

# =========================
# Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# =========================
# Face Detector
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# Stability + Logging Control
# =========================
last_logged_time = None
senior_counter = 0  # counts consecutive 60+ frames

def log_visit(age_group, gender):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    data = {
        "Age_Group": age_group,
        "Gender": gender,
        "Time_of_Visit": timestamp
    }

    df = pd.DataFrame([data])

    if not os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, index=False)
    else:
        df.to_csv(LOG_FILE, mode='a', header=False, index=False)

# =========================
# Webcam Start
# =========================
cap = cv2.VideoCapture(0)
print("Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        try:
            face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
            face_tensor = transform(face_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                age_out = age_model(face_tensor)
                _, age_pred = torch.max(age_out, 1)

                gender_out = gender_model(face_tensor)
                _, gender_pred = torch.max(gender_out, 1)

            age_group = age_classes[age_pred.item()]
            gender = gender_classes[gender_pred.item()]

            label = f"{gender}, {age_group}"

            # =========================
            # Senior Stability Logic
            # =========================
            if age_group == "60+":
                senior_counter += 1
            else:
                senior_counter = 0

            # Only confirm senior after 5 consecutive frames
            if senior_counter >= 5:
                label += " (Senior Citizen)"

                current_time = datetime.now()

                if (
                    last_logged_time is None
                    or (current_time - last_logged_time).seconds > 10
                ):
                    log_visit(age_group, gender)
                    last_logged_time = current_time

            # Draw box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

        except:
            pass

    cv2.imshow("Senior Citizen Identification System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()