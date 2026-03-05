import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import transforms

from dress_color import detect_dress_color

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Class Names
# =========================
nationality_classes = ['African', 'Indian', 'Other', 'UnitedStates']
emotion_classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
age_classes = ['0-18', '19-35', '36-60', '60+']

# =========================
# CNN Architecture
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
        return self.classifier(self.features(x))

# =========================
# Safe Model Loading
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

nationality_model = SimpleCNN(len(nationality_classes), 16).to(device)
nationality_model.load_state_dict(
    torch.load(os.path.join(MODEL_DIR, "nationality_model.pth"), map_location=device)
)
nationality_model.eval()

emotion_model = SimpleCNN(len(emotion_classes), 6).to(device)
emotion_model.load_state_dict(
    torch.load(os.path.join(MODEL_DIR, "emotion_model.pth"), map_location=device)
)
emotion_model.eval()

age_model = SimpleCNN(len(age_classes), 16).to(device)
age_model.load_state_dict(
    torch.load(os.path.join(MODEL_DIR, "age_model.pth"), map_location=device)
)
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
# GUI App
# =========================
class App:

    def __init__(self, root):
        self.root = root
        self.root.title("🌍 Nationality Detection System")
        self.root.geometry("1100x800")
        self.root.configure(bg="#1e1e2f")

        # Title
        title = tk.Label(
            root,
            text="Nationality & Emotion Analysis System",
            font=("Helvetica", 22, "bold"),
            bg="#1e1e2f",
            fg="white"
        )
        title.pack(pady=20)

        # Image Frame
        self.image_frame = tk.Frame(root, bg="#2b2b3c", width=500, height=500)
        self.image_frame.pack(pady=20)

        self.image_label = tk.Label(self.image_frame, bg="#2b2b3c")
        self.image_label.pack()

        # Result Card
        self.result_frame = tk.Frame(root, bg="#2b2b3c", padx=20, pady=20)
        self.result_frame.pack(pady=20, fill="x", padx=150)

        self.result_label = tk.Label(
            self.result_frame,
            text="Upload an image to analyze",
            font=("Helvetica", 15),
            bg="#2b2b3c",
            fg="white",
            justify="left"
        )
        self.result_label.pack()

        # Upload Button
        upload_btn = tk.Button(
            root,
            text="Upload Image",
            command=self.upload_image,
            font=("Helvetica", 14, "bold"),
            bg="#4e73df",
            fg="white",
            width=20,
            height=2,
            bd=0,
            cursor="hand2"
        )
        upload_btn.pack(pady=20)

        footer = tk.Label(
            root,
            text="Internship AI Project - Task 3",
            font=("Helvetica", 10),
            bg="#1e1e2f",
            fg="#777777"
        )
        footer.pack(side="bottom", pady=10)

    # =========================
    # Upload Function
    # =========================
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
        )

        if not file_path:
            return

        try:
            image = Image.open(file_path).convert("RGB")

            # Preview
            display_image = image.resize((450, 450))
            imgtk = ImageTk.PhotoImage(display_image)
            self.image_label.config(image=imgtk)
            self.image_label.image = imgtk

            # Nationality
            img_nat = transform_128(image).unsqueeze(0).to(device)
            with torch.no_grad():
                out_nat = nationality_model(img_nat)
                _, pred_nat = torch.max(out_nat, 1)
            nationality = nationality_classes[pred_nat.item()]

            # Emotion
            img_emo = transform_48(image).unsqueeze(0).to(device)
            with torch.no_grad():
                out_emo = emotion_model(img_emo)
                _, pred_emo = torch.max(out_emo, 1)
            emotion = emotion_classes[pred_emo.item()]

            result_text = f"🌍 Nationality: {nationality}\n😊 Emotion: {emotion}\n"

            # Conditional Logic
            if nationality == "Indian":
                img_age = transform_128(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    out_age = age_model(img_age)
                    _, pred_age = torch.max(out_age, 1)
                age_group = age_classes[pred_age.item()]
                color = detect_dress_color(file_path)

                result_text += f"🎂 Age Group: {age_group}\n"
                result_text += f"👕 Dress Color: {color}"

            elif nationality == "UnitedStates":
                img_age = transform_128(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    out_age = age_model(img_age)
                    _, pred_age = torch.max(out_age, 1)
                age_group = age_classes[pred_age.item()]
                result_text += f"🎂 Age Group: {age_group}"

            elif nationality == "African":
                color = detect_dress_color(file_path)
                result_text += f"👕 Dress Color: {color}"

            self.result_label.config(text=result_text)

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{e}")


# =========================
# Run
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()