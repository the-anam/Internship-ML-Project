import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
import datetime
import os

# =========================
# Time Restriction
# =========================
def check_time():
    current_hour = datetime.datetime.now().hour
    return 18 <= current_hour < 22

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Load Model (Safe Path)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "sign_model.pth")

class_names = ['A', 'B', 'C', 'D', 'E', 'H', 'L', 'O', 'T', 'Y']

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# =========================
# GUI Class
# =========================
class SignLanguageApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Sign Language Detection System")
        self.root.geometry("1000x750")
        self.root.configure(bg="#1e1e2f")

        self.word = ""

        # Title
        title = tk.Label(
            root,
            text="🤟 Sign Language Detection System",
            font=("Helvetica", 22, "bold"),
            bg="#1e1e2f",
            fg="white"
        )
        title.pack(pady=20)

        subtitle = tk.Label(
            root,
            text="Operational Time: 6 PM – 10 PM",
            font=("Helvetica", 12),
            bg="#1e1e2f",
            fg="#bbbbbb"
        )
        subtitle.pack()

        # Image Frame
        self.image_frame = tk.Frame(root, bg="#2b2b3c", width=500, height=500)
        self.image_frame.pack(pady=30)

        self.image_label = tk.Label(self.image_frame, bg="#2b2b3c")
        self.image_label.pack()

        # Result Card
        self.result_frame = tk.Frame(root, bg="#2b2b3c", padx=20, pady=20)
        self.result_frame.pack(pady=20, fill="x", padx=150)

        self.result_label = tk.Label(
            self.result_frame,
            text="Upload image or start camera to detect letters",
            font=("Helvetica", 16),
            bg="#2b2b3c",
            fg="white"
        )
        self.result_label.pack()

        # Buttons
        button_frame = tk.Frame(root, bg="#1e1e2f")
        button_frame.pack(pady=25)

        self.upload_btn = tk.Button(
            button_frame,
            text="Upload Image",
            command=self.upload_image,
            font=("Helvetica", 14, "bold"),
            bg="#4e73df",
            fg="white",
            width=18,
            height=2,
            bd=0,
            cursor="hand2"
        )
        self.upload_btn.grid(row=0, column=0, padx=15)

        self.camera_btn = tk.Button(
            button_frame,
            text="Start Camera",
            command=self.start_camera,
            font=("Helvetica", 14, "bold"),
            bg="#f6c23e",
            fg="black",
            width=18,
            height=2,
            bd=0,
            cursor="hand2"
        )
        self.camera_btn.grid(row=0, column=1, padx=15)

        self.clear_btn = tk.Button(
            button_frame,
            text="Clear Word",
            command=self.clear_word,
            font=("Helvetica", 14, "bold"),
            bg="#e74a3b",
            fg="white",
            width=18,
            height=2,
            bd=0,
            cursor="hand2"
        )
        self.clear_btn.grid(row=0, column=2, padx=15)

        footer = tk.Label(
            root,
            text="Internship AI Project - Task 2",
            font=("Helvetica", 10),
            bg="#1e1e2f",
            fg="#777777"
        )
        footer.pack(side="bottom", pady=10)

    # =========================
    # Upload Image
    # =========================
    def upload_image(self):
        if not check_time():
            messagebox.showerror("Time Restriction", "System works only from 6 PM to 10 PM.")
            return

        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
        )

        if file_path:
            try:
                image = Image.open(file_path).convert("RGB")
                img_tensor = transform(image).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(img_tensor)
                    _, predicted = torch.max(outputs, 1)

                prediction = class_names[predicted.item()]
                self.word += prediction

                self.result_label.config(
                    text=f"Detected Letter: {prediction}\nCurrent Word: {self.word}"
                )

                image = image.resize((450, 450))
                imgtk = ImageTk.PhotoImage(image)
                self.image_label.config(image=imgtk)
                self.image_label.image = imgtk

            except Exception as e:
                messagebox.showerror("Error", f"Prediction failed:\n{e}")

    # =========================
    # Camera Mode
    # =========================
    def start_camera(self):
        if not check_time():
            messagebox.showerror("Time Restriction", "System works only from 6 PM to 10 PM.")
            return

        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)

            img_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(img_tensor)
                _, predicted = torch.max(outputs, 1)

            prediction = class_names[predicted.item()]

            cv2.putText(frame, f"Letter: {prediction}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

            cv2.imshow("Real-Time Sign Detection (Press Q to Capture)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.word += prediction
                break

        cap.release()
        cv2.destroyAllWindows()

        self.result_label.config(text=f"Current Word: {self.word}")

    # =========================
    # Clear Word
    # =========================
    def clear_word(self):
        self.word = ""
        self.result_label.config(text="Word Cleared")


# =========================
# Run App
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = SignLanguageApp(root)
    root.mainloop()