import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import os
import sys

# Import inference
sys.path.append(os.path.abspath(".."))
from inference import predict

# =========================
# WINDOW SETUP
# =========================
root = tk.Tk()
root.title("AI Long Hair Identification System")
root.geometry("600x750")
root.configure(bg="#1e1e1e")

# =========================
# TITLE
# =========================
title_label = tk.Label(
    root,
    text="Long Hair Identification AI",
    font=("Helvetica", 22, "bold"),
    fg="white",
    bg="#1e1e1e"
)
title_label.pack(pady=20)

subtitle = tk.Label(
    root,
    text="Age-based Gender Override System",
    font=("Helvetica", 12),
    fg="#aaaaaa",
    bg="#1e1e1e"
)
subtitle.pack()

# =========================
# IMAGE PREVIEW FRAME
# =========================
image_frame = tk.Frame(root, bg="#2b2b2b", width=400, height=400)
image_frame.pack(pady=30)

image_label = tk.Label(image_frame, bg="#2b2b2b")
image_label.pack()

# =========================
# RESULT CARD
# =========================
result_frame = tk.Frame(root, bg="#2b2b2b", padx=20, pady=20)
result_frame.pack(pady=20, fill="x", padx=40)

result_label = tk.Label(
    result_frame,
    text="Upload an image to begin",
    font=("Helvetica", 12),
    fg="white",
    bg="#2b2b2b",
    justify="left"
)
result_label.pack()

# =========================
# BUTTON STYLE
# =========================
def on_enter(e):
    upload_btn.config(bg="#00b894")

def on_leave(e):
    upload_btn.config(bg="#00cec9")

# =========================
# UPLOAD FUNCTION
# =========================
def upload_image():
    file_path = filedialog.askopenfilename()

    if file_path:
        img = Image.open(file_path)
        img = img.resize((350, 350))
        img_tk = ImageTk.PhotoImage(img)

        image_label.config(image=img_tk)
        image_label.image = img_tk

        result = predict(file_path)
        result_label.config(text=result)

# =========================
# BUTTON
# =========================
upload_btn = tk.Button(
    root,
    text="Upload Image",
    command=upload_image,
    font=("Helvetica", 14, "bold"),
    bg="#00cec9",
    fg="black",
    padx=20,
    pady=10,
    bd=0,
    activebackground="#00b894",
    cursor="hand2"
)
upload_btn.pack(pady=20)

upload_btn.bind("<Enter>", on_enter)
upload_btn.bind("<Leave>", on_leave)

# =========================
# FOOTER
# =========================
footer = tk.Label(
    root,
    text="Internship AI Project - Task 4",
    font=("Helvetica", 9),
    fg="#666666",
    bg="#1e1e1e"
)
footer.pack(side="bottom", pady=10)

root.mainloop()