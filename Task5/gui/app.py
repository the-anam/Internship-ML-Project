import tkinter as tk
from tkinter import filedialog, messagebox
import os
import sys

# Allow import from parent folder
sys.path.append(os.path.abspath(".."))

from inference import predict

# ----------------------------
# Main Window
# ----------------------------
root = tk.Tk()
root.title("Voice Age & Emotion Detection System")
root.geometry("600x450")
root.configure(bg="#1e1e2f")

# ----------------------------
# Title
# ----------------------------
title = tk.Label(
    root,
    text="🎙 Voice Age & Emotion Detection",
    font=("Arial", 18, "bold"),
    bg="#1e1e2f",
    fg="white"
)
title.pack(pady=20)

# ----------------------------
# Result Box
# ----------------------------
result_text = tk.Text(
    root,
    height=10,
    width=60,
    font=("Consolas", 12),
    bg="#2b2b3c",
    fg="white",
    bd=0
)
result_text.pack(pady=20)

# ----------------------------
# Upload Function
# ----------------------------
def upload_audio():
    file_path = filedialog.askopenfilename(
        filetypes=[("WAV files", "*.wav")]
    )

    if file_path:
        result = predict(file_path)
        result_text.delete(1.0, tk.END)
        result_text.insert(tk.END, result)

# ----------------------------
# Upload Button
# ----------------------------
upload_btn = tk.Button(
    root,
    text="Upload Voice (.wav)",
    command=upload_audio,
    font=("Arial", 12, "bold"),
    bg="#4e73df",
    fg="white",
    padx=10,
    pady=5
)
upload_btn.pack(pady=10)

# ----------------------------
# Run
# ----------------------------
root.mainloop()