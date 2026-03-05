import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
import sys

# Import backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from detection.detector import process_image


class TrafficApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Traffic Monitoring System")
        self.root.geometry("1200x800")
        self.root.configure(bg="#1e1e2f")

        # =========================
        # Title
        # =========================
        title = tk.Label(
            root,
            text="🚦 Car Color Detection & Traffic Monitoring System",
            font=("Helvetica", 22, "bold"),
            bg="#1e1e2f",
            fg="white"
        )
        title.pack(pady=20)

        subtitle = tk.Label(
            root,
            text="Blue cars highlighted in RED box | Other cars in BLUE box",
            font=("Helvetica", 12),
            bg="#1e1e2f",
            fg="#bbbbbb"
        )
        subtitle.pack()

        # =========================
        # Image Frame
        # =========================
        self.image_frame = tk.Frame(root, bg="#2b2b3c", width=950, height=550)
        self.image_frame.pack(pady=30)

        self.image_label = tk.Label(self.image_frame, bg="#2b2b3c")
        self.image_label.pack()

        # =========================
        # Info Card
        # =========================
        self.info_frame = tk.Frame(root, bg="#2b2b3c", padx=20, pady=20)
        self.info_frame.pack(pady=10, fill="x", padx=100)

        self.info_label = tk.Label(
            self.info_frame,
            text="Upload an image to begin detection",
            font=("Helvetica", 14),
            bg="#2b2b3c",
            fg="white"
        )
        self.info_label.pack()

        # =========================
        # Buttons
        # =========================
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

        self.save_btn = tk.Button(
            button_frame,
            text="Save Result",
            command=self.save_image,
            font=("Helvetica", 14, "bold"),
            bg="#1cc88a",
            fg="white",
            width=18,
            height=2,
            bd=0,
            cursor="hand2"
        )
        self.save_btn.grid(row=0, column=1, padx=15)

        # Footer
        footer = tk.Label(
            root,
            text="Internship AI Project - Task 1",
            font=("Helvetica", 10),
            bg="#1e1e2f",
            fg="#777777"
        )
        footer.pack(side="bottom", pady=10)

        self.processed_image = None

    # =========================
    # Upload Function
    # =========================
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
        )

        if file_path:
            try:
                processed_image, car_count, person_count = process_image(file_path)

                self.processed_image = processed_image

                processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(processed_image)
                img = img.resize((900, 520))
                imgtk = ImageTk.PhotoImage(image=img)

                self.image_label.config(image=imgtk)
                self.image_label.image = imgtk

                self.info_label.config(
                    text=f"🚗 Total Cars Detected: {car_count}     |     👥 Total People Detected: {person_count}"
                )

            except Exception as e:
                messagebox.showerror("Error", f"Processing failed:\n{e}")

    # =========================
    # Save Function
    # =========================
    def save_image(self):
        if self.processed_image is not None:
            save_path = filedialog.asksaveasfilename(
                defaultextension=".jpg",
                filetypes=[("JPEG Image", "*.jpg")]
            )
            if save_path:
                cv2.imwrite(save_path, self.processed_image)
                messagebox.showinfo("Saved", "Result saved successfully!")
        else:
            messagebox.showwarning("Warning", "No image to save!")


if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficApp(root)
    root.mainloop()