import os
import pandas as pd
import numpy as np
from PIL import Image

csv_path = "dataset_emotion/raw/fer2013.csv"
output_train = "dataset_emotion/train"
output_val = "dataset_emotion/val"

# Emotion labels
emotion_map = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

# Create folders
for folder in [output_train, output_val]:
    for emotion in emotion_map.values():
        os.makedirs(os.path.join(folder, emotion), exist_ok=True)

# Read CSV
df = pd.read_csv(csv_path)

print("Total samples:", len(df))

for index, row in df.iterrows():
    emotion = emotion_map[row["emotion"]]
    pixels = np.array(row["pixels"].split(), dtype="uint8")
    pixels = pixels.reshape((48, 48))

    img = Image.fromarray(pixels)

    if row["Usage"] == "Training":
        save_path = os.path.join(output_train, emotion, f"{index}.png")
    else:
        save_path = os.path.join(output_val, emotion, f"{index}.png")

    img.save(save_path)

print("Emotion dataset prepared successfully.")