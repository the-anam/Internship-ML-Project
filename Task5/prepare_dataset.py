import os
import librosa
import numpy as np

DATASET_PATH = "dataset/raw"
OUTPUT_FILE = "dataset/processed_voice_data.npz"

X = []
gender_labels = []
age_labels = []
emotion_labels = []

# Emotion mapping (RAVDESS code)
emotion_map = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fear",
    "07": "Disgust",
    "08": "Surprise"
}

print("Processing audio files...")

for actor_folder in os.listdir(DATASET_PATH):

    actor_path = os.path.join(DATASET_PATH, actor_folder)

    if not os.path.isdir(actor_path):
        continue

    actor_id = int(actor_folder.split("_")[1])

    # Gender (odd = male, even = female)
    if actor_id % 2 == 1:
        gender = 0  # Male
    else:
        gender = 1  # Female

    # Simulated Age Group
    if actor_id <= 8:
        age_group = 0  # Young
    elif actor_id <= 16:
        age_group = 1  # Middle
    else:
        age_group = 2  # Senior

    for file in os.listdir(actor_path):

        if file.endswith(".wav"):

            file_path = os.path.join(actor_path, file)

            # Emotion code
            emotion_code = file.split("-")[2]
            emotion_label = int(emotion_code) - 1  # 0-7

            try:
                audio, sr = librosa.load(file_path, duration=3)

                mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
                mfcc = np.mean(mfcc.T, axis=0)

                X.append(mfcc)
                gender_labels.append(gender)
                age_labels.append(age_group)
                emotion_labels.append(emotion_label)

            except Exception as e:
                print("Error processing:", file_path)

X = np.array(X)
gender_labels = np.array(gender_labels)
age_labels = np.array(age_labels)
emotion_labels = np.array(emotion_labels)

np.savez(
    OUTPUT_FILE,
    X=X,
    gender=gender_labels,
    age=age_labels,
    emotion=emotion_labels
)

print("\nDataset prepared successfully.")
print("Total samples:", len(X))