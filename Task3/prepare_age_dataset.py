import os
import shutil
import random

raw_dir = "dataset/raw"
train_dir = "dataset_age/train"
val_dir = "dataset_age/val"

classes = ["0-18", "19-35", "36-60", "60+"]

# Create folders
for cls in classes:
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

def map_age(age):
    age = int(age)
    if age <= 18:
        return "0-18"
    elif age <= 35:
        return "19-35"
    elif age <= 60:
        return "36-60"
    else:
        return "60+"

data = {cls: [] for cls in classes}

for filename in os.listdir(raw_dir):
    if filename.endswith(".jpg"):
        try:
            parts = filename.split("_")
            age = parts[0]
            age_group = map_age(age)
            data[age_group].append(filename)
        except:
            continue

# Split 80/20
for cls in classes:
    images = data[cls]
    random.shuffle(images)

    split_index = int(0.8 * len(images))
    train_images = images[:split_index]
    val_images = images[split_index:]

    for img in train_images:
        shutil.copy(
            os.path.join(raw_dir, img),
            os.path.join(train_dir, cls, img)
        )

    for img in val_images:
        shutil.copy(
            os.path.join(raw_dir, img),
            os.path.join(val_dir, cls, img)
        )

    print(f"{cls}: Train={len(train_images)}, Val={len(val_images)}")

print("Age dataset prepared successfully.")