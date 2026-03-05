import os
import shutil
import random

raw_dir = "dataset/raw"
train_dir = "dataset/gender/train"
val_dir = "dataset/gender/val"

classes = ["Male", "Female"]

# Create folders
for cls in classes:
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

data = {"Male": [], "Female": []}

for filename in os.listdir(raw_dir):
    if filename.endswith(".jpg"):
        try:
            parts = filename.split("_")
            gender = int(parts[1])

            if gender == 0:
                data["Male"].append(filename)
            elif gender == 1:
                data["Female"].append(filename)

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

print("Gender dataset prepared successfully.")