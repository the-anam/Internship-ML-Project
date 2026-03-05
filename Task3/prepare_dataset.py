import os
import shutil
import random

# Paths
raw_dir = "dataset/raw"
train_dir = "dataset/train"
val_dir = "dataset/val"

# Create nationality folders
classes = ["Indian", "UnitedStates", "African", "Other"]

for cls in classes:
    os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

# Mapping UTKFace ethnicity to our nationality
def map_ethnicity(ethnicity):
    ethnicity = int(ethnicity)
    if ethnicity == 3:
        return "Indian"
    elif ethnicity == 1:
        return "African"
    elif ethnicity == 0:
        return "UnitedStates"
    else:
        return "Other"

# Collect images per class
data = {cls: [] for cls in classes}

for filename in os.listdir(raw_dir):
    if filename.endswith(".jpg"):
        try:
            parts = filename.split("_")
            age = parts[0]
            gender = parts[1]
            ethnicity = parts[2]

            nationality = map_ethnicity(ethnicity)
            data[nationality].append(filename)
        except:
            continue

# Split 80% train, 20% val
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

print("Dataset preparation complete.")