import os
import shutil
import random

# Path to dataset
train_dir = "dataset/train"
val_dir = "dataset/val"

# Create val directory if not exists
os.makedirs(val_dir, exist_ok=True)

split_ratio = 0.2  # 20%

for class_name in os.listdir(train_dir):

    class_path = os.path.join(train_dir, class_name)

    if os.path.isdir(class_path):

        images = os.listdir(class_path)
        random.shuffle(images)

        split_size = int(len(images) * split_ratio)

        val_class_path = os.path.join(val_dir, class_name)
        os.makedirs(val_class_path, exist_ok=True)

        for img in images[:split_size]:
            src = os.path.join(class_path, img)
            dst = os.path.join(val_class_path, img)
            shutil.move(src, dst)

        print(f"{class_name}: Moved {split_size} images to validation.")

print("Dataset split complete.")