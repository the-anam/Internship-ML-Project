import torch
import torchvision
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
import numpy as np
import os
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Detection Model
detection_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
detection_model.to(device)
detection_model.eval()

# Load Color Model
color_model = models.resnet18(weights=None)
color_model.fc = nn.Linear(color_model.fc.in_features, 2)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "color_model.pth")

color_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

color_model.to(device)
color_model.eval()

class_names = ['blue_car', 'other_car']

detect_transform = transforms.Compose([
    transforms.ToTensor()
])

color_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def process_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = detect_transform(image).to(device)

    with torch.no_grad():
        outputs = detection_model([image_tensor])

    output = outputs[0]
    boxes = output['boxes']
    labels = output['labels']
    scores = output['scores']

    image_np = np.array(image)

    car_count = 0
    person_count = 0

    for i in range(len(boxes)):
        if scores[i] > 0.5:
            label = labels[i].item()
            box = boxes[i].cpu().numpy().astype(int)

            x1, y1, x2, y2 = box

            # Person
            if label == 1:
                person_count += 1
                cv2.rectangle(image_np, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Car
            if label == 3:
                car_count += 1

                car_crop = image.crop((x1, y1, x2, y2))
                car_tensor = color_transform(car_crop).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = color_model(car_tensor)
                    _, predicted = torch.max(outputs, 1)

                prediction = class_names[predicted.item()]

                if prediction == "blue_car":
                    color = (0, 0, 255)
                else:
                    color = (255, 0, 0)

                cv2.rectangle(image_np, (x1, y1), (x2, y2), color, 3)
                cv2.putText(image_np, prediction, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(image_np, f"Cars: {car_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.putText(image_np, f"People: {person_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    return image_np, car_count, person_count