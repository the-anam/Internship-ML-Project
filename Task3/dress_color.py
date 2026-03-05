import cv2
import numpy as np

def detect_dress_color(image_path):

    image = cv2.imread(image_path)
    if image is None:
        return "Unknown"

    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Crop lower half (approx clothing region)
    height, width, _ = image.shape
    clothing_region = hsv[int(height*0.5):height, :]

    # Compute average color
    avg_color = np.mean(clothing_region.reshape(-1, 3), axis=0)
    hue = avg_color[0]

    # Color ranges
    if hue < 10 or hue > 170:
        return "Red"
    elif 10 <= hue < 25:
        return "Yellow"
    elif 25 <= hue < 85:
        return "Green"
    elif 85 <= hue < 130:
        return "Blue"
    elif 130 <= hue < 170:
        return "Purple"
    else:
        return "Other"