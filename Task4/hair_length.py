import cv2
import numpy as np

def detect_hair_length(image_path):

    image = cv2.imread(image_path)
    if image is None:
        return "Unknown"

    height, width, _ = image.shape

    # Hair region = top 40% of image
    hair_region = image[0:int(height*0.4), :]

    # Lower face region = middle 40%
    face_region = image[int(height*0.4):int(height*0.8), :]

    # Convert to grayscale
    hair_gray = cv2.cvtColor(hair_region, cv2.COLOR_BGR2GRAY)
    face_gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)

    # Calculate average intensity
    hair_intensity = np.mean(hair_gray)
    face_intensity = np.mean(face_gray)

    # If hair region darker than face region → likely long hair
    if hair_intensity < face_intensity - 10:
        return "Long"
    else:
        return "Short"