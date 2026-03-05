from dress_color import detect_dress_color

image_path = input("Enter image path: ")
color = detect_dress_color(image_path)

print("Detected Dress Color:", color)