from hair_length import detect_hair_length

image_path = input("Enter image path: ")
result = detect_hair_length(image_path)

print("Hair Length:", result)