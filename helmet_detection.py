
from ultralytics import YOLO

# Load our custom-trained helmet model
model = YOLO("best.pt")

# Ask for an image
image_path = input("Enter image path: ")

# Detect helmets
results = model(image_path, save=True, conf=0.25)

# Display detections
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            model.names[class_id],
            round(confidence * 100, 2),
            "%"
        )

print("Helmet detection completed!")
