
from ultralytics import YOLO

# Load the YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Ask for an image path
image_path = input("Enter image path: ")

# Detect objects and save the output image
results = model(image_path, save=True)

# Display detected objects
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            model.names[class_id],
            round(confidence * 100, 2),
            "%"
        )

print("Detection test completed!")
