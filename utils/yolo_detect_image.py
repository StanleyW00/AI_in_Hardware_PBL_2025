import cv2
from ultralytics import YOLO


def detect_image(img, yolo_model='../yolo_data/yolov8n.pt'):
    model = YOLO(yolo_model)
    results = model.predict(img, conf=0.5)
    detected_img_yolo = img.copy()
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get coordinates (xyxy), confidence and class
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]  # class name from label index

            # Draw rectangle and label
            cv2.rectangle(detected_img_yolo, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(detected_img_yolo, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return detected_img_yolo