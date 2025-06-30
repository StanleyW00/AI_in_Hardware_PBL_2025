import cv2
from matplotlib import pyplot as plt
from ultralytics import YOLO

def detect_image(image_path):
    img = cv2.imread(image_path)
    model = YOLO("../yolo_data/yolov8n.pt")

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

    out_img = cv2.cvtColor(detected_img_yolo, cv2.COLOR_BGR2RGB)
    cv2.imwrite('../outputs/yolov8_example_out.png', out_img)

def detect_camera():
    model = YOLO('../yolo_data/yolov8n.pt')
    cap = cv2.VideoCapture(0)  # open webcam (0 is the default camera)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Run YOLOv8 inference on the frame (we can pass the frame directly)
        results = model.predict(source=frame, conf=0.5)
        annotated_frame = frame.copy()
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].numpy().astype(int)
                conf = float(box.conf[0]); cls = int(box.cls[0])
                label = model.names[cls]
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(annotated_frame, f"{label} {conf:.2f}",
                            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
        cv2.imshow("YOLOv8 Live", annotated_frame)
        if cv2.waitKey(1) == 27:  # exit on ESC key
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # detect_image(r"images/example.jpg")
    detect_camera()
