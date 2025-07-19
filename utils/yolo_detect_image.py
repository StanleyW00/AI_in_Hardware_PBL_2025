import cv2
from ultralytics import YOLO


def detect_image_with_yolo(img, yolo_model='../yolo_data/yolov8n.pt'):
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

def detect_image_with_loaded_yolo_model(img, model: YOLO):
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

def detect_image_boxes(img, model: YOLO):
    results = model.predict(img, conf=0.5)
    boxes = []
    for result in results:
        boxes.extend(result.boxes.xyxy.cpu().numpy())
    return boxes

def detect_image_yolo_raw(img, model: YOLO):
    return model.predict(img, conf=0.5)
    

class YOLODetector:
    def __init__(self, model_path='../yolo_data/yolov8n.pt'):
        self.model = YOLO(model_path)

    def detect(self, img):
        return detect_image_with_loaded_yolo_model(img, self.model)
    
    def detect_boxes(self, img):
        return detect_image_boxes(img, self.model)
    
    def detect_raw(self, img):
        return detect_image_yolo_raw(img, self.model)

    def save_detection(self, img, save_path):
        detected_img_yolo = self.detect(img)
        cv2.imwrite(save_path, detected_img_yolo)
        return detected_img_yolo

if __name__ == "__main__":
    # Example usage
    img = cv2.imread('images/example.jpg')
    yolo_detector = YOLODetector('yolo_data/yolov8n.pt')
    detected_result = yolo_detector.detect_raw(img)
    for result in detected_result:
        print(result.boxes)