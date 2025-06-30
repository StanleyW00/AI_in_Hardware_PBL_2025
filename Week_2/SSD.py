import cv2
from matplotlib import pyplot as plt

def detect_ssd(image_path):
    img = cv2.imread(image_path)
    net = cv2.dnn.readNetFromCaffe('ssd_data/MobileNetSSD_deploy.prototxt', 'ssd_data/MobileNetSSD_deploy.caffemodel')

    blob = cv2.dnn.blobFromImage(img, scalefactor=0.007843, size=(300,300), mean=(127.5,127.5,127.5))
    net.setInput(blob)
    detections = net.forward()

    print(detections.shape)

    CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
               "bottle", "bus", "car", "cat", "chair",
               "cow", "diningtable", "dog", "horse", "motorbike",
               "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

    detected_img_ssd = img.copy()
    h, w = img.shape[:2]
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:  # consider detections above 50% confidence
            class_id = int(detections[0, 0, i, 1])
            class_name = CLASSES[class_id] if class_id < len(CLASSES) else "Unknown"
            x_min = int(detections[0, 0, i, 3] * w)
            y_min = int(detections[0, 0, i, 4] * h)
            x_max = int(detections[0, 0, i, 5] * w)
            y_max = int(detections[0, 0, i, 6] * h)
            # Draw bounding box and label
            cv2.rectangle(detected_img_ssd, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
            cv2.putText(detected_img_ssd, f"{class_name} {confidence:.2f}",
                        (x_min, y_min-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    out_img = cv2.cvtColor(detected_img_ssd, cv2.COLOR_BGR2RGB)
    cv2.imwrite('../outputs/ssd_example_out.png', out_img)

if __name__ == "__main__":
    detect_ssd('../images/example.jpg')
