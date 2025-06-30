import cv2
import torchvision
from matplotlib import pyplot as plt

def detect_frcnn(image_path):
    img = cv2.imread(image_path)

    # Load Faster R-CNN model (pretrained on COCO)
    model_rcnn = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    model_rcnn.eval()

    # Convert image to tensor as model input
    from torchvision import transforms
    transform = transforms.Compose([transforms.ToTensor()])
    img_tensor = transform(img)  # shape [3,H,W], values in [0,1]
    outputs = model_rcnn([img_tensor])  # list of dicts

    outputs = outputs[0]
    rcnn_boxes = outputs['boxes'].detach().numpy().astype(int)
    rcnn_scores = outputs['scores'].detach().numpy()
    rcnn_labels = outputs['labels'].detach().numpy()

    # COCO class labels (80 classes, excluding background)
    COCO_CLASSES = {1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane', 6: 'bus',
                    7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light', 11: 'fire hydrant',
                    13: 'stop sign', 14: 'parking meter', 15: 'bench', 16: 'bird', 17: 'cat',
                    18: 'dog', 19: 'horse', 20: 'sheep', 21: 'cow', 22: 'elephant', 23: 'bear',
                    24: 'zebra', 25: 'giraffe', 27: 'backpack', 28: 'umbrella', 31: 'handbag',
                    32: 'tie', 33: 'suitcase', 34: 'frisbee', 35: 'skis', 36: 'snowboard',
                    37: 'sports ball', 38: 'kite', 39: 'baseball bat', 40: 'baseball glove',
                    41: 'skateboard', 42: 'surfboard', 43: 'tennis racket', 44: 'bottle',
                    46: 'wine glass', 47: 'cup', 48: 'fork', 49: 'knife', 50: 'spoon', 51: 'bowl',
                    52: 'banana', 53: 'apple', 54: 'sandwich', 55: 'orange', 56: 'broccoli',
                    57: 'carrot', 58: 'hot dog', 59: 'pizza', 60: 'donut', 61: 'cake',
                    62: 'chair', 63: 'couch', 64: 'potted plant', 65: 'bed', 67: 'dining table',
                    70: 'toilet', 72: 'tv', 73: 'laptop', 74: 'mouse', 75: 'remote', 76: 'keyboard',
                    77: 'cell phone', 78: 'microwave', 79: 'oven', 80: 'toaster', 81: 'sink',
                    82: 'refrigerator', 84: 'book', 85: 'clock', 86: 'vase', 87: 'scissors',
                    88: 'teddy bear', 89: 'hair drier', 90: 'toothbrush'}

    detected_img_rcnn = img.copy()
    for box, score, label in zip(rcnn_boxes, rcnn_scores, rcnn_labels):
        if score < 0.5:
            continue  # skip low confidence
        x1, y1, x2, y2 = box
        class_name = COCO_CLASSES.get(label, str(label))
        cv2.rectangle(detected_img_rcnn, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(detected_img_rcnn, f"{class_name} {score:.2f}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    out_img = cv2.cvtColor(detected_img_rcnn, cv2.COLOR_BGR2RGB)
    cv2.imwrite('../outputs/fast_rcnn_example_out.png', out_img)

if __name__ == "__main__":
    detect_frcnn('../images/example.jpg')