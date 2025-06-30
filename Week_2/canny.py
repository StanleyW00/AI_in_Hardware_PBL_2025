import cv2
import numpy as np
from matplotlib import pyplot as plt

# Load an example image (convert to grayscale for edge detection)
img = cv2.imread('../images/example.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply Canny edge detector
edges = cv2.Canny(gray, threshold1=100, threshold2=200)  # lower and upper thresholds

# Show original and edges side by side
plt.figure(figsize=(10,4))
plt.subplot(1,2,1); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title("Original Image"); plt.axis('off')
plt.subplot(1,2,2); plt.imshow(edges, cmap='gray'); plt.title("Canny Edges"); plt.axis('off')
plt.tight_layout(); plt.show()