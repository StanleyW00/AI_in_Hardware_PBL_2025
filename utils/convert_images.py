import cv2
import numpy as np


def convert_rgb_camera_to_image(img):
    """
    Converts a CARLA RGB camera image to a format suitable for saving or processing.
    """
    image_rgba = np.array(img.raw_data).reshape((img.height, img.width, 4))
    img = image_rgba[:, :, :3]  # Remove alpha channel if present
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert from BGR to RGB
    return img

