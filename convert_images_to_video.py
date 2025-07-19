import os

import cv2
from tqdm import tqdm

IMAGES_DIR = r'carla_outputs\pid_steering\2025-07-19-00-59-41\images'
VIDEO_OUT_PATH = r'carla_outputs\pid_steering\2025-07-19-00-59-41\video.mp4'
FPS = 20

def join_images(image_dir: str, video_path: str, fps: int) -> None:
    images = [image for image in os.listdir(image_dir) if image.lower().endswith((".jpg", ".jpeg", ".png"))]

    frame = cv2.imread(os.path.join(image_dir, images[0]))
    height, width, layers = frame.shape

    video = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    for image in tqdm(images, desc='Frames processed'):
        video.write(cv2.imread(os.path.join(image_dir, image))[:, :, [2, 1, 0]])  # Swap green and blue channels

    video.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    join_images(IMAGES_DIR, VIDEO_OUT_PATH, FPS)