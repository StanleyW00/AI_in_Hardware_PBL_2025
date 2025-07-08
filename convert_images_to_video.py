import os

import cv2
from tqdm import tqdm

IMAGES_DIR = 'carla_outputs/2025-07-01-14-43-44/monodepth'
VIDEO_OUT_PATH = 'carla_outputs/2025-07-01-14-43-44/video_depth.mp4'
FPS = 10

def join_images(image_dir: str, video_path: str, fps: int) -> None:
    images = [image for image in os.listdir(image_dir) if image.lower().endswith((".jpg", ".jpeg", ".png"))]

    frame = cv2.imread(os.path.join(image_dir, images[0]))
    height, width, layers = frame.shape

    video = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    for image in tqdm(images, desc='Frames processed'):
        video.write(cv2.imread(os.path.join(image_dir, image)))

    video.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    join_images(IMAGES_DIR, VIDEO_OUT_PATH, FPS)