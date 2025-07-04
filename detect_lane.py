import os
import sys
import glob
import cv2

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'lanenet-lane-detection'))
if project_path not in sys.path:
    sys.path.insert(0, project_path)

from tools.optimised_test import LaneNetBatchProcessor

image_dir = './carla_outputs/2025-07-04-15-32-59/yolo'
weights_path = './lanenet-lane-detection/weights/tusimple_lanenet/tusimple_lanenet.ckpt'
output_dir = './carla_outputs/2025-07-04-15-32-59/lane'

os.makedirs(output_dir, exist_ok=True)
image_paths = sorted(glob.glob(os.path.join(image_dir, '*.png')))

processor = LaneNetBatchProcessor(weights_path=weights_path, with_lane_fit=False)

for idx, image_path in enumerate(image_paths):
    print(f'Processing {idx + 1}/{len(image_paths)}: {image_path}')
    mask = processor.process_image(image_path)

    base_filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, f'mask_{base_filename}')
    cv2.imwrite(output_path, mask)

processor.close()
print(f'All {len(image_paths)} images processed.')
