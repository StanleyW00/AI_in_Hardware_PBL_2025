import os
import sys
import glob
import cv2

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'lanenet-lane-detection'))
if project_path not in sys.path:
    sys.path.insert(0, project_path)

from tools.test_lanenet import test_lanenet

image_dir = './carla_outputs/2025-07-03-19-51-08/yolo'  
weights_path = './lanenet-lane-detection/weights/tusimple_lanenet/tusimple_lanenet.ckpt'  
output_dir = './carla_outputs/2025-07-03-19-51-08/lane'  

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

image_paths = sorted(glob.glob(os.path.join(image_dir, '*.png'))) 

for idx, image_path in enumerate(image_paths):
    print(f'Processing {idx + 1}/{len(image_paths)}: {image_path}')
    mask = test_lanenet(image_path, weights_path, with_lane_fit=False)

    # Save the mask image
    base_filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, f'mask_{base_filename}')
    cv2.imwrite(output_path, mask)

print(f'All {len(image_paths)} images processed.')