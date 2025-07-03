import os
import sys

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'lanenet-lane-detection'))
if project_path not in sys.path:
    sys.path.insert(0, project_path)

from tools.test_lanenet import test_lanenet

# Call test function
test_lanenet('./carla_outputs/2025-07-03-21-09-44/yolo/0000000018.png', './lanenet-lane-detection/weights/tusimple_lanenet/tusimple_lanenet.ckpt', with_lane_fit=True)