import contextlib
import io
import os
import queue
import time
import matplotlib.pyplot as plt

import glob
import sys

try:
    sys.path.append(glob.glob('./dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
import random

import cv2
import numpy as np
import ultralytics
from carla import Rotation, Location, Transform
from tqdm import tqdm

# Run this in terminal first:
# CarlaFolder/CarlaUE4.exe -quality-level=<Depends on your pc> -carla-rpc-port=2000 -RenderOffScreen

time_str = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())

image_save_dir = f'carla_outputs/{time_str}/images'
yolo_save_dir = f'carla_outputs/{time_str}/yolo'
os.makedirs(image_save_dir, exist_ok=True)
os.makedirs(yolo_save_dir, exist_ok=True)

model = ultralytics.YOLO('yolo_data/yolov8n.pt')

total_frames = 1000

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)

world = client.get_world()
world.set_weather(carla.WeatherParameters.WetCloudySunset)
world_map = world.get_map()

traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
tm_port = traffic_manager.get_port()

settings = world.get_settings()
settings.synchronous_mode = True
# settings.fixed_delta_seconds = 0.1
# settings.substepping = True
# settings.max_substep_delta_time = 0.01
# settings.max_substeps = 10
world.apply_settings(settings)

blueprint_library = world.get_blueprint_library()

vehicle_blueprints = blueprint_library.filter('*vehicle*')
walker_blueprints = blueprint_library.filter('*walker*')

spawn_points = world_map.get_spawn_points()

ego_vehicle = world.spawn_actor(vehicle_blueprints.find('vehicle.audi.etron'), random.choice(spawn_points))
ego_vehicle.set_autopilot(True, tm_port)

actors = []
for _ in range(25):
    bp = random.choice(vehicle_blueprints)
    pt = random.choice(spawn_points)
    vehicle = world.try_spawn_actor(bp, pt)
    if vehicle:
        vehicle.set_autopilot(True, tm_port)
        actors.append(vehicle)

relative_transform = Transform(Location(x=1.5, y=0, z=1.5))
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '1920')
camera_bp.set_attribute('image_size_y', '1080')
camera_bp.set_attribute('sensor_tick', '0.0')
camera = world.spawn_actor(camera_bp, relative_transform, attach_to=ego_vehicle)
image_queue = queue.Queue()
camera.listen(image_queue.put)

for _ in tqdm(range(total_frames), desc='Frames Generated:'):
    with contextlib.redirect_stdout(io.StringIO()):
        world.tick()
        try:
            img = image_queue.get(timeout=0.05)
            img.save_to_disk(f'{image_save_dir}/{img.frame:010d}.png')

            height, width = img.height, img.width

            image_rgba = np.array(img.raw_data).reshape((img.height, img.width, 4))
            image = image_rgba[:, :, :3]

            results = model.predict(image, conf=0.5)

            detected_img_yolo = image.copy()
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
            cv2.imwrite(f'{yolo_save_dir}/{img.frame:010d}.png', detected_img_yolo)

        except queue.Empty:
            continue



