import queue

import carla
import random

from carla import Rotation, Location, Transform
from tqdm import tqdm

# Run this in terminal first:
# CarlaFolder/CarlaUE4.exe -quality-level=<Depends on your pc> -carla-rpc-port=2000 -RenderOffScreen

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
settings.fixed_delta_seconds = 0.05
settings.substepping = True
settings.max_substep_delta_time = 0.01
settings.max_substeps = 10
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
    world.tick()
    try:
        image = image_queue.get(timeout=0.01)
        image.save_to_disk('output/%010d.png' % image.frame)
    except queue.Empty:
        continue



