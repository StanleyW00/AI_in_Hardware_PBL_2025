import carla
import time

try:
    # 连接到CARLA
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    
    print(f"Connected to CARLA world: {world.get_map().name}")
    
    # 获取蓝图库
    blueprint_library = world.get_blueprint_library()
    
    # 尝试特斯拉，如果没有则使用其他车型
    try:
        ego_bp = blueprint_library.find('vehicle.tesla.cybertruck')
        print("Using Tesla Cybertruck")
    except:
        # 如果没有特斯拉，使用奥迪
        ego_bp = blueprint_library.find('vehicle.audi.tt')
        print("Using Audi TT (Tesla not available)")
    
    # 设置车辆颜色为红色，更容易看到
    if ego_bp.has_attribute('color'):
        ego_bp.set_attribute('color', '255,0,0')  # 红色
    
    # 获取生成点
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        print("No spawn points available!")
    else:
        print(f"Found {len(spawn_points)} spawn points")
        
        # 尝试前几个生成点
        for i, spawn_point in enumerate(spawn_points[:5]):
            try:
                vehicle = world.spawn_actor(ego_bp, spawn_point)
                print(f"✅ Successfully spawned vehicle (id={vehicle.id}) at spawn point {i}")
                print(f"Location: x={spawn_point.location.x:.2f}, y={spawn_point.location.y:.2f}, z={spawn_point.location.z:.2f}")
                
                # 设置观察者视角到车辆附近
                spectator = world.get_spectator()
                transform = carla.Transform(
                    spawn_point.location + carla.Location(z=50),  # 50米高度
                    carla.Rotation(pitch=-90)  # 向下看
                )
                spectator.set_transform(transform)
                print("📹 Set spectator view above the vehicle")
                
                # 车辆将一直存在，直到手动停止程序
                print("🚗 Vehicle spawned successfully! It will stay until you stop the program.")
                print("Press Ctrl+C to stop and clean up the vehicle...")
                
                # 无限循环，让车辆一直存在
                try:
                    while True:
                        time.sleep(1)  # 每秒检查一次
                except KeyboardInterrupt:
                    print("\n⚠️  Stopping program...")
                    vehicle.destroy()
                    print("🗑️ Vehicle destroyed")
                break
                
            except Exception as e:
                print(f"❌ Failed to spawn at point {i}: {e}")
                continue
        else:
            print("❌ Failed to spawn vehicle at any point")

except Exception as e:
    print(f"❌ Error: {e}")
    print("Make sure CARLA simulator is running on localhost:2000")

    # RGB camera sensor
camera_bp = blueprint_library.find('sensor.camera.rgb')
# Configure camera attributes (resolution, field of view, capture rate)
camera_bp.set_attribute('image_size_x', '1280')
camera_bp.set_attribute('image_size_y', '720')
camera_bp.set_attribute('fov', '90')
camera_bp.set_attribute('sensor_tick', '0.1')  # capture images at 10 Hz (0.1 s interval):contentReference[oaicite:18]{index=18}

# Set relative transform on vehicle (position in meters, rotation in degrees)
cam_location = carla.Location(x=1.5, y=0.0, z=1.7)    # in front of the vehicle, ~ windshield height
cam_rotation = carla.Rotation(pitch=-10.0, yaw=0.0, roll=0.0)  # pitch down a bit
cam_transform = carla.Transform(cam_location, cam_rotation)

# Spawn the camera and attach to vehicle
camera_sensor = world.spawn_actor(camera_bp, cam_transform, attach_to=vehicle)
# Start listening to the camera feed (using a lambda callback to save images)
camera_sensor.listen(lambda image: image.save_to_disk('output/rgb_%06d.png' % image.frame))

# Semantic segmentation camera
seg_cam_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
seg_cam_bp.set_attribute('image_size_x', '1280')
seg_cam_bp.set_attribute('image_size_y', '720')
seg_cam_bp.set_attribute('fov', '90')
seg_cam_bp.set_attribute('sensor_tick', '0.1')  # match the RGB camera rate

# Use the same transform as the RGB camera (to overlay easily if needed)
seg_sensor = world.spawn_actor(seg_cam_bp, cam_transform, attach_to=vehicle)
seg_sensor.listen(lambda image:
    image.save_to_disk('output/seg_%06d.png' % image.frame, carla.ColorConverter.CityScapesPalette))

# LiDAR sensor (Ray-cast LIDAR)
lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')
lidar_bp.set_attribute('range', '50.0')             # 50 meter range (default 10m):contentReference[oaicite:25]{index=25}
lidar_bp.set_attribute('channels', '32')            # 32 beams (default 32)
lidar_bp.set_attribute('points_per_second', '56000')# points per second (default 56000, 32ch * 1750 points/sec per channel)
lidar_bp.set_attribute('rotation_frequency', '10')  # 10 rotations per second (10 Hz)
lidar_bp.set_attribute('sensor_tick', '0.1')        # capture 10 samples per second

# Place the LiDAR on top of the vehicle (e.g., roof center)
lidar_location = carla.Location(x=0.0, y=0.0, z=2.5)  # slightly above roof
lidar_rotation = carla.Rotation(pitch=0.0)           # facing forward horizontal
lidar_transform = carla.Transform(lidar_location, lidar_rotation)

lidar_sensor = world.spawn_actor(lidar_bp, lidar_transform, attach_to=vehicle)
lidar_sensor.listen(lambda point_cloud:
    print(f"LiDAR captured {len(point_cloud)} points at frame {point_cloud.frame}"))

# Radar sensor
radar_bp = blueprint_library.find('sensor.other.radar')
radar_bp.set_attribute('horizontal_fov', '30')   # 30° horizontal field of view (default 30):contentReference[oaicite:27]{index=27}
radar_bp.set_attribute('vertical_fov', '30')     # 30° vertical FOV (default 30)
radar_bp.set_attribute('range', '100')           # 100 m range (default 100):contentReference[oaicite:28]{index=28}
radar_bp.set_attribute('sensor_tick', '0.1')     # 10 Hz updates

# Mount the radar on the front bumper
radar_location = carla.Location(x=2.0, y=0.0, z=0.5)   # front of car, near bumper
radar_rotation = carla.Rotation(pitch=0.0, yaw=0.0)    # facing forward
radar_transform = carla.Transform(radar_location, radar_rotation)

radar_sensor = world.spawn_actor(radar_bp, radar_transform, attach_to=vehicle)
radar_sensor.listen(lambda radar_data:
    print(f"Radar points: {len(radar_data)} detections at frame {radar_data.frame}"))

# IMU sensor
imu_bp = blueprint_library.find('sensor.other.imu')
imu_bp.set_attribute('sensor_tick', '0.05')  # 20 Hz (optional, default 0 means every tick)

# Place IMU at vehicle center (approximately)
imu_transform = carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
imu_sensor = world.spawn_actor(imu_bp, imu_transform, attach_to=vehicle)
imu_sensor.listen(lambda imu:
    print(f"IMU-> Accel: {imu.accelerometer}, Gyro: {imu.gyroscope}, Compass: {imu.compass}"))

# GNSS (GPS) sensor
gnss_bp = blueprint_library.find('sensor.other.gnss')
gnss_bp.set_attribute('sensor_tick', '0.5')  # 2 Hz updates (simulate slower GPS update rate)

# Place GNSS on roof (for example)
gnss_transform = carla.Transform(carla.Location(x=0.0, y=0.0, z=2.5))
gnss_sensor = world.spawn_actor(gnss_bp, gnss_transform, attach_to=vehicle)
gnss_sensor.listen(lambda data:
    print(f"GPS-> Lat: {data.latitude:.6f}, Lon: {data.longitude:.6f}, Alt: {data.altitude:.2f}"))

# Choose a blueprint for the obstacle (e.g., another car)
obstacle_bp = blueprint_library.find('vehicle.tesla.model3')

# Get the ego vehicle's transform and compute an offset in front of it
ego_tf = vehicle.get_transform()
forward_vector = ego_tf.get_forward_vector()  # unit vector pointing forward from ego:contentReference[oaicite:33]{index=33}
# Compute obstacle location 10 meters ahead of ego
obs_location = ego_tf.location + forward_vector * 10
obs_rotation = ego_tf.rotation  # same orientation as ego vehicle (facing same way)
obstacle_transform = carla.Transform(obs_location, obs_rotation)

# Spawn the obstacle vehicle
obstacle_vehicle = world.try_spawn_actor(obstacle_bp, obstacle_transform)
if obstacle_vehicle:
    print("Spawned an obstacle vehicle ahead of the ego vehicle.")
    obstacle_vehicle.set_autopilot(False)  # keep it static (no autopilot)
else:
    print("Obstacle spawn failed (possibly due to collision at spawn point).")