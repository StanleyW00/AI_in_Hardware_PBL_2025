import carla
import numpy as np
import cv2
import time
import threading

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
print(world.get_map().name)

# Get the blueprint library and choose a vehicle blueprint
blueprint_library = world.get_blueprint_library()
ego_bp = blueprint_library.find('vehicle.tesla.cybertruck')

# Select a spawn location for the vehicle
spawn_points = world.get_map().get_spawn_points()
ego_spawn = spawn_points[0] if spawn_points else carla.Transform()

# Spawn the ego vehicle in the world
vehicle = world.spawn_actor(ego_bp, ego_spawn)
print(f"Spawned ego vehicle (id={vehicle.id}) at {ego_spawn.location}")

# 添加这行：将观察者视角传送到载具旁边并对准它
spectator = world.get_spectator()
spectator_transform = carla.Transform(
    ego_spawn.location + carla.Location(x=-8, y=0, z=4),  # 载具后方8米，高4米
    carla.Rotation(pitch=-15, yaw=0, roll=0)  # 稍微向下看
)
spectator.set_transform(spectator_transform)

# RGB camera sensor
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '1280')
camera_bp.set_attribute('image_size_y', '720')
camera_bp.set_attribute('fov', '90')
camera_bp.set_attribute('sensor_tick', '0.1')

# Set camera transform
cam_location = carla.Location(x=1.5, y=0.0, z=1.7)
cam_rotation = carla.Rotation(pitch=-10.0, yaw=0.0, roll=0.0)
cam_transform = carla.Transform(cam_location, cam_rotation)

# 定义图像处理回调函数
def process_image(image):
    """处理接收到的图像并显示"""
    # 转换图像数据
    img_array = np.frombuffer(image.raw_data, dtype=np.uint8)
    img_array = img_array.reshape((image.height, image.width, 4))
    rgb_array = img_array[:, :, :3][:, :, ::-1]  # BGR to RGB
    
    # 显示图像
    cv2.imshow("Camera Feed", rgb_array)
    cv2.waitKey(1)

# Spawn the camera and attach to vehicle
camera_sensor = world.spawn_actor(camera_bp, cam_transform, attach_to=vehicle)
camera_sensor.listen(process_image)

# 语义分割摄像头
seg_cam_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
seg_cam_bp.set_attribute('image_size_x', '1280')
seg_cam_bp.set_attribute('image_size_y', '720')
seg_cam_bp.set_attribute('fov', '90')
seg_cam_bp.set_attribute('sensor_tick', '0.1')

seg_sensor = world.spawn_actor(seg_cam_bp, cam_transform, attach_to=vehicle)
seg_sensor.listen(lambda image:
    image.save_to_disk('output/seg_%06d.png' % image.frame, carla.ColorConverter.CityScapesPalette))

# 🚗 创建多个移动的测试车辆
test_vehicles = []
vehicle_blueprints = [
    'vehicle.tesla.model3',
    'vehicle.audi.tt',
    'vehicle.bmw.grandtourer',
    'vehicle.ford.mustang'
]

ego_tf = vehicle.get_transform()
forward_vector = ego_tf.get_forward_vector()
right_vector = ego_tf.get_right_vector()

# 在前方创建多个车辆
for i, bp_name in enumerate(vehicle_blueprints):
    try:
        test_bp = blueprint_library.find(bp_name)
        # 在不同位置创建车辆
        offset_x = 15 + i * 5  # 前方15米开始，每辆车间隔5米
        offset_y = (i - 1.5) * 3  # 左右分布
        
        test_location = ego_tf.location + forward_vector * offset_x + right_vector * offset_y
        test_transform = carla.Transform(test_location, ego_tf.rotation)
        
        test_vehicle = world.try_spawn_actor(test_bp, test_transform)
        if test_vehicle:
            test_vehicles.append(test_vehicle)
            print(f"Spawned test vehicle {i+1}: {bp_name}")
    except:
        continue

# 🚶 添加行人
walker_bp = blueprint_library.filter('walker.pedestrian.*')[0]
walker_locations = [
    ego_tf.location + forward_vector * 20 + right_vector * 2,
    ego_tf.location + forward_vector * 25 + right_vector * -2,
    ego_tf.location + forward_vector * 30
]

walkers = []
for i, walker_loc in enumerate(walker_locations):
    walker_transform = carla.Transform(walker_loc, carla.Rotation())
    walker = world.try_spawn_actor(walker_bp, walker_transform)
    if walker:
        walkers.append(walker)
        print(f"Spawned walker {i+1}")

# 🎬 创建移动控制函数
def move_objects():
    """让对象移动以测试摄像头"""
    time.sleep(2)  # 等待2秒开始移动
    
    while True:
        try:
            # 移动测试车辆
            for i, test_vehicle in enumerate(test_vehicles):
                if test_vehicle.is_alive:
                    # 设置自动驾驶模式
                    test_vehicle.set_autopilot(True)
            
            # 移动行人
            for walker in walkers:
                if walker.is_alive:
                    # 给行人一个简单的移动指令
                    walker_control = carla.WalkerControl()
                    walker_control.speed = 2.0
                    walker_control.direction = carla.Vector3D(1, 0, 0)
                    walker.apply_control(walker_control)
            
            time.sleep(0.1)
            
        except Exception as e:
            print(f"移动对象时出错: {e}")
            break

# 在后台线程中启动移动
move_thread = threading.Thread(target=move_objects)
move_thread.daemon = True
move_thread.start()

print("🎬 测试场景已设置完成！")
print("📹 摄像头画面应该显示移动的车辆和行人")
print("🔧 你可以尝试以下操作:")
print("   - 观察摄像头画面中的移动对象")
print("   - 在CARLA中手动移动观察者视角")
print("   - 按 Ctrl+C 停止程序")

# 保持程序运行
try:
    print("Press Ctrl+C to stop...")
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Stopping...")
    # 清理
    camera_sensor.destroy()
    seg_sensor.destroy()
    vehicle.destroy()
    
    # 清理测试车辆
    for test_vehicle in test_vehicles:
        if test_vehicle.is_alive:
            test_vehicle.destroy()
    
    # 清理行人
    for walker in walkers:
        if walker.is_alive:
            walker.destroy()
    
    cv2.destroyAllWindows()
    print("✅ 所有对象已清理完成")
