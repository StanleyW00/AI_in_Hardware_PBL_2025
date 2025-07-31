import os
import subprocess
import time

import cv2
import matplotlib

from pid_controls import PIDThrottleTargetSpeed
matplotlib.use('Agg')  # Use non-interactive backend for matplotlib
from matplotlib import pyplot as plt
import psutil
import pygame
from carla import VehicleControl
from tqdm import tqdm

from carla_setup import CarlaWorld
from utils.convert_images import convert_rgb_camera_to_image
from utils.yolo_detect_image import YOLODetector
from vehicle_throttle import PIDThrottle

# Path to your CARLA server executable
# Adjust this path according to your CARLA installation
CARLA_PATH = r"D:\Carla\CARLA_0.9.15\WindowsNoEditor\CarlaUE4.exe"

P = 0.9  # Proportional gain
I = 0.01  # Integral gain
D = 0.9  # Derivative gain

class VehicleFollowPIDSteering:
    def __init__(self, kp=0.4, ki=0.0, kd=0.8, target_y=360, screen_width=1280, screen_height=720):
        self.curr_steering = 0.0
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.previous_steering_error = 0.0
        self.previous_width = 0.0
        self.previous_center_x = None
        self.previous_center_y = None
        self.target_y = target_y
        self.integral = 0.0
        self.screen_width = screen_width
        self.screen_height = screen_height
    
    def compute_steering_and_brakes(self, yolo_results):
        if not yolo_results:
            return 0.0
        
        vehicle_classes = {"car", "truck", "bus", "motorcycle"}
        vehicle_boxes = []
        for result in yolo_results:
            for box in result.boxes:
                class_name = result.names[int(box.cls)]
                if class_name in vehicle_classes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    cx_diff = abs(center_x - self.previous_center_x) if self.previous_center_x is not None else None
                    area = (x2 - x1) * (y2 - y1)
                    width = x2 - x1
                    # Adjust the threshold. Smaller means only cars closer to the center are considered
                    if abs(center_x - 640) < 200:
                        vehicle_boxes.append((area, center_x, center_y, width, cx_diff))

        if not vehicle_boxes:
            return 0.0, 0.0, 0.0
        
        if self.previous_center_x is None:
            # Use the largest detected vehicle
            _, target_cx, target_cy, max_width, _,  = max(vehicle_boxes, key=lambda x: x[0])
        else:
            # Use the vehicle closest to the previous center_x
            _, target_cx, target_cy, max_width, _ = min(vehicle_boxes, key=lambda x: (x[-1]))

        x_error = (target_cx - 640) / 640
        dist_error = max_width - self.previous_width
        self.previous_width = max_width
        self.previous_center_x = target_cx
        
        # PID control for steering (ki should be very small or 0 cuz there technically no target steering)
        self.integral += x_error
        derivative = x_error - self.previous_steering_error
        steering = self.kp * x_error + self.ki * self.integral + self.kd * derivative
        self.previous_steering_error = x_error
        steering = max(-1.0, min(1.0, steering))

        # Calculate brake and throttle based on distance error
        # dist_error < 0 means the front vehicle is moving away. Use 0.1 to allow some delay and prevent oscillation
        if dist_error < 0.1:
            throttle = dist_error
            throttle = max(0.0, min(throttle, 1.0))
        else:
            throttle = 0.0

        # dist_error > 0 means the front vehicle is getting closer. If the width is large enough, apply brake
        if max_width > 200 and dist_error >= -0.1:
            brake = max_width / 450.0
            brake = max(0.0, min(brake, 1.0))
        else:
            brake = 0.0
        return steering, brake, throttle
    
    def reset(self):
        self.curr_steering = 0.0
        self.previous_steering_error = 0.0
        self.integral = 0.0

def test_vehicle_follow_pid_steering():
    time_str = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    log_dir = f'carla_outputs/pid_steering/{time_str}'
    log_img_dir = os.path.join(log_dir, 'images')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(log_img_dir, exist_ok=True)

    carla_world = CarlaWorld()
    world = carla_world.get_world()
    map = world.get_map()
    print(f"Current map: {map.name}")

    carla_world.spawn_ego_vehicle()
    ego_vehicle = carla_world.ego_vehicle
    if not ego_vehicle:
        print("Failed to spawn ego vehicle.")
        return
    ego_vehicle.set_autopilot(False)
    vehicle_in_front = carla_world.spawn_vehicle_in_front(distance=8)
    if not vehicle_in_front:
        print("Failed to spawn vehicle in front.")
        return
    vehicle_in_front.set_autopilot(True, carla_world.traffic_manager.get_port())

    steering_controller = VehicleFollowPIDSteering(kp=P, ki=I, kd=D)
    # throttle_controller = PIDThrottle(target_speed=8.0) # For now I set a fixed target speed.
    throttle_controller = PIDThrottleTargetSpeed(init_speed=0.0, target_speed=8.0, up_p=0.8, up_i=0.01, up_d=0.9, down_p=1.0, down_i=0.01, down_d=1.0)
    vehicle_control = VehicleControl()

    camera = carla_world.spawn_camera(ego_vehicle)
    if not camera:
        print("Failed to spawn camera.")
        return
    
    curr_image = None
    screen = pygame.display.get_surface()
    
    def _show_camera_image(image):
        nonlocal curr_image, screen
        image_data = convert_rgb_camera_to_image(image)
        curr_image = image_data

    camera.listen(lambda image: _show_camera_image(image))
    vehicle_control.throttle = 0.0
    vehicle_control.brake = 0.0
    vehicle_control.steer = 0.0

    yolo_detector = YOLODetector()

    vehicle_speed_log = []
    steering_log = []
    throttle_log = []
    brake_log = []

    font = pygame.font.SysFont(None, 36)

    for j in tqdm(range(3000), desc="Frames processed"):
        world.tick()
        cv2.waitKey(1)  # Allow OpenCV to process events
        image = curr_image
        if image is None:
            continue
        
        yolo_results = yolo_detector.detect_raw(image)
        curr_speed = ego_vehicle.get_velocity().length()
        throttle = throttle_controller.compute_throttle(curr_speed)
        steering, brake, _ = steering_controller.compute_steering_and_brakes(yolo_results)

        vehicle_control.steer = steering
        vehicle_control.brake = brake
        vehicle_control.throttle = throttle if brake == 0.0 else 0.0
        ego_vehicle.apply_control(vehicle_control)

        vehicle_speed_log.append(curr_speed)
        steering_log.append(steering)
        throttle_log.append(throttle)
        brake_log.append(brake)

        surface = pygame.surfarray.make_surface(curr_image.swapaxes(0, 1))
        screen.blit(surface, (0, 0))

        speed_text = f"Speed: {curr_speed:.2f} m/s"
        steering_text = f"Steering: {steering:.2f}"
        throttle_text = f"Throttle: {throttle:.2f}"
        brake_text = f"Brake: {brake:.2f}"
        speed_surface = font.render(speed_text, True, (255, 255, 255))
        steering_surface = font.render(steering_text, True, (255, 255, 255))
        throttle_surface = font.render(throttle_text, True, (255, 255, 255))
        brake_surface = font.render(brake_text, True, (255, 255, 255))
        screen.blit(speed_surface, (10, 10))
        screen.blit(steering_surface, (10, 50))
        screen.blit(throttle_surface, (10, 90))
        screen.blit(brake_surface, (10, 130))
        pygame.display.flip()
        
        cv2.imwrite(os.path.join(log_img_dir, f'frame_{j:05d}.jpg'), curr_image)
    
    with open(os.path.join(log_dir, 'vehicle_log.txt'), 'w') as f:
        for speed, steer, throttle, brake in zip(vehicle_speed_log, steering_log, throttle_log, brake_log):
            f.write(f"{speed:.2f}, {steer:.2f}, {throttle:.2f}, {brake:.2f}\n")
    
    plt.figure(figsize=(12, 6))
    plt.plot(vehicle_speed_log, label='Speed (m/s)')
    plt.plot(steering_log, label='Steering')
    plt.plot(throttle_log, label='Throttle')
    plt.plot(brake_log, label='Brake')
    plt.xlabel('Frame')
    plt.ylabel('Value')
    plt.title('Vehicle Control Logs')
    plt.legend()
    plt.savefig(os.path.join(log_dir, 'vehicle_control_log.png'))
    plt.close()

if __name__ == "__main__":
    if not os.path.exists(CARLA_PATH):
        print(f"CARLA server executable not found at {CARLA_PATH}. Please check the path.")
        exit(1)
    
    carla_path = CARLA_PATH

    # Start CARLA automatically
    carla_process = subprocess.Popen(
        [carla_path, "-RenderOffScreen", "-carla-port=2000"
        #  "-quality-level=<Depends on your pc>"
         ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    # Wait for CARLA to start. Adjust the sleep time if necessary
    time.sleep(30)
    print("Trying to connect to CARLA server...")

    pygame.init()
    pygame.font.init()
    pygame.display.set_caption("Vehicle Follow PID Steering")
    pygame.display.set_mode((1280, 720))

    try:
        test_vehicle_follow_pid_steering()
        pygame.quit()
    finally:
        carla_process.terminate()  # Windows
        proc_list = psutil.process_iter(['pid', 'name'])
        for proc in proc_list:
            # Check your task manager for the exact name
            if proc.info['name'] == 'CarlaUE4-Win64-Shipping.exe':
                proc.terminate()


    
    