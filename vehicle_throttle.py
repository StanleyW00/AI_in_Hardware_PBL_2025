import os
import time
import cv2
import matplotlib
from tqdm import tqdm

from pid_controls import PIDThrottleTargetSpeed
matplotlib.use('Agg')  # Use non-interactive backend for matplotlib
from matplotlib import pyplot as plt
import pygame
from carla import VehicleControl
import subprocess
import psutil

from carla_setup import CarlaWorld
from utils.convert_images import convert_rgb_camera_to_image

# Path to your CARLA server executable
# Adjust this path according to your CARLA installation
CARLA_PATH = r"D:\Carla\CARLA_0.9.15\WindowsNoEditor\CarlaUE4.exe"

P = 0.8  # Proportional gain
I = 0.01  # Integral gain
D = 0.9  # Derivative gain

class PIDThrottle:
    def __init__(self, target_speed, kp=0.6, ki=0.0, kd=0.25, throttle_ramp=0.04):
        self.target_speed = target_speed
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_throttle = 0.0
        self.throttle_ramp = throttle_ramp  
    def compute_throttle(self, current_speed):
        error = self.target_speed - current_speed

        if current_speed < 1.0:
            self.throttle_ramp = 0.08  
        else:
            self.throttle_ramp = 0.03  

        self.integral += error
        derivative = error - self.prev_error
        raw_throttle = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        raw_throttle = max(0.0, min(raw_throttle, 1.0))

        if raw_throttle > self.prev_throttle + self.throttle_ramp:
            throttle = self.prev_throttle + self.throttle_ramp
        else:
            throttle = raw_throttle

        self.prev_throttle = throttle
        return throttle

    
    def set_target_speed(self, target_speed):
        self.target_speed = target_speed
        self.integral = 0.0

def show_camera_image_opencv(image):
    image_data = convert_rgb_camera_to_image(image)
    cv2.imshow("Camera View", image_data)
    cv2.waitKey(1)  # Display the image for a short time

def show_camera_image_pygame(image):
    image_data = convert_rgb_camera_to_image(image)
    surface = pygame.surfarray.make_surface(image_data.swapaxes(0, 1))
    screen = pygame.display.get_surface()
    screen.blit(surface, (0, 0))
    pygame.display.flip()
    return image_data

def test_throttle_control():
    time_str = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    log_dir = f'carla_outputs/{time_str}'
    os.makedirs(log_dir, exist_ok=True)

    carla_world = CarlaWorld()
    carla_world.clean_up()
    world = carla_world.get_world()
    map = world.get_map()
    print(f"Current map: {map.name}")

    p = P
    i = I
    d = D
    print(f"Using PID parameters: P={p}, I={i}, D={d}")
    carla_world.spawn_ego_vehicle()
    throttle_controller = PIDThrottle(target_speed=5.0, kp=p, ki=i, kd=d)
    vehicle = carla_world.ego_vehicle
    vehicle.set_autopilot(False)
    vehicle_control = VehicleControl()
    camera = carla_world.spawn_camera(vehicle)

    curr_image = None
    screen = pygame.display.get_surface()
    
    def _show_camera_image(image):
        nonlocal curr_image, screen
        image_data = convert_rgb_camera_to_image(image)
        curr_image = image_data

    if not camera:
        print("Failed to spawn camera.")
        return
    camera.listen(lambda image: _show_camera_image(image))
    vehicle_control.throttle = 0.0
    vehicle_speed_log = []

    for j in tqdm(range(500), desc="Frames processed"):
        pygame.event.pump()
        world.tick()
        cv2.waitKey(1)
        keys = pygame.key.get_pressed()
        current_speed = vehicle.get_velocity().length()
        throttle = 0.0
        brake = 0.0
        
        if keys[pygame.K_ESCAPE]:
            break

        if keys[pygame.K_LEFT]:
            vehicle_control.steer = max(vehicle_control.steer - 0.1, -1.0)
        elif keys[pygame.K_RIGHT]:
            vehicle_control.steer = min(vehicle_control.steer + 0.1, 1.0)
        else:
            vehicle_control.steer = 0.0
        
        if keys[pygame.K_UP]:
            vehicle_control.throttle = 1.0
            throttle = 1.0
            vehicle_control.brake = 0.0
            brake = 0.0
        elif keys[pygame.K_DOWN]:
            vehicle_control.throttle = 0.0
            throttle = 0.0
            vehicle_control.brake = 1.0
            brake = 1.0
        else:
            throttle = throttle_controller.compute_throttle(current_speed)
            vehicle_control.throttle = throttle
            brake = 0.0
            vehicle_control.brake = brake

        vehicle.apply_control(vehicle_control)
        vehicle_speed_log.append((current_speed, throttle, brake))
        if j == 100:
            throttle_controller.set_target_speed(10.0)
        elif j == 200:
            throttle_controller.set_target_speed(5.0)
        elif j == 300:
            throttle_controller.set_target_speed(15.0)
        
        if curr_image is not None:
            surface = pygame.surfarray.make_surface(curr_image.swapaxes(0, 1))
            screen.blit(surface, (0, 0))
            pygame.display.flip()
            # cv2.imwrite(os.path.join(log_dir, f'image_{j:04d}.jpg'), curr_image)
    
    with open(os.path.join(log_dir, f'p={p:.2f}_i={i:.2f}_d={d:.2f}.txt'), 'w') as f:
        for speed, throttle, brake in vehicle_speed_log:
            f.write(f"{speed}, {throttle}, {brake}\n")
    
    plt.figure(figsize=(10, 5))
    plt.plot([data[0] for data in vehicle_speed_log], label='Speed (m/s)')
    plt.plot([data[1] for data in vehicle_speed_log], label='Throttle')
    plt.plot([data[2] for data in vehicle_speed_log], label='Brake')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.title(f'P: {P},      I: {I},     D: {D}')
    plt.legend()
    plt.savefig(os.path.join(log_dir, f'p={p:.2f}_i={i:.2f}_d={d:.2f}.png'))
    # carla_world.clean_up()

def test_throttle_control_2():
    time_str = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())

    carla_world = CarlaWorld()
    carla_world.clean_up()
    world = carla_world.get_world()
    map = world.get_map()
    print(f"Current map: {map.name}")

    up = 0.8
    ui = 0.01
    ud = 0.9
    dp = 1.0
    di = 0.01
    dd = 1.0
    print(f"Using PID parameters: up={up}, ui={ui}, ud={ud}, dp={dp}, di={di}, dd={dd}")
    
    carla_world.spawn_ego_vehicle()
    throttle_controller = PIDThrottleTargetSpeed(init_speed=0.0, target_speed=15.0, up_p=up, up_i=ui, up_d=ud, down_p=dp, down_i=di, down_d=dd)
    
    vehicle = carla_world.ego_vehicle
    vehicle.set_autopilot(False)
    
    camera = carla_world.spawn_camera(vehicle)
    
    if not camera:
        print("Failed to spawn camera.")
        return
    
    camera.listen(lambda image: show_camera_image_pygame(image))
    
    vehicle_control = VehicleControl()
    
    vehicle_speed_log = []
    throttle_log = []
    brake_log = []
    try:
        for j in tqdm(range(400), desc="Frames processed"):
            pygame.event.get()
            world.tick()
            cv2.waitKey(1)
            keys = pygame.key.get_pressed()
            current_speed = vehicle.get_velocity().length()
            throttle = 0.0
            brake = 0.0
            
            if keys[pygame.K_ESCAPE]:
                break

            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                vehicle_control.steer = max(vehicle_control.steer - 0.05, -1.0)
            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                vehicle_control.steer = min(vehicle_control.steer + 0.05, 1.0)
            else:
                vehicle_control.steer = 0.0
            
            if keys[pygame.K_UP] or keys[pygame.K_w]:
                vehicle_control.throttle = 1.0
                throttle = 1.0
                vehicle_control.brake = 0.0
                brake = 0.0
            elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
                vehicle_control.throttle = 0.0
                throttle = 0.0
                vehicle_control.brake = 1.0
                brake = 1.0
            else:
                throttle = throttle_controller.compute_throttle(current_speed)
                vehicle_control.throttle = throttle
                brake = 0.0
                vehicle_control.brake = brake

            vehicle.apply_control(vehicle_control)
            
            vehicle_speed_log.append(current_speed)
            throttle_log.append(throttle)
            brake_log.append(brake)

            if j == 100:
                throttle_controller.set_target_speed(10.0)
            elif j == 200:
                throttle_controller.set_target_speed(5.0)
            elif j == 300:
                throttle_controller.set_target_speed(10.0)
            
            # surface = pygame.surfarray.make_surface(curr_image.swapaxes(0, 1))
            # screen.blit(surface, (0, 0))
            # pygame.display.flip()
            
            # cv2.imwrite(os.path.join(log_img_dir, f'image_{j:04d}.jpg'), curr_image)
    finally:
        if vehicle_speed_log:
            log_dir = f'carla_outputs/week8_throttle/{time_str}'
            os.makedirs(log_dir, exist_ok=True)
            log_img_dir = os.path.join(log_dir, 'images')
            os.makedirs(log_img_dir, exist_ok=True)
            
            with open(os.path.join(log_dir, f'p={up:.2f}_i={ui:.2f}_d={ud:.2f}_dp={dp:.2f}_di={di:.2f}_dd={dd:.2f}.txt'), 'w') as f:
                for speed, throttle, brake in zip(vehicle_speed_log, throttle_log, brake_log):
                    f.write(f"{speed:.2f}, {throttle:.2f}, {brake:.2f}\n")
            
            plt.figure(figsize=(10, 5))
            plt.plot(vehicle_speed_log, label='Speed (m/s)')
            plt.plot(throttle_log, label='Throttle')
            plt.plot(brake_log, label='Brake')
            plt.xlabel('Time Step')
            plt.ylabel('Value')
            plt.title(f'up: {up}, ui: {ui}, ud: {ud}, dp: {dp}, di: {di}, dd: {dd}\n \
                      integral threshold: {throttle_controller.integral_threshold}')
            plt.legend()
            plt.grid()
            plt.tight_layout()
            plt.savefig(os.path.join(log_dir, f'p={up:.2f}_i={ui:.2f}_d={ud:.2f}_dp={dp:.2f}_di={di:.2f}_dd={dd:.2f}.png'))
            plt.close()


if __name__ == "__main__":
    # Path to your CARLA server executable
    if not os.path.exists(CARLA_PATH):
        print(f"CARLA executable not found at {CARLA_PATH}. Please check the path.")
        exit(1)
    carla_path = CARLA_PATH

    # Start CARLA as a subprocess (off-screen mode example)
    carla_process = subprocess.Popen(
        [carla_path, "-RenderOffScreen", "-carla-port=2000", "-carla-map=Town12"
        #  "-quality-level=<Depends on your pc>"
         ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    try:
        # Wait for CARLA to start up
        time.sleep(30)  # Adjust as needed

        pygame.init()
        pygame.display.set_mode((1280, 720))
        test_throttle_control_2()
        pygame.quit()
    finally:
        carla_process.terminate()  # Windows
        proc_list = psutil.process_iter(['pid', 'name'])
        for proc in proc_list:
            # Check your task manager for the exact name
            if proc.info['name'] == 'CarlaUE4-Win64-Shipping.exe':
                proc.terminate()