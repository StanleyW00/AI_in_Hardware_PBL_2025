import random
random.seed(11)
import carla


class CarlaWorld:
    def __init__(self, map=None, carla_port=2000, tm_port=8000, weather=carla.WeatherParameters.WetCloudySunset):
        self.client = carla.Client('localhost', carla_port)
        self.client.set_timeout(10.0)
        print(self.client.get_available_maps())
        if map:
            self.world = self.client.load_world(map)
        else:
            self.world = self.client.get_world()
        self.world.set_weather(weather)
        self.traffic_manager = self.client.get_trafficmanager(tm_port)
        self.traffic_manager.set_synchronous_mode(True)

        # Set world settings for synchronous mode
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        self.world.apply_settings(settings)

        self.blueprint_library = self.world.get_blueprint_library()

        print(f"Connected to CARLA server. Map: {self.world.get_map().name}")

        self.ego_vehicle = None
        self.other_vehicles = []
    
    def get_world(self):
        return self.world
    
    def set_world(self, world_name):
        self.world = self.client.load_world(world_name)
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        self.world.apply_settings(settings)

        self.ego_vehicle = None
        self.other_vehicles = []
        return self.world
    
    def spawn_ego_vehicle(self, vehicle_type='vehicle.audi.etron', spawn_point=None):
        vehicle_bp = self.blueprint_library.find(vehicle_type)
        if spawn_point is None:
            spawn_points = self.world.get_map().get_spawn_points()
            spawn_point = spawn_points[0] if spawn_points else None
        
        if spawn_point:
            self.ego_vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
            self.ego_vehicle.set_autopilot(False)
            self.world.tick() # Vehicle location is only updated after a tick
            print(f"Ego vehicle {vehicle_type} spawned at {spawn_point.location}.")
        else:
            print("No valid spawn point available.")
    
    def spawn_other_vehicles(self, count=50):
        vehicle_blueprints = self.blueprint_library.filter('*vehicle*')
        spawn_points = self.world.get_map().get_spawn_points()
        count = 0

        for _ in range(count):
            bp = random.choice(vehicle_blueprints)
            pt = random.choice(spawn_points)
            vehicle = self.world.try_spawn_actor(bp, pt)
            if vehicle:
                vehicle.set_autopilot(True, self.traffic_manager.get_port())
                self.other_vehicles.append(vehicle)
                count += 1
        
        print(f"Spawned {count} other vehicles.")
    
    def spawn_vehicle_in_front(self, vehicle_type='vehicle.audi.etron', distance=10):
        ego_vehicle = self.ego_vehicle
        if not ego_vehicle:
            print("No ego vehicle found.")
            return None
        
        location = ego_vehicle.get_location()
        print(f"Ego vehicle location: {location}")
        transform = ego_vehicle.get_transform()
        forward_vector = transform.get_forward_vector()
        spawn_location = location + forward_vector * distance
        print(f"Forward vector: {forward_vector}, Spawn location: {spawn_location}")
        spawn_rotation = transform.rotation
        spawn_transform = carla.Transform(spawn_location, spawn_rotation)
        vehicle_bp = self.blueprint_library.find(vehicle_type)
        vehicle = self.world.spawn_actor(vehicle_bp, spawn_transform)
        if vehicle:
            vehicle.set_autopilot(True, self.traffic_manager.get_port())
            print(f"Vehicle {vehicle_type} spawned in front of ego vehicle at {spawn_location}.")
            return vehicle
        else:
            print(f"Failed to spawn vehicle {vehicle_type} in front of ego vehicle.")
            return None
    
    def spawn_camera(self, vehicle, camera_type='sensor.camera.rgb', transform=None):
        if not vehicle:
            print("No vehicle provided for camera spawn.")
            return None
        
        camera_bp = self.blueprint_library.find(camera_type)
        camera_bp.set_attribute('image_size_x', '1280')
        camera_bp.set_attribute('image_size_y', '720')
        camera_bp.set_attribute('sensor_tick', '0.05')
        camera_bp.set_attribute('fov', '90')
        if not transform:
            transform = carla.Transform(carla.Location(x=1.5, y=0, z=1.7), 
                                       carla.Rotation(pitch=0, yaw=0, roll=0))
        
        camera = self.world.spawn_actor(camera_bp, transform, attach_to=vehicle)
        if camera:
            print(f"Camera {camera_type} spawned and attached to vehicle {vehicle.id}.")
            return camera
        return None
    
    def set_manual_control(self, vehicle):
        if vehicle:
            vehicle.set_autopilot(False)
            print(f"Manual control set for vehicle {vehicle.id}.")
        else:
            print("No vehicle provided for manual control.")
    
    def set_autopilot(self, vehicle):
        if vehicle:
            vehicle.set_autopilot(True, self.traffic_manager.get_port())
            print(f"Autopilot set for vehicle {vehicle.id}.")
        else:
            print("No vehicle provided for autopilot.")
    
    def autopilot_all_vehicles(self):
        for vehicle in self.other_vehicles:
            vehicle.set_autopilot(True, self.traffic_manager.get_port())
        print("All vehicles set to autopilot mode.")
    
    def stop_all_vehicles(self):
        for vehicle in self.other_vehicles:
            vehicle.set_autopilot(False)
        print("All vehicles stopped and autopilot disabled.")

    def clean_up(self):
        actors = self.world.get_actors()
        for actor in actors:
            if actor.is_alive:
                actor.destroy()
        print("All actors destroyed and cleaned up.")