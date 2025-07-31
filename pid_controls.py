class PIDThrottleTargetSpeed:
    def __init__(self, init_speed=0.0, target_speed=30.0, up_p=0.8, up_i=0.01, up_d=0.9, down_p=0.8, down_i=0.7, down_d=0.9):
        self.target_speed = init_speed
        self.up_p = up_p
        self.up_i = up_i
        self.up_d = up_d
        self.down_p = down_p
        self.down_i = down_i
        self.down_d = down_d
        self.previous_error = 0.0
        self.integral = 0.0
        self.previous_throttle = 0.0
        self.throttle_ramp = 0.8
        self.mode = 'up'
        self.integral_threshold = 3.0
        self.set_target_speed(target_speed)
    
    def compute_throttle(self, current_speed):
        error = self.target_speed - current_speed
        if abs(error) < self.integral_threshold:
            self.integral += error
        derivative = error - self.previous_error

        if current_speed < 1.0 or self.mode == 'down':
            self.throttle_ramp = 0.1
        else:
            self.throttle_ramp = 0.03
        
        if self.mode == 'up':
            raw_throttle = self.up_p * error + self.up_i * self.integral + self.up_d * derivative
        else:
            raw_throttle = self.down_p * error + self.down_i * self.integral + self.down_d * derivative

        throttle = min(self.previous_throttle + self.throttle_ramp, raw_throttle)
        throttle = max(0.0, min(1.0, throttle))
        self.previous_error = error
        self.previous_throttle = throttle
        return throttle
    
    def set_target_speed(self, target_speed):
        if target_speed < self.target_speed:
            self.mode = 'down'
            self.integral_threshold = 1.0
        else:
            self.mode = 'up'
            self.integral_threshold = 3.0
        self.target_speed = target_speed
        self.integral = 0.0
        # diff = target_speed - init_speed
        # self.attention_threshold = diff * 0.2


