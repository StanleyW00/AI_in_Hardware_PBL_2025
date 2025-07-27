class PIDThrottleTargetSpeed:
    def __init__(self, init_speed=0.0, target_speed=30.0, up_p=0.8, up_i=0.01, up_d=0.9, down_p=0.8, down_i=0.7, down_d=0.9):
        self.init_speed = init_speed
        self.target_speed = 0.0
        self.up_p = up_p
        self.up_i = up_i
        self.up_d = up_d
        self.down_p = down_p
        self.down_i = down_i
        self.down_d = down_d
        self.previous_error = 0.0
        self.integral = 0.0
        self.mode = 'up'
        self.set_target_speed(target_speed)
    
    def compute_throttle(self, current_speed):
        error = self.target_speed - current_speed
        self.integral += error
        derivative = error - self.previous_error
        
        if self.mode == 'up':
            throttle = self.up_p * error + self.up_i * self.integral + self.up_d * derivative
        else:
            throttle = self.down_p * error + self.down_i * self.integral + self.down_d * derivative

        throttle = max(0.0, min(throttle, 1.0))
        self.previous_error = error
        return throttle
    
    def set_target_speed(self, target_speed):
        if target_speed < self.target_speed:
            self.mode = 'down'
        else:
            self.mode = 'up'
        self.target_speed = target_speed
        self.integral = 0.0


