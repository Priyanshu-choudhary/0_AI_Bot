import serial
import time
import math
from dataclasses import dataclass
from typing import Tuple

@dataclass
class RobotParameters:
    """Physical parameters of the robot"""
    wheel_radius: float = 0.065  # meters
    wheel_base: float = 0.13   # meters (distance between wheels)
    max_speed: float = 0.1     # m/s
    max_omega: float = 1.0      # rad/s
    min_pwm: int = 25           # Minimum PWM value to overcome friction

class MotorController:
    """Low-level motor control handling serial communication"""
    def __init__(self, port: str, baudrate: int = 9600):
        self.serial_port = port
        self.baudrate = baudrate
        self.ser = None
        self.START_BYTE = 0xAA
        
    def connect(self):
        """Establish serial connection"""
        try:
            self.ser = serial.Serial(self.serial_port, self.baudrate, timeout=1)
            time.sleep(2)  # Wait for Arduino to initialize
            print(f"Connected to {self.serial_port}")
            return True
        except serial.SerialException as e:
            print(f"Connection failed: {e}")
            return False
    
    def disconnect(self):
        """Close serial connection"""
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("Serial connection closed")
    
    def send_raw_command(self, direction: int, speed_left: int, speed_right: int):
        """Send raw motor commands to the hardware"""
        if not self.ser or not self.ser.is_open:
            print("Serial port not connected")
            return False
        
        try:
            cmd = bytearray([self.START_BYTE, direction, speed_left, speed_right])
            self.ser.write(cmd)
            return True
        except Exception as e:
            print(f"Command failed: {e}")
            return False
    
    def stop(self):
        """Immediately stop all motors"""
        self.send_raw_command(0, 0, 0)

class DifferentialDriveController:
    """Mid-level controller that converts velocity commands to motor speeds"""
    def __init__(self, motor_controller: MotorController, params: RobotParameters):
        self.mc = motor_controller
        self.params = params
        
    def set_velocity(self, linear: float, angular: float):
        """
        Set robot velocity using differential drive kinematics
        :param linear: Linear velocity (m/s)
        :param angular: Angular velocity (rad/s)
        """
        # Convert to wheel velocities
        v_left = linear - (angular * self.params.wheel_base) / 2
        v_right = linear + (angular * self.params.wheel_base) / 2
        
        # Convert to PWM values (0-255)
        pwm_left = self._velocity_to_pwm(v_left)
        pwm_right = self._velocity_to_pwm(v_right)
        
        # Determine direction (5 = differential forward, 6 = differential backward)
        direction = 5 if linear >= 0 else 6
        
        # Send command
        self.mc.send_raw_command(direction, pwm_left, pwm_right)
    
    def _velocity_to_pwm(self, velocity: float) -> int:
        """Convert m/s velocity to PWM value (0-255) with deadband compensation"""
        max_wheel_speed = self.params.max_speed + (self.params.max_omega * self.params.wheel_base) / 2
        if abs(velocity) < 0.001:  # Deadband threshold
            return 0
        
        # Scale velocity to PWM range with minimum threshold
        pwm = int((abs(velocity) / max_wheel_speed) * (255 - self.params.min_pwm)) + self.params.min_pwm
        return min(max(pwm, self.params.min_pwm), 255)

class RobotNavigation:
    """High-level navigation controller"""
    def __init__(self, drive_controller: DifferentialDriveController):
        self.dc = drive_controller
        self.current_pose = (0, 0, 0)  # x, y, theta
        
    def move_distance(self, distance: float, speed: float = 0.3):
        """
        Move robot straight for specified distance
        :param distance: Distance in meters (positive = forward, negative = backward)
        :param speed: Movement speed (absolute value)
        """
        if abs(speed) > self.dc.params.max_speed:
            speed = math.copysign(self.dc.params.max_speed, speed)
        
        duration = abs(distance / speed)
        self.dc.set_velocity(speed, 0)
        time.sleep(duration)
        self.dc.set_velocity(0, 0)
        
        # Update pose (simplified)
        dx = distance * math.cos(self.current_pose[2])
        dy = distance * math.sin(self.current_pose[2])
        self.current_pose = (
            self.current_pose[0] + dx,
            self.current_pose[1] + dy,
            self.current_pose[2]
        )
    
    def rotate_angle(self, angle: float, omega: float = 1.0):
        """
        Rotate robot by specified angle
        :param angle: Angle in radians (positive = CCW, negative = CW)
        :param omega: Angular speed (absolute value)
        """
        if abs(omega) > self.dc.params.max_omega:
            omega = math.copysign(self.dc.params.max_omega, omega)
        
        duration = abs(angle / omega)
        self.dc.set_velocity(0, omega)
        time.sleep(duration)
        self.dc.set_velocity(0, 0)
        
        # Update pose
        self.current_pose = (
            self.current_pose[0],
            self.current_pose[1],
            self.current_pose[2] + angle
        )
    
    def get_pose(self) -> Tuple[float, float, float]:
        """Get current estimated pose (x, y, theta)"""
        return self.current_pose

class RobotSystem:
    """
    Facade pattern implementation for simplified robot control
    Manages all subsystems and provides high-level interface
    """
    def __init__(self, port: str = 'COM12'):
        self.params = RobotParameters()
        self.motor_controller = MotorController(port)
        self.drive_controller = DifferentialDriveController(self.motor_controller, self.params)
        self.navigation = RobotNavigation(self.drive_controller)
        self._current_speed = 0.0
        self._current_omega = 0.0

    def connect(self) -> bool:
        """Connect to the robot hardware"""
        return self.motor_controller.connect()

    def disconnect(self):
        """Disconnect from the robot hardware"""
        self.stop()
        self.motor_controller.disconnect()

    def stop(self):
        """Immediately stop all movement"""
        self._current_speed = 0.0
        self._current_omega = 0.0
        self.motor_controller.stop()

    def set_speed(self, linear: float, angular: float = 0.0):
        """
        Set movement speed directly
        :param linear: Linear velocity in m/s (positive forward, negative backward)
        :param angular: Angular velocity in rad/s (positive CCW, negative CW)
        """
        self._current_speed = linear
        self._current_omega = angular
        self.drive_controller.set_velocity(linear, angular)

    def move_forward(self, distance: float, speed: float = None):
        """
        Move forward specified distance
        :param distance: Distance in meters
        :param speed: Speed in m/s (None uses current speed)
        """
        if speed is not None:
            self._current_speed = speed
        self.navigation.move_distance(distance, self._current_speed)

    def move_backward(self, distance: float, speed: float = None):
        """
        Move backward specified distance
        :param distance: Distance in meters
        :param speed: Speed in m/s (None uses current speed)
        """
        if speed is not None:
            self._current_speed = -abs(speed)
        self.navigation.move_distance(-distance, abs(self._current_speed))

    def rotate(self, angle: float, omega: float = None):
        """
        Rotate by specified angle
        :param angle: Angle in radians (positive CCW, negative CW)
        :param omega: Angular speed in rad/s (None uses current omega)
        """
        if omega is not None:
            self._current_omega = omega
        self.navigation.rotate_angle(angle, abs(self._current_omega))

    def get_position(self) -> Tuple[float, float, float]:
        """Get current estimated position (x, y, theta)"""
        return self.navigation.get_pose()

    def get_current_speed(self) -> Tuple[float, float]:
        """Get current speed settings (linear, angular)"""
        return (self._current_speed, self._current_omega)

# Example usage
if __name__ == "__main__":
    robot = RobotSystem('COM12')
    
    if not robot.connect():
        exit(1)
    
    try:
        # Set base speed (m/s) and rotation rate (rad/s)
        robot.set_speed(0.2, 0.5)  # 0.2 m/s forward, 0.5 rad/s rotation
        
        # Movement examples
        print("Moving forward 1 meter")
        robot.move_forward(1.0)
        
        print("Rotating 90 degrees CCW")
        robot.rotate(math.pi/2)
        
        print("Moving backward 0.5 meters")
        robot.move_backward(0.5)
        
        print("Rotating -45 degrees CW")
        robot.rotate(-math.pi/4)
        
        # Direct velocity control example
        print("Moving in a curve")
        robot.set_speed(0.2, 0.3)  # Forward while turning
        time.sleep(3)
        robot.stop()
        
        print("Final position:", robot.get_position())
        
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        robot.disconnect()