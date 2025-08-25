from differential_Controller import RobotSystem
import time
import math  # Don't forget to import math for pi constant

def main():
    robot = RobotSystem(port='/dev/ttyUSB0')
    
    if not robot.connect():
        exit(1)

    try:
         print("Testing direct speed control...")
         robot.set_speed(0.05, -0.1)  # Move forward while turning slowly
  
         time.sleep(1)
         robot.stop()
         print("Direct speed test completed")

#        print("Testing turning movements...")
#        robot.rotate(math.pi/2, omega=0.5)  # 90° turn at 0.5rad/s
#        print("Precise movement test completed")

    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"Error during test: {e}")
    finally:
        robot.stop()
        robot.disconnect()
        print("Robot disconnected")

if __name__ == "__main__":
    main()
