#!/usr/bin/env python3
import serial
import threading
import time
import sys

# ===== Configuration =====
SERIAL_PORT = '/dev/ttyTHS1'
BAUD_RATE = 115200
MAX_TEST_SPEED = 70  # (0-255)

# ===== Globals =====
serial_lock = threading.Lock()
emergency_triggered = False   # <-- global flag


# ===== Movement Functions =====
def stop():
    send_motor_command(0, 0, 0)
    print("STOPPING")
    time.sleep(0.5)

def forward(speed):
    if emergency_triggered: 
        return
    speed = min(speed, MAX_TEST_SPEED)
    send_motor_command(1, speed, speed)
    print(f"FORWARD at {speed}")

def backward(speed):
    if emergency_triggered: 
        return
    speed = min(speed, MAX_TEST_SPEED)
    send_motor_command(2, speed, speed)
    print(f"BACKWARD at {speed}")

def turn_left(speed):
    if emergency_triggered: 
        return
    speed = min(speed, MAX_TEST_SPEED)
    send_motor_command(1, speed // 3, speed)
    print(f"TURN LEFT")

def turn_right(speed):
    if emergency_triggered: 
        return
    speed = min(speed, MAX_TEST_SPEED)
    send_motor_command(1, speed, speed // 3)
    print(f"TURN RIGHT")

def pivot_left(speed):
    if emergency_triggered: 
        return
    speed = min(speed, MAX_TEST_SPEED)
    send_motor_command(4, speed, speed)
    print(f"PIVOT LEFT")

def pivot_right(speed):
    if emergency_triggered: 
        return
    speed = min(speed, MAX_TEST_SPEED)
    send_motor_command(3, speed, speed)
    print(f"PIVOT RIGHT")

def gradual_acceleration():
    print("\nGRADUAL ACCELERATION TEST")
    for speed in range(0, MAX_TEST_SPEED + 1, 10):
        if emergency_triggered: 
            break
        forward(speed)
        time.sleep(0.5)
    stop()


# ===== Core Serial Command Functions =====
def send_motor_command(direction, speed_L, speed_R):
    with serial_lock:
        packet = bytes([0xAA, direction, speed_L, speed_R])
        ser.write(packet)

def set_led_brightness(brightness):
    brightness = max(0, min(brightness, 255))
    packet = bytes([0xBB, brightness, 0x00, 0x00])
    with serial_lock:
        ser.write(packet)
    print(f"LED BRIGHTNESS SET TO: {brightness}")


# ===== Emergency Monitor =====
def read_emergency_packet():
    global emergency_triggered
    while True:
        b = ser.read(1)
        if not b:
            continue
        if b[0] == 0xCC:  # emergency packet header
            rest = ser.read(3)  # 3 remaining bytes
            if len(rest) < 3:
                continue
            packet = bytes([0xCC]) + rest
            sensor_state = packet[1]  # 0 = clear, 1 = obstacle
            if sensor_state and not emergency_triggered:
                emergency_triggered = True
                stop()
                set_led_brightness(0)
                print("🚨 Emergency STOP triggered — motors locked!")


# ===== Main Test Sequence =====
def main():
    try:
        thread = threading.Thread(target=read_emergency_packet, daemon=True)
        thread.start()

        print("\n===== MOTOR + LED TEST SEQUENCE STARTING =====")
        print(f"Using {SERIAL_PORT} at {BAUD_RATE} baud\n")

        stop()  # safety first

        forward(70)
        time.sleep(10)

        backward(70)
        time.sleep(1)

        turn_left(90)
        time.sleep(1)

        turn_right(90)
        time.sleep(1)

        pivot_left(90)
        time.sleep(1)

        pivot_right(90)
        time.sleep(1)

        gradual_acceleration()

        stop()

        print("\nLED TEST:")
        set_led_brightness(128)
        time.sleep(1)
        set_led_brightness(255)
        time.sleep(1)
        set_led_brightness(0)

        print("\n===== TEST SEQUENCE COMPLETE =====")

    except KeyboardInterrupt:
        print("\nManual STOP (Ctrl+C)")
        stop()
        set_led_brightness(0)


if __name__ == "__main__":
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        main()
    except serial.SerialException as e:
        print(f"Serial port error: {e}")
        sys.exit(1)
