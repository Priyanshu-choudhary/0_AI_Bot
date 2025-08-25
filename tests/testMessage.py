import serial
import time
# Adjust to your port & baudrate
ser = serial.Serial("/dev/ttyTHS1", 115200, timeout=1)  # or COMx on Windows

print("Listening for raw data... (Ctrl+C to stop)")

while True:
    data = ser.read(4)  # read up to 32 bytes
    if data:
	    byte_value = data[1]/57.0
	    print(byte_value)
          
