import torch
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
import serial
import time
from collections import deque

# --- Constants ---
SERIAL_PORT = '/dev/ttyUSB0'
BAUDRATE = 9600
START_BYTE = 0xAA
MIN_PWM = 25  # Minimum PWM to overcome friction

# --- GStreamer Pipeline ---
def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        f"videoconvert ! video/x-raw, format=(string)BGR ! appsink"
    )

# --- Motor Control ---
class DirectMotorController:
    def __init__(self):
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
            time.sleep(2)  # Wait for Arduino
            print("✅ Motor controller initialized.")
        except Exception as e:
            print(f"🚫 Motor init error: {e}")
            self.ser = None

    def _clamp_speed(self, speed: int) -> int:
        """Ensure speed is 0-255."""
        return max(MIN_PWM, min(255, abs(speed)))

    def send_raw_command(self, direction: int, speed_left: int, speed_right: int):
        """Send command after clamping speeds."""
        if not self.ser:
            return

        try:
            cmd = bytearray([
                START_BYTE,
                direction,
                self._clamp_speed(speed_left),
                self._clamp_speed(speed_right)
            ])
            self.ser.write(cmd)
        except Exception as e:
            print(f"⚠️ Motor command failed: {e}")
            self.stop()

    def stop(self):
        """Emergency stop."""
        if self.ser:
            self.ser.write(bytearray([START_BYTE, 0, 0, 0]))

    def forward(self, speed=100):
        """Move forward (direction 5 = differential forward)."""
        self.send_raw_command(2, speed, speed)

    def rotate_left(self, speed=100):
        """Rotate left (left wheel backward, right forward)."""
        self.send_raw_command(3, speed,speed)  # Left wheel stops, right moves

    def close(self):
        """Cleanup serial connection."""
        if self.ser:
            self.stop()
            self.ser.close()

# --- Inference + Control Logic ---
class JetBotController:
    def __init__(self):
        self.motor = DirectMotorController()
        self.cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)
        self.class_names = ['blocked', 'safe']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.model = self._load_model('best_model.pth')
        self.prediction_buffer = deque(maxlen=5)  # Smoothing buffer
        self.last_state = None
        self.state_counter = 0  # Hysteresis counter

    def _load_model(self, model_path):
        try:
            model = models.resnet18(pretrained=False)
            model.fc = torch.nn.Linear(512, 2)
            model.load_state_dict(torch.load(model_path))
            model.eval().to(self.device)
            print("✅ Model loaded.")
            return model
        except Exception as e:
            print(f"🚫 Model load error: {e}")
            return None

    def _get_prediction(self, frame):
        try:
            input_tensor = self.transform(frame).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)[0]
                confidence, predicted = torch.max(probs, dim=0)
            return predicted.item(), confidence.item()
        except Exception as e:
            print(f"⚠️ Prediction error: {e}")
            return 0, 0.0  # Default to "safe" on error

    def _smooth_prediction(self, current_pred):
        self.prediction_buffer.append(current_pred)
        # Majority vote (if 3/5 predictions agree)
        if sum(self.prediction_buffer) >= 3:  # 'blocked'=1, 'safe'=0
            return 1  # Blocked
        return 0  # Safe

    def run(self):
        if not self.model or not self.cap.isOpened() or not self.motor.ser:
            print("🚫 Initialization failed. Exiting.")
            return

        print("🎥 Running. Press 'q' to quit.")
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Frame read failed.")
                    break

                # Get prediction
                pred, conf = self._get_prediction(frame)
                smoothed_pred = self._smooth_prediction(pred)

                # Hysteresis logic
                if smoothed_pred != self.last_state:
                    self.state_counter += 1
                    if self.state_counter >= 3:  # Require 3 consistent frames
                        self.last_state = smoothed_pred
                        self.state_counter = 0
                else:
                    self.state_counter = 0

                # Control motors
                if self.last_state == 1:  # Blocked
                    self.motor.forward(125)
                else:  # Safe
                    self.motor.rotate_left(150)

                # Display
                label = f"{self.class_names[smoothed_pred]} ({conf:.2f})"
                cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imshow("JetBot", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except Exception as e:
            print(f"🚨 Critical error: {e}")
        finally:
            self.motor.stop()
            self.motor.close()
            self.cap.release()
            cv2.destroyAllWindows()
            print("✅ Stopped safely.")

if __name__ == "__main__":
    controller = JetBotController()
    controller.run()
