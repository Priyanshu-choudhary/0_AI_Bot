import cv2
import os
import time
from datetime import datetime
import sys
import termios
import tty
import select
import threading

# Configuration
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
DATASET_DIR = "collision_avoidance_dataset"
BLOCKED_DIR = os.path.join(DATASET_DIR, "blocked")
SAFE_DIR = os.path.join(DATASET_DIR, "safe")

# Create directories if they don't exist
os.makedirs(BLOCKED_DIR, exist_ok=True)
os.makedirs(SAFE_DIR, exist_ok=True)

# Counters
blocked_count = len(os.listdir(BLOCKED_DIR)) if os.path.exists(BLOCKED_DIR) else 0
safe_count = len(os.listdir(SAFE_DIR)) if os.path.exists(SAFE_DIR) else 0

def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=PREVIEW_WIDTH,
    display_height=PREVIEW_HEIGHT,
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

class CameraThread(threading.Thread):
    def __init__(self):
        threading.Thread.__init__(self)
        self.cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)
        self.running = True
        self.current_frame = None
        self.window_name = "JetBot Camera Preview (Press 'Q' in terminal to quit)"
        self.start()

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame.copy()
                # Add counter text to preview
                cv2.putText(frame, f"Blocked: {blocked_count}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, f"Safe: {safe_count}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(self.window_name, frame)
                cv2.waitKey(1)
        self.cap.release()
        cv2.destroyAllWindows()

def get_key():
    """Get a single key press without requiring Enter (works over SSH)"""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
        if rlist:
            key = sys.stdin.read(1)
        else:
            key = ''
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return key

def print_status():
    """Print current status with counters"""
    os.system('clear')  # Clear terminal
    print("\n=== JetBot Dataset Collector ===")
    print(f"Blocked images: {blocked_count}")
    print(f"Safe images: {safe_count}")
    print("\nOptions:")
    print("  [B] - Capture BLOCKED path image")
    print("  [S] - Capture SAFE path image")
    print("  [Q] - Quit program")
    print("\nWaiting for command...")

def capture_image(camera_thread, label):
    """Capture and save image with the given label"""
    global blocked_count, safe_count
    
    if camera_thread.current_frame is None:
        print("Camera not ready yet")
        return
    
    # Get the current frame
    frame = camera_thread.current_frame.copy()
    
    # Resize to 224x224 for ResNet18
    resized = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{timestamp}.jpg"
    
    # Save to appropriate directory
    if label == "blocked":
        save_path = os.path.join(BLOCKED_DIR, filename)
        blocked_count += 1
    else:
        save_path = os.path.join(SAFE_DIR, filename)
        safe_count += 1
    
    cv2.imwrite(save_path, resized)
    print(f"\nSaved {save_path}")
    time.sleep(0.3)  # Small delay for visual feedback

def main():
    # Initialize camera in separate thread
    camera_thread = CameraThread()
    time.sleep(2)  # Allow camera to warm up
    
    print_status()
    
    try:
        while camera_thread.running:
            key = get_key().lower()
            
            if key == 'b':
                capture_image(camera_thread, "blocked")
                print_status()
            elif key == 's':
                capture_image(camera_thread, "safe")
                print_status()
            elif key == 'q':
                camera_thread.running = False
                break
                
    except KeyboardInterrupt:
        camera_thread.running = False
    
    camera_thread.join()
    print("\nDataset collection complete")
    print(f"Final counts - Blocked: {blocked_count}, Safe: {safe_count}")

if __name__ == "__main__":
    main()
