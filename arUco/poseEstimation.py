import cv2
import cv2.aruco as aruco
import numpy as np

# Load left camera intrinsics
fs = cv2.FileStorage("/mnt/usbdrive/jetson-home/camera/calibration_data/intrinsics.yml", cv2.FILE_STORAGE_READ)
camera_matrix = fs.getNode("mtx_l").mat()
dist_coeffs = fs.getNode("dist_l").mat()
fs.release()

# Marker real-world length in meters (adjust as needed)
marker_length = 0.19  # 5 cm

# GStreamer camera setup
def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=1280,
    display_height=720,
    framerate=5,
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

cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_7X7_1000)
parameters = aruco.DetectorParameters_create()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
#    cv2.imshow("Jetson CSI Camera", frame)
    if ids is not None:
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, marker_length, camera_matrix, dist_coeffs)
        for i in range(len(ids)):
            print(f"\nMarker ID: {ids[i][0]}")
            print(f"Rotation Vector (rvec):\n{rvecs[i][0]}")
            print(f"Translation Vector (tvec):\n{tvecs[i][0]}")
            # Optional: Convert to distance
            distance = np.linalg.norm(tvecs[i][0])
            print(f"Distance to marker: {distance:.2f} meters")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
