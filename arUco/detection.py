import cv2
import cv2.aruco as aruco

# Step 1: Load your camera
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

# Initialize CSI camera
# cap = cv2.VideoCapture(gstreamer_pipeline(sensor_id=0, flip_method=0), cv2.CAP_GSTREAMER)
cap = cv2.VideoCapture(0)

# Step 2: Select the same dictionary used to print the marker
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_7X7_1000)

# Step 3: Create detector parameters (older OpenCV version)
parameters = aruco.DetectorParameters_create()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect markers (older OpenCV version)
    corners, ids, rejected = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

    # Draw the detected markers
    if ids is not None:
        aruco.drawDetectedMarkers(frame, corners, ids)

        for i, corner in enumerate(corners):
            print(f"Detected Marker ID: {ids[i][0]}")
            print(f"Corners: {corner[0]}")  # Four corner points of the marker

    cv2.imshow("ArUco Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
