import numpy as np
import cv2
import glob
import os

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

def calibrate_camera(chessboard_size=(9, 6), square_size=0.025, save_dir='calibration_images'):
    # Prepare object points (0,0,0), (1,0,0), ..., (8,5,0)
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

    # Arrays to store object points and image points
    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane

    # Create directory for saving calibration images
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Initialize camera
    cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    image_count = 0
    required_images = 20  # Number of calibration images needed

    print(f"Capture {required_images} images of the chessboard from different angles")
    print("Press 's' to save image, 'q' to quit")

    while image_count < required_images:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret_cb, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

        # Draw chessboard corners if found
        if ret_cb:
            cv2.drawChessboardCorners(frame, chessboard_size, corners, ret_cb)

        cv2.putText(frame, f"Captured: {image_count}/{required_images}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Camera Calibration", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and ret_cb:
            # Refine corner locations
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            objpoints.append(objp)
            imgpoints.append(corners2)

            # Save image
            image_path = os.path.join(save_dir, f"calibration_{image_count:03d}.jpg")
            cv2.imwrite(image_path, frame)
            print(f"Saved: {image_path}")
            image_count += 1
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(objpoints) < 5:
        print("Error: Not enough calibration images (need at least 5)")
        return None, None

    # Perform camera calibration
    print("\nCalculating calibration parameters...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None)

    # Print calibration results
    print("\nCamera matrix:")
    print(mtx)
    print("\nDistortion coefficients:")
    print(dist)

    # Calculate reprojection error
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        mean_error += error
    print(f"\nMean reprojection error: {mean_error / len(objpoints)}")

    return mtx, dist

if __name__ == "__main__":
    # Chessboard parameters (number of inner corners per a chessboard row and column)
    chessboard_size = (9, 6)  # Change this to match your chessboard
    square_size = 0.0245  # Size of one square in meters (change according to your chessboard)

    # Run calibration
    camera_matrix, dist_coeffs = calibrate_camera(chessboard_size, square_size)

    # Save calibration data
    if camera_matrix is not None and dist_coeffs is not None:
        np.savez("camera_calibration.npz", 
                camera_matrix=camera_matrix, 
                dist_coeffs=dist_coeffs)
        print("\nCalibration data saved to camera_calibration.npz")
