import torch
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
import numpy as np

# === GStreamer CSI camera pipeline function ===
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

# === Load your trained model ===
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(512, 2)
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# === Preprocessing (same as training) ===
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

class_names = ['blocked', 'safe']  # Update if class order is reversed

# === Open CSI camera using GStreamer pipeline ===
cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)

if not cap.isOpened():
    print("🚫 Error: Unable to open CSI camera via GStreamer")
    exit()

print("🎥 CSI camera stream started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame from camera.")
        break

    # Preprocess the frame
    input_image = transform(frame).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_image)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        confidence, predicted = torch.max(probs, dim=0)

    # Overlay label and confidence
    label_text = f'{class_names[predicted]} ({confidence.item():.2f})'
    cv2.putText(frame, label_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    
    cv2.imshow("JetBot CSI Inference", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

