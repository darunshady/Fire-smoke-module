import cv2

print("Searching for available cameras...")
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"✓ Camera {i}: Found")
        cap.release()
    else:
        print(f"✗ Camera {i}: Not found")
