"""
Simple Fire/Smoke Detection Test
Using your trained YOLOv8 model with Logitech camera
"""

from ultralytics import YOLO
import cv2

# Load your trained model
print("Loading model...")
model = YOLO(r"d:\Eit cv\yolo_runs\fire_smoke_merged_v22\weights\best.pt")
print("Model loaded successfully!")

# Open camera
print("Opening Logitech camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot access camera!")
    exit()

print("Camera opened successfully!")
print("Press 'q' to quit")
print("=" * 50)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read frame from camera")
        break
    
    frame_count += 1
    
    # Run detection every frame - only detect fire and smoke classes (0=fire, 3=smoke)
    results = model.predict(frame, conf=0.5, device='cpu', verbose=False, classes=[0, 3])
    
    # Draw results
    annotated = results[0].plot()
    
    # Display detections in console
    if len(results[0].boxes) > 0:
        print(f"\nFrame {frame_count} - Detected:")
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            print(f"  - {label}: {conf:.1%} {'🔥 ALERT!' if conf > 0.7 else ''}")
    
    # Show frame
    cv2.imshow("Fire/Smoke Detection - Press 'q' to quit", annotated)
    
    # Check for quit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("\nDetection stopped.")
