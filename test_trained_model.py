"""
Test your trained YOLOv8 fire/smoke detection model

This script:
1. Loads your trained model weights
2. Shows final training metrics
3. Tests detection on a sample validation image
4. Provides instructions for using the model with your advanced_fire_detection.py script
"""

from ultralytics import YOLO
import cv2
import os

# Path to your trained model
MODEL_PATH = r'd:/Eit cv/yolo_runs/fire_smoke_custom2/weights/best.pt'
VALIDATION_IMAGES = r'd:/Eit cv/valid/images'

def show_training_summary():
    """Display training summary and metrics"""
    print("=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    
    # Read last line of results
    results_file = r'd:/Eit cv/yolo_runs/fire_smoke_custom2/results.csv'
    with open(results_file, 'r') as f:
        lines = f.readlines()
        header = lines[0].strip().split(',')
        last_epoch = lines[-1].strip().split(',')
    
    metrics = dict(zip(header, last_epoch))
    
    print(f"\nFinal Epoch: {metrics['epoch']}/50")
    print(f"\nKey Metrics:")
    print(f"  Precision: {float(metrics['metrics/precision(B)']):.2%}")
    print(f"  Recall: {float(metrics['metrics/recall(B)']):.2%}")
    print(f"  mAP@50: {float(metrics['metrics/mAP50(B)']):.2%}")
    print(f"  mAP@50-95: {float(metrics['metrics/mAP50-95(B)']):.2%}")
    
    print("\n" + "=" * 60)
    print("INTERPRETATION:")
    print("=" * 60)
    
    precision = float(metrics['metrics/precision(B)'])
    recall = float(metrics['metrics/recall(B)'])
    map50 = float(metrics['metrics/mAP50(B)'])
    
    if map50 < 0.10:
        print("⚠️  LOW Performance (mAP@50 < 10%)")
        print("   The model struggled to learn from this dataset.")
        print("   Possible reasons:")
        print("   - Dataset too small (139 train images)")
        print("   - Images need better quality or more variety")
        print("   - May need more training epochs (try 100-200)")
        print("   - Consider data augmentation or a larger dataset")
    elif map50 < 0.30:
        print("⚠️  MODERATE Performance (mAP@50: 10-30%)")
        print("   The model learned some patterns but needs improvement.")
        print("   Recommendations:")
        print("   - Train longer (100+ epochs)")
        print("   - Add more diverse training images")
        print("   - Check if bounding box labels are accurate")
    elif map50 < 0.50:
        print("✅ FAIR Performance (mAP@50: 30-50%)")
        print("   The model can detect fire/smoke with moderate accuracy.")
        print("   Good for testing, but can be improved with:")
        print("   - More training data")
        print("   - Longer training (100+ epochs)")
    else:
        print("🎉 GOOD Performance (mAP@50 > 50%)")
        print("   The model should detect fire/smoke reasonably well!")
        print("   Can be used for real-world testing.")
    
    print(f"\nPrecision ({precision:.1%}): When model says 'fire/smoke', it's correct {precision:.0%} of the time")
    print(f"Recall ({recall:.1%}): Model finds {recall:.0%} of actual fire/smoke instances")
    print()

def test_on_sample_image():
    """Test detection on a sample validation image"""
    print("=" * 60)
    print("TESTING ON SAMPLE IMAGE")
    print("=" * 60)
    
    model = YOLO(MODEL_PATH)
    
    # Get first validation image
    val_images = [f for f in os.listdir(VALIDATION_IMAGES) if f.endswith(('.jpg', '.png', '.jpeg'))]
    if not val_images:
        print("⚠️  No validation images found!")
        return
    
    test_image_path = os.path.join(VALIDATION_IMAGES, val_images[0])
    print(f"\nTesting on: {val_images[0]}")
    
    # Run inference
    results = model.predict(test_image_path, conf=0.25, device=0)
    
    # Display results
    if len(results[0].boxes) > 0:
        print(f"\n✅ DETECTED {len(results[0].boxes)} object(s)!")
        for i, box in enumerate(results[0].boxes):
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            print(f"  {i+1}. {label} - Confidence: {conf:.2%}")
    else:
        print("\n❌ No detections (confidence threshold: 25%)")
        print("   Try lowering conf threshold or check if image has fire/smoke")
    
    # Save annotated image
    output_path = r'd:/Eit cv/test_detection_output.jpg'
    annotated = results[0].plot()
    cv2.imwrite(output_path, annotated)
    print(f"\n📸 Annotated image saved to: {output_path}")
    print()

def show_usage_instructions():
    """Show how to use the model with the detection script"""
    print("=" * 60)
    print("HOW TO USE YOUR TRAINED MODEL")
    print("=" * 60)
    
    print("\n1. Update advanced_fire_detection.py to use your trained model:")
    print(f"   Change MODEL_WEIGHTS_PATH to:")
    print(f'   MODEL_WEIGHTS_PATH = r"{MODEL_PATH}"')
    
    print("\n2. Run the detection script with your webcam:")
    print("   .\\yolo-venv\\Scripts\\python.exe advanced_fire_detection.py --source 0 --weights", end='')
    print(f' "{MODEL_PATH}" --conf-primary 0.25 --conf-alert 0.5')
    
    print("\n3. Or test on a video file:")
    print("   .\\yolo-venv\\Scripts\\python.exe advanced_fire_detection.py --source", end='')
    print(' "path/to/video.mp4" --weights', end='')
    print(f' "{MODEL_PATH}"')
    
    print("\n4. View training plots and confusion matrix:")
    print("   - Confusion Matrix: d:/Eit cv/yolo_runs/fire_smoke_custom2/confusion_matrix.png")
    print("   - Training Curves: d:/Eit cv/yolo_runs/fire_smoke_custom2/results.png")
    print("   - Precision/Recall: d:/Eit cv/yolo_runs/fire_smoke_custom2/BoxPR_curve.png")
    print()

if __name__ == '__main__':
    print("\n🔥 FIRE/SMOKE DETECTION MODEL - TRAINING COMPLETE! 🔥\n")
    
    show_training_summary()
    test_on_sample_image()
    show_usage_instructions()
    
    print("=" * 60)
    print("Next Steps:")
    print("=" * 60)
    print("1. Open the confusion matrix and results plots to analyze performance")
    print("2. Test the model on webcam or video files")
    print("3. If performance is low, consider training longer or adding more data")
    print("4. Adjust confidence thresholds based on your use case")
    print("=" * 60)
