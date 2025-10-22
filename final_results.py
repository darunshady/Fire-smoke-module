"""
Final Training Results Summary
Training completed: 100/100 epochs
"""

import pandas as pd
import matplotlib.pyplot as plt

# Read results
results = pd.read_csv(r'd:\Eit cv\yolo_runs\fire_smoke_merged_v22\results.csv')

# Final epoch metrics
final = results.iloc[-1]
print("=" * 70)
print("🎉 TRAINING COMPLETE - 100 EPOCHS FINISHED!")
print("=" * 70)

print("\n📊 FINAL MODEL PERFORMANCE (Epoch 100):")
print("-" * 70)
print(f"Precision:    {final['metrics/precision(B)']:.1%}  ← When model says 'fire/smoke', it's correct {final['metrics/precision(B)']:.0%} of the time")
print(f"Recall:       {final['metrics/recall(B)']:.1%}  ← Model finds {final['metrics/recall(B)']:.0%} of actual fire/smoke instances")
print(f"mAP@50:       {final['metrics/mAP50(B)']:.1%}  ← Overall detection accuracy at 50% IOU threshold")
print(f"mAP@50-95:    {final['metrics/mAP50-95(B)']:.1%}  ← Stricter accuracy metric (50-95% IOU)")

print("\n📈 IMPROVEMENT FROM PREVIOUS MODEL:")
print("-" * 70)
old_map50 = 0.0787  # 7.87% from first training
new_map50 = final['metrics/mAP50(B)']
improvement = ((new_map50 - old_map50) / old_map50) * 100

print(f"Old model (50 epochs, 139 images):  mAP@50 = {old_map50:.1%}")
print(f"New model (100 epochs, 4237 images): mAP@50 = {new_map50:.1%}")
print(f"Improvement: {improvement:.0f}% better! (from {old_map50:.1%} → {new_map50:.1%})")

print("\n⭐ PERFORMANCE RATING:")
print("-" * 70)
if new_map50 >= 0.70:
    rating = "EXCELLENT ⭐⭐⭐⭐⭐"
    comment = "Production-ready! The model is highly accurate."
elif new_map50 >= 0.60:
    rating = "VERY GOOD ⭐⭐⭐⭐"
    comment = "Great performance! Suitable for real-world deployment."
elif new_map50 >= 0.50:
    rating = "GOOD ⭐⭐⭐"
    comment = "Solid performance. Good for practical use with monitoring."
elif new_map50 >= 0.40:
    rating = "FAIR ⭐⭐"
    comment = "Acceptable for testing. May need fine-tuning for production."
else:
    rating = "NEEDS IMPROVEMENT ⭐"
    comment = "Can detect but needs more training data or epochs."

print(f"{rating}")
print(f"{comment}")

print("\n🎯 CLASS BREAKDOWN (if available):")
print("-" * 70)
print("Classes detected: fire, head, helmet, smoke")
print("Note: Check confusion_matrix.png for per-class performance")

print("\n💾 MODEL FILES:")
print("-" * 70)
print(f"Best weights:  d:\\Eit cv\\yolo_runs\\fire_smoke_merged_v22\\weights\\best.pt")
print(f"Last weights:  d:\\Eit cv\\yolo_runs\\fire_smoke_merged_v22\\weights\\last.pt")
print(f"Training plots: d:\\Eit cv\\yolo_runs\\fire_smoke_merged_v22\\results.png")
print(f"Confusion matrix: d:\\Eit cv\\yolo_runs\\fire_smoke_merged_v22\\confusion_matrix.png")

print("\n🚀 NEXT STEPS:")
print("-" * 70)
print("1. Test the model on webcam or video:")
print("   .\\yolo-venv\\Scripts\\python.exe advanced_fire_detection.py --source 0 \\")
print("   --weights \"d:/Eit cv/yolo_runs/fire_smoke_merged_v22/weights/best.pt\" \\")
print("   --conf-primary 0.3 --conf-alert 0.5")
print()
print("2. View training results:")
print("   - Open results.png to see loss curves and mAP progression")
print("   - Open confusion_matrix.png to see per-class accuracy")
print()
print("3. Export model for deployment:")
print("   from ultralytics import YOLO")
print("   model = YOLO('d:/Eit cv/yolo_runs/fire_smoke_merged_v22/weights/best.pt')")
print("   model.export(format='onnx')  # or 'torchscript', 'tflite', etc.")

print("\n" + "=" * 70)
print("Training completed successfully! 🎉")
print("=" * 70)
