import os
import shutil
from pathlib import Path

# Paths
source_base = r"d:\fire-large-dataset.yolov8"
dest_base = r"d:\Eit cv"

# Class mapping: Fire (2->0), Smoke (4->1)
class_mapping = {2: 0, 4: 1}

def extract_and_merge(split):
    """Extract fire/smoke labels and copy images to destination"""
    source_labels = Path(source_base) / split / "labels"
    source_images = Path(source_base) / split / "images"
    dest_labels = Path(dest_base) / split / "labels"
    dest_images = Path(dest_base) / split / "images"
    
    # Ensure destination folders exist
    dest_labels.mkdir(parents=True, exist_ok=True)
    dest_images.mkdir(parents=True, exist_ok=True)
    
    copied_count = 0
    fire_count = 0
    smoke_count = 0
    
    for label_file in source_labels.glob("*.txt"):
        # Read and filter labels
        filtered_lines = []
        has_fire_smoke = False
        
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                
                class_id = int(parts[0])
                
                # Check if Fire (2) or Smoke (4)
                if class_id in class_mapping:
                    has_fire_smoke = True
                    # Remap class: Fire 2->0, Smoke 4->1
                    new_class = class_mapping[class_id]
                    filtered_lines.append(f"{new_class} {' '.join(parts[1:])}\n")
                    
                    if new_class == 0:
                        fire_count += 1
                    else:
                        smoke_count += 1
        
        # Only copy if we found fire/smoke labels
        if has_fire_smoke:
            # Find corresponding image
            image_name = label_file.stem
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                source_img = source_images / f"{image_name}{ext}"
                if source_img.exists():
                    # Copy image
                    dest_img = dest_images / source_img.name
                    shutil.copy2(source_img, dest_img)
                    
                    # Write filtered labels
                    dest_label = dest_labels / label_file.name
                    with open(dest_label, 'w') as f:
                        f.writelines(filtered_lines)
                    
                    copied_count += 1
                    break
    
    print(f"{split.upper()}: Copied {copied_count} images ({fire_count} fire, {smoke_count} smoke instances)")
    return copied_count, fire_count, smoke_count

# Process train and valid splits
print("Extracting and merging fire/smoke data from new dataset...")
print("=" * 60)

train_imgs, train_fire, train_smoke = extract_and_merge("train")
valid_imgs, valid_fire, valid_smoke = extract_and_merge("valid")

print("=" * 60)
print(f"\nMerge Complete!")
print(f"Train: {train_imgs} images, {train_fire} fire + {train_smoke} smoke instances")
print(f"Valid: {valid_imgs} images, {valid_fire} fire + {valid_smoke} smoke instances")

# Count total dataset size
train_total = len(list((Path(dest_base) / "train" / "images").glob("*.*")))
valid_total = len(list((Path(dest_base) / "valid" / "images").glob("*.*")))
print(f"\nFinal dataset: {train_total} train + {valid_total} valid = {train_total + valid_total} total images")
