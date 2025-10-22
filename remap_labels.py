"""
Remap labels to fire (0) and smoke (1) only
- Old class 0 (fire) → New class 0 (fire)
- Old class 3 (smoke) → New class 1 (smoke)
- Old classes 1, 2 (head, helmet) → Remove
"""

import os

def remap_labels(labels_dir):
    """Remap label files to only include fire (0) and smoke (1)"""
    count_remapped = 0
    count_removed = 0
    
    for filename in os.listdir(labels_dir):
        if not filename.endswith('.txt'):
            continue
        
        filepath = os.path.join(labels_dir, filename)
        
        # Read original labels
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Remap
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            
            cls = int(parts[0])
            
            # Keep fire (0 → 0) and smoke (3 → 1)
            if cls == 0:  # Fire
                new_lines.append(line)  # Keep as is
                count_remapped += 1
            elif cls == 3:  # Smoke
                # Change class 3 to class 1
                parts[0] = '1'
                new_lines.append(' '.join(parts) + '\n')
                count_remapped += 1
            else:  # Head (1) or Helmet (2) - skip
                count_removed += 1
        
        # Write back
        with open(filepath, 'w') as f:
            f.writelines(new_lines)
    
    return count_remapped, count_removed

print("Remapping labels to fire (0) and smoke (1) only...")
print("=" * 60)

train_remapped, train_removed = remap_labels(r'd:\Eit cv\train\labels')
val_remapped, val_removed = remap_labels(r'd:\Eit cv\valid\labels')

print(f"\nTrain labels:")
print(f"  ✓ Remapped: {train_remapped} (fire + smoke)")
print(f"  ✗ Removed: {train_removed} (head + helmet)")

print(f"\nValidation labels:")
print(f"  ✓ Remapped: {val_remapped} (fire + smoke)")
print(f"  ✗ Removed: {val_removed} (head + helmet)")

print("\n" + "=" * 60)
print("✅ Labels remapped successfully!")
print("Dataset is now ready for fire & smoke only training.")
