import cv2
import numpy as np
import glob
import os

def manual_pattern_verification(image_folder):
    """
    Manual verification - display images and let user identify the pattern
    """
    images = glob.glob(os.path.join(image_folder, '*'))
    
    print("=== MANUAL PATTERN VERIFICATION ===")
    print("For each image, please identify:")
    print("1. What type of pattern is visible?")
    print("2. How many rows and columns of inner corners/circles?")
    print("3. Press 'c' to continue, 'q' to quit")
    print("-" * 50)
    
    pattern_info = {}
    
    for i, img_path in enumerate(images[:10]):  # Check first 10 images
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        display_img = img.copy()
        h, w = img.shape[:2]
        
        # Resize for display if too large
        if w > 1000:
            scale = 1000 / w
            display_img = cv2.resize(display_img, (1000, int(h * scale)))
        
        # Add instructions
        cv2.putText(display_img, "Identify pattern type and size", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_img, "Press 'c' to continue, 'q' to quit", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Manual Pattern Identification', display_img)
        
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
            
        cv2.destroyAllWindows()
        
        # Get user input
        print(f"\nImage: {os.path.basename(img_path)}")
        pattern_type = input("Pattern type (chessboard/circles/other/none): ").strip().lower()
        
        if pattern_type in ['chessboard', 'circles']:
            rows = input("Number of inner rows: ")
            cols = input("Number of inner columns: ")
            pattern_info[os.path.basename(img_path)] = {
                'type': pattern_type,
                'size': (int(cols), int(rows))
            }
            print(f"✓ Recorded: {pattern_type} with size ({cols}, {rows})")
        else:
            print("✗ No usable pattern identified")
    
    cv2.destroyAllWindows()
    
    # Summarize findings
    print("\n=== MANUAL VERIFICATION RESULTS ===")
    if pattern_info:
        print("Detected patterns:")
        for img_name, info in pattern_info.items():
            print(f"  {img_name}: {info['type']} {info['size'][0]}x{info['size'][1]}")
        
        # Find most common pattern
        from collections import Counter
        pattern_sizes = Counter([info['size'] for info in pattern_info.values()])
        most_common = pattern_sizes.most_common(1)[0][0]
        print(f"\nMost common pattern size: {most_common[0]}x{most_common[1]}")
        return most_common
    else:
        print("No calibration patterns identified manually")
        return None

# Run manual verification
if __name__ == "__main__":
    detected_size = manual_pattern_verification('resources/images/comp')
    if detected_size:
        print(f"\nUse this size in your calibration: {detected_size}")
    else:
        print("\nYour images may not contain standard calibration patterns")