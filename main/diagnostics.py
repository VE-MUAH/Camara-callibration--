import cv2
import numpy as np
import glob
import os
import matplotlib.pyplot as plt

class ChessboardDiagnostic:
    def __init__(self):
        self.common_sizes = [
            (9,6), (8,6), (7,6), (6,6), (5,5), 
            (9,5), (8,5), (7,5), (6,5), (5,4),
            (4,4), (10,7), (10,6), (11,8), (11,7)
        ]
    
    def analyze_image_characteristics(self, image_path):
        """Analyze basic image characteristics"""
        img = cv2.imread(image_path)
        if img is None:
            return None
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        stats = {
            'filename': os.path.basename(image_path),
            'shape': img.shape,
            'brightness': np.mean(gray),
            'contrast': np.std(gray),
            'min_val': np.min(gray),
            'max_val': np.max(gray),
            'dynamic_range': np.max(gray) - np.min(gray)
        }
        
        return stats
    
    def try_enhanced_detection(self, image_path):
        """Try multiple enhanced detection methods"""
        img = cv2.imread(image_path)
        if img is None:
            return None
            
        results = {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Method 1: Standard grayscale
        results['standard'] = self._try_sizes_on_image(gray)
        
        # Method 2: Histogram equalization
        gray_eq = cv2.equalizeHist(gray)
        results['histogram_eq'] = self._try_sizes_on_image(gray_eq)
        
        # Method 3: CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_clahe = clahe.apply(gray)
        results['clahe'] = self._try_sizes_on_image(gray_clahe)
        
        # Method 4: Gaussian blur + threshold
        gray_blur = cv2.GaussianBlur(gray, (5,5), 0)
        _, gray_thresh = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results['threshold'] = self._try_sizes_on_image(gray_thresh)
        
        # Method 5: Adaptive threshold
        gray_adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY, 11, 2)
        results['adaptive_thresh'] = self._try_sizes_on_image(gray_adapt)
        
        return results
    
    def _try_sizes_on_image(self, gray_image):
        """Try all common sizes on a single image"""
        found_sizes = []
        for size in self.common_sizes:
            ret, corners = cv2.findChessboardCorners(gray_image, size, None)
            if ret:
                found_sizes.append(size)
        return found_sizes
    
    def visualize_image_analysis(self, image_path):
        """Create a comprehensive visualization of the image analysis"""
        img = cv2.imread(image_path)
        if img is None:
            return
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Create different processed versions
        gray_eq = cv2.equalizeHist(gray)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_clahe = clahe.apply(gray)
        gray_blur = cv2.GaussianBlur(gray, (5,5), 0)
        _, gray_thresh = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        gray_adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                         cv2.THRESH_BINARY, 11, 2)
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Image Analysis: {os.path.basename(image_path)}', fontsize=16)
        
        # Original
        axes[0,0].imshow(gray, cmap='gray')
        axes[0,0].set_title(f'Original\nBrightness: {np.mean(gray):.1f}, Contrast: {np.std(gray):.1f}')
        
        # Histogram equalized
        axes[0,1].imshow(gray_eq, cmap='gray')
        axes[0,1].set_title('Histogram Equalized')
        
        # CLAHE
        axes[0,2].imshow(gray_clahe, cmap='gray')
        axes[0,2].set_title('CLAHE')
        
        # Threshold
        axes[1,0].imshow(gray_thresh, cmap='gray')
        axes[1,0].set_title('Otsu Threshold')
        
        # Adaptive threshold
        axes[1,1].imshow(gray_adapt, cmap='gray')
        axes[1,1].set_title('Adaptive Threshold')
        
        # Histogram
        axes[1,2].hist(gray.ravel(), 256, [0,256])
        axes[1,2].set_title('Intensity Histogram')
        axes[1,2].set_xlabel('Pixel Intensity')
        axes[1,2].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()
        
        # Print detection results
        print(f"\nDetection results for {os.path.basename(image_path)}:")
        results = self.try_enhanced_detection(image_path)
        for method, sizes in results.items():
            if sizes:
                print(f"  {method}: Found sizes {sizes}")
            else:
                print(f"  {method}: No chessboard found")
    
    def check_for_common_patterns(self, image_path):
        """Check for other calibration patterns"""
        img = cv2.imread(image_path)
        if img is None:
            return
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        print(f"\nChecking for other patterns in {os.path.basename(image_path)}:")
        
        # Check for circles grid (alternative pattern)
        ret, centers = cv2.findCirclesGrid(gray, (5,4), None, cv2.CALIB_CB_SYMMETRIC_GRID)
        if ret:
            print("  ✓ Found symmetric circle grid (5,4)")
            img_circles = img.copy()
            cv2.drawChessboardCorners(img_circles, (5,4), centers, ret)
            self.display_image(img_circles, "Circle Grid Found")
            return True
            
        ret, centers = cv2.findCirclesGrid(gray, (4,4), None, cv2.CALIB_CB_SYMMETRIC_GRID)
        if ret:
            print("  ✓ Found symmetric circle grid (4,4)")
            img_circles = img.copy()
            cv2.drawChessboardCorners(img_circles, (4,4), centers, ret)
            self.display_image(img_circles, "Circle Grid Found")
            return True
            
        # Check for asymmetric circle grid
        ret, centers = cv2.findCirclesGrid(gray, (5,4), None, cv2.CALIB_CB_ASYMMETRIC_GRID)
        if ret:
            print("  ✓ Found asymmetric circle grid (5,4)")
            img_circles = img.copy()
            cv2.drawChessboardCorners(img_circles, (5,4), centers, ret)
            self.display_image(img_circles, "Asymmetric Circle Grid Found")
            return True
            
        print("  ✗ No circle grids found")
        return False
    
    def display_image(self, img, title="Image"):
        """Display image with OpenCV"""
        h, w = img.shape[:2]
        if w > 1000:
            scale = 1000 / w
            img_display = cv2.resize(img, (1000, int(h * scale)))
        else:
            img_display = img
            
        cv2.imshow(title, img_display)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
    
    def run_comprehensive_analysis(self, image_folder):
        """Run complete analysis on all images"""
        images = glob.glob(os.path.join(image_folder, '*'))
        print(f"=== COMPREHENSIVE CHESSBOARD DIAGNOSTIC ===")
        print(f"Analyzing {len(images)} images from {image_folder}")
        
        if not images:
            print("No images found!")
            return
        
        # Analyze first few images in detail
        sample_images = images[:3]
        
        print("\n1. BASIC IMAGE CHARACTERISTICS:")
        print("-" * 40)
        for img_path in sample_images:
            stats = self.analyze_image_characteristics(img_path)
            if stats:
                print(f"{stats['filename']}:")
                print(f"  Size: {stats['shape'][1]}x{stats['shape'][0]}")
                print(f"  Brightness: {stats['brightness']:.1f}")
                print(f"  Contrast: {stats['contrast']:.1f}")
                print(f"  Dynamic Range: {stats['dynamic_range']:.1f}")
        
        print("\n2. ENHANCED DETECTION ANALYSIS:")
        print("-" * 40)
        for img_path in sample_images:
            self.visualize_image_analysis(img_path)
        
        print("\n3. ALTERNATIVE PATTERN CHECK:")
        print("-" * 40)
        circle_grid_found = False
        for img_path in sample_images:
            if self.check_for_common_patterns(img_path):
                circle_grid_found = True
        
        print("\n4. MANUAL INSPECTION GUIDE:")
        print("-" * 40)
        print("If no patterns are detected automatically:")
        print("1. Check if you're using a standard chessboard pattern")
        print("2. Ensure the pattern has high contrast (black/white squares)")
        print("3. Make sure the entire pattern is visible in the image")
        print("4. Avoid extreme angles or perspective distortion")
        print("5. Check for glare or reflections on the pattern")
        print("6. Verify the pattern is in focus and not blurry")
        
        if not circle_grid_found:
            print("\n⚠ RECOMMENDATIONS:")
            print("• Your images might not contain standard calibration patterns")
            print("• Consider using a different calibration pattern")
            print("• Or check if the pattern is partially visible/obstructed")

def create_sample_calibration_images():
    """Create sample calibration images for testing"""
    print("\n=== CREATING SAMPLE CALIBRATION IMAGES ===")
    
    # Create a simple chessboard pattern
    pattern_size = (9, 6)
    square_size = 50
    
    # Create chessboard image
    chessboard = np.ones((pattern_size[1] * square_size, pattern_size[0] * square_size), dtype=np.uint8) * 255
    
    for i in range(pattern_size[1]):
        for j in range(pattern_size[0]):
            if (i + j) % 2 == 0:
                start_y = i * square_size
                start_x = j * square_size
                chessboard[start_y:start_y+square_size, start_x:start_x+square_size] = 0
    
    # Save sample image
    cv2.imwrite('sample_chessboard.png', chessboard)
    print("✓ Created sample_chessboard.png")
    print("Use this as a reference for what the detector expects")
    
    return chessboard

# Main diagnostic function
def main():
    diagnostic = ChessboardDiagnostic()
    
    # Run comprehensive analysis
    image_folder = 'resources/images/comp'
    diagnostic.run_comprehensive_analysis(image_folder)
    
    # Create sample pattern for reference
    create_sample_calibration_images()
    
    print("\n=== NEXT STEPS ===")
    print("1. Compare your images with 'sample_chessboard.png'")
    print("2. Verify your actual pattern matches expected chessboard")
    print("3. Check if you're using circles instead of corners")
    print("4. Ensure good lighting and contrast in your images")

if __name__ == "__main__":
    main()