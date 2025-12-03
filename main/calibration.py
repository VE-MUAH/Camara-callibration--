import numpy as np
import cv2
import glob
import pickle
import os
from datetime import datetime

class EnhancedCameraCalibrator:
    def __init__(self, chessboard_size=(9, 6), square_size=0.025):
        """
        Initialize enhanced camera calibrator with better detection
        
        Args:
            chessboard_size: Tuple of (columns, rows) for chessboard corners
            square_size: Size of chessboard squares in meters
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # Arrays to store object points and image points
        self.obj_points = []  # 3D points in real world space
        self.img_points = []  # 2D points in image plane
        
        # Prepare object points (0,0,0), (1,0,0), (2,0,0) ....
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        # Calibration results
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibration_successful = False
        
    def preprocess_image(self, image):
        """
        Preprocess image to improve chessboard detection
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply multiple preprocessing techniques
        # 1. Histogram equalization
        gray_eq = cv2.equalizeHist(gray)
        
        # 2. Gaussian blur to reduce noise
        gray_blur = cv2.GaussianBlur(gray_eq, (5, 5), 0)
        
        # 3. Adaptive thresholding
        gray_thresh = cv2.adaptiveThreshold(
            gray_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        return gray, gray_eq, gray_blur, gray_thresh
    
    def find_chessboard_corners_enhanced(self, image, max_attempts=3):
        """
        Enhanced chessboard corner detection with multiple approaches
        """
        gray, gray_eq, gray_blur, gray_thresh = self.preprocess_image(image)
        
        # Try different preprocessing methods
        attempts = [
            ("Original Gray", gray),
            ("Histogram Equalized", gray_eq),
            ("Gaussian Blurred", gray_blur),
            ("Adaptive Threshold", gray_thresh)
        ]
        
        best_corners = None
        best_method = ""
        
        for method_name, processed_gray in attempts:
            # Try standard chessboard detection
            ret, corners = cv2.findChessboardCorners(processed_gray, self.chessboard_size, None)
            
            if ret:
                # Refine corners
                corners_refined = cv2.cornerSubPix(
                    processed_gray, corners, (11, 11), (-1, -1), self.criteria
                )
                return True, corners_refined, method_name
            
            # Try with different flags if standard method fails
            flags = [
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
                cv2.CALIB_CB_FAST_CHECK,
                cv2.CALIB_CB_ADAPTIVE_THRESH
            ]
            
            for flag in flags:
                ret, corners = cv2.findChessboardCorners(processed_gray, self.chessboard_size, flag)
                if ret:
                    corners_refined = cv2.cornerSubPix(
                        processed_gray, corners, (11, 11), (-1, -1), self.criteria
                    )
                    return True, corners_refined, f"{method_name} (flag: {flag})"
        
        return False, None, "All methods failed"
    
    def analyze_chessboard_detection_issues(self, image_path_pattern):
        """
        Analyze why chessboard detection is failing
        """
        images = glob.glob(image_path_pattern)
        print(f"\n=== CHESSBOARD DETECTION ANALYSIS ===")
        print(f"Analyzing {len(images)} images...")
        
        for i, fname in enumerate(images):
            img = cv2.imread(fname)
            if img is None:
                continue
                
            print(f"\n--- Analyzing {os.path.basename(fname)} ---")
            print(f"Image shape: {img.shape}")
            print(f"Image size: {img.shape[1]}x{img.shape[0]}")
            
            # Check image quality
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            contrast = np.std(gray)
            print(f"Brightness: {brightness:.1f}, Contrast: {contrast:.1f}")
            
            # Try detection with different chessboard sizes
            common_sizes = [(9, 6), (8, 6), (7, 6), (9, 5), (8, 5), (7, 5), (6, 6), (6, 5)]
            
            for size in common_sizes:
                ret, corners = cv2.findChessboardCorners(gray, size, None)
                if ret:
                    print(f"✓ Found chessboard with size {size}")
                    # Show where it was found
                    img_debug = img.copy()
                    cv2.drawChessboardCorners(img_debug, size, corners, ret)
                    
                    # Resize for display
                    h, w = img_debug.shape[:2]
                    if w > 800:
                        scale = 800 / w
                        img_debug = cv2.resize(img_debug, (800, int(h * scale)))
                    
                    cv2.imshow(f"Chessboard {size} - {os.path.basename(fname)}", img_debug)
                    cv2.waitKey(500)
                    cv2.destroyAllWindows()
                    break
            else:
                print(f"✗ No chessboard found with common sizes")
                
                # Show the image for manual inspection
                img_display = img.copy()
                h, w = img_display.shape[:2]
                if w > 800:
                    scale = 800 / w
                    img_display = cv2.resize(img_display, (800, int(h * scale)))
                
                cv2.imshow(f"Problem Image - {os.path.basename(fname)}", img_display)
                cv2.putText(img_display, "Press any key to continue", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
    
    def find_chessboard_corners(self, image_path_pattern, show_corners=True, analyze_first=False):
        """
        Find chessboard corners in calibration images with enhanced detection
        
        Args:
            image_path_pattern: Pattern for calibration images
            show_corners: Whether to display detected corners
            analyze_first: Whether to run analysis first to debug issues
        """
        if analyze_first:
            self.analyze_chessboard_detection_issues(image_path_pattern)
        
        images = glob.glob(image_path_pattern)
        
        if not images:
            raise FileNotFoundError(f"No images found matching pattern: {image_path_pattern}")
        
        print(f"Found {len(images)} calibration images")
        print(f"Looking for chessboard pattern with {self.chessboard_size[0]}x{self.chessboard_size[1]} corners")
        
        successful_detections = 0
        
        for i, fname in enumerate(images):
            img = cv2.imread(fname)
            if img is None:
                print(f"Warning: Could not read image {fname}")
                continue
            
            print(f"\nProcessing {os.path.basename(fname)}...")
            
            # Use enhanced detection
            ret, corners, method = self.find_chessboard_corners_enhanced(img)
            
            if ret:
                successful_detections += 1
                self.obj_points.append(self.objp)
                self.img_points.append(corners)
                
                if show_corners:
                    img_with_corners = cv2.drawChessboardCorners(img.copy(), self.chessboard_size, corners, ret)
                    
                    # Add method info to image
                    cv2.putText(img_with_corners, f"Method: {method}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Resize for display if too large
                    h, w = img_with_corners.shape[:2]
                    if w > 1000:
                        scale = 1000 / w
                        img_with_corners = cv2.resize(img_with_corners, (1000, int(h * scale)))
                    
                    cv2.imshow('Chessboard Corners', img_with_corners)
                    cv2.waitKey(1000)  # Show for 1 second
                    
                print(f"✓ Chessboard found using: {method}")
            else:
                print(f"✗ Chessboard not found - all methods failed")
                
                # Show the problematic image for debugging
                if show_corners:
                    img_debug = img.copy()
                    h, w = img_debug.shape[:2]
                    if w > 1000:
                        scale = 1000 / w
                        img_debug = cv2.resize(img_debug, (1000, int(h * scale)))
                    
                    cv2.putText(img_debug, "CHESSBOARD NOT DETECTED", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow('Chessboard Corners', img_debug)
                    cv2.waitKey(500)
        
        print(f"\n=== SUMMARY ===")
        print(f"Successfully detected chessboard in {successful_detections}/{len(images)} images")
        
        if show_corners:
            cv2.destroyAllWindows()
            
        return successful_detections >= 5  # Minimum number for calibration
    
    def calibrate_camera(self, image_size):
        """
        Perform camera calibration
        
        Args:
            image_size: Tuple of (width, height) for images
        """
        if not self.obj_points or not self.img_points:
            raise ValueError("No calibration data found. Run find_chessboard_corners first.")
        
        print("Performing camera calibration...")
        print(f"Using {len(self.obj_points)} calibration images")
        
        ret, self.camera_matrix, self.dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            self.obj_points, self.img_points, image_size, None, None
        )
        
        if ret:
            self.calibration_successful = True
            print("✓ Camera calibration successful!")
            
            # Calculate reprojection error
            mean_error = self._calculate_reprojection_error(rvecs, tvecs)
            print(f"Mean reprojection error: {mean_error:.3f} pixels")
            
            # Print calibration quality assessment
            if mean_error < 0.1:
                print("✓ Excellent calibration quality")
            elif mean_error < 0.3:
                print("✓ Good calibration quality")
            elif mean_error < 0.5:
                print("○ Acceptable calibration quality")
            else:
                print("⚠ Calibration quality could be improved")
        else:
            print("✗ Camera calibration failed!")
            
        return ret
    
    def _calculate_reprojection_error(self, rvecs, tvecs):
        """Calculate mean reprojection error"""
        total_error = 0
        for i in range(len(self.obj_points)):
            imgpoints2, _ = cv2.projectPoints(self.obj_points[i], rvecs[i], tvecs[i], 
                                            self.camera_matrix, self.dist_coeffs)
            error = cv2.norm(self.img_points[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            total_error += error
        return total_error / len(self.obj_points)
    
    def save_calibration(self, filename="camera_calibration.pkl"):
        """Save calibration data to file"""
        if not self.calibration_successful:
            raise ValueError("Camera not calibrated. Run calibrate_camera first.")
        
        calibration_data = {
            'camera_matrix': self.camera_matrix,
            'dist_coeffs': self.dist_coeffs,
            'chessboard_size': self.chessboard_size,
            'square_size': self.square_size,
            'calibration_date': datetime.now().isoformat(),
            'num_calibration_images': len(self.obj_points)
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(calibration_data, f)
        
        print(f"✓ Calibration data saved to {filename}")
    
    def load_calibration(self, filename="camera_calibration.pkl"):
        """Load calibration data from file"""
        try:
            with open(filename, 'rb') as f:
                calibration_data = pickle.load(f)
            
            self.camera_matrix = calibration_data['camera_matrix']
            self.dist_coeffs = calibration_data['dist_coeffs']
            self.calibration_successful = True
            
            print(f"✓ Calibration data loaded from {filename}")
            return True
            
        except FileNotFoundError:
            print(f"✗ Calibration file {filename} not found")
            return False

def try_different_chessboard_sizes(image_path_pattern):
    """
    Utility function to try different chessboard sizes
    """
    print("=== TRYING DIFFERENT CHESSBOARD SIZES ===")
    
    common_sizes = [
        (9, 6), (8, 6), (7, 6), (6, 6), 
        (9, 5), (8, 5), (7, 5), (6, 5),
        (5, 5), (5, 4), (4, 4)
    ]
    
    images = glob.glob(image_path_pattern)[:5]  # Test on first 5 images
    
    for size in common_sizes:
        print(f"\nTrying chessboard size: {size}")
        calibrator = EnhancedCameraCalibrator(chessboard_size=size)
        
        success_count = 0
        for fname in images:
            img = cv2.imread(fname)
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                ret, corners = cv2.findChessboardCorners(gray, size, None)
                if ret:
                    success_count += 1
        
        print(f"Detected in {success_count}/{len(images)} test images")
        
        if success_count == len(images):
            print(f"✓ Perfect match with size {size}!")
            return size
    
    print("\nNo perfect match found. Consider checking your chessboard pattern.")
    return None

def main():
    """Main function for enhanced camera calibration"""
    print("=== ENHANCED CAMERA CALIBRATION ===")
    
    # First, try to determine the correct chessboard size
    image_pattern = 'resources/images/comp/*.png'
    
    print("Step 1: Determining chessboard size...")
    detected_size = try_different_chessboard_sizes(image_pattern)
    
    if detected_size:
        chessboard_size = detected_size
        print(f"Using detected chessboard size: {chessboard_size}")
    else:
        # Use common size or let user specify
        chessboard_size = (9, 6)
        print(f"Using default chessboard size: {chessboard_size}")
        print("You can manually specify the size if you know the correct pattern")
    
    # Initialize calibrator with detected size
    calibrator = EnhancedCameraCalibrator(chessboard_size=chessboard_size, square_size=0.025)
    
    # Find chessboard corners with analysis
    print("\nStep 2: Finding chessboard corners...")
    success = calibrator.find_chessboard_corners(
        image_pattern, 
        show_corners=True, 
        analyze_first=True  # Enable analysis to debug issues
    )
    
    if not success:
        print("\n⚠ Not enough calibration images with chessboard detected.")
        print("Possible solutions:")
        print("1. Check that your chessboard has the correct number of corners")
        print("2. Ensure good lighting and contrast")
        print("3. Make sure the entire chessboard is visible")
        print("4. Try different chessboard patterns")
        return
    
    # Get image size from first successful image
    images = glob.glob(image_pattern)
    sample_image = cv2.imread(images[0])
    image_size = (sample_image.shape[1], sample_image.shape[0])
    
    # Perform calibration
    print("\nStep 3: Performing camera calibration...")
    calibrator.calibrate_camera(image_size)
    
    # Save calibration data
    print("\nStep 4: Saving calibration data...")
    calibrator.save_calibration('camera_calibration.pkl')
    
    # Display calibration results
    print("\n=== CALIBRATION RESULTS ===")
    print(f"Camera Matrix:\n{calibrator.camera_matrix}")
    print(f"Distortion Coefficients:\n{calibrator.dist_coeffs.ravel()}")

if __name__ == "__main__":
    main()