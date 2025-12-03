import numpy as np
import cv2
import glob
import pickle
import os
from datetime import datetime

class CircleGridCalibrator:
    def __init__(self, grid_size=(5, 4), square_size=0.025, pattern_type='symmetric'):
        """
        Initialize circle grid calibrator
        
        Args:
            grid_size: Tuple of (columns, rows) for circle grid
            square_size: Distance between circle centers in meters
            pattern_type: 'symmetric' or 'asymmetric' grid
        """
        self.grid_size = grid_size
        self.square_size = square_size
        self.pattern_type = pattern_type
        
        # Prepare object points - for circle grid, all points are in the same plane (z=0)
        self.objp = np.zeros((grid_size[0] * grid_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:grid_size[0], 0:grid_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        # Arrays to store object points and image points
        self.obj_points = []  # 3D points in real world space
        self.img_points = []  # 2D points in image plane
        
        # Calibration results
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibration_successful = False
        
    def find_circle_grid_corners(self, image_path_pattern, show_corners=True):
        """
        Find circle grid centers in calibration images
        
        Args:
            image_path_pattern: Pattern for calibration images
            show_corners: Whether to display detected circles
        """
        images = glob.glob(image_path_pattern)
        
        if not images:
            raise FileNotFoundError(f"No images found matching pattern: {image_path_pattern}")
        
        print(f"Found {len(images)} calibration images")
        print(f"Looking for {self.pattern_type} circle grid with size {self.grid_size[0]}x{self.grid_size[1]}")
        
        successful_detections = 0
        
        # Choose the appropriate flags based on pattern type
        if self.pattern_type == 'symmetric':
            flags = cv2.CALIB_CB_SYMMETRIC_GRID
        else:  # asymmetric
            flags = cv2.CALIB_CB_ASYMMETRIC_GRID
        
        for i, fname in enumerate(images):
            img = cv2.imread(fname)
            if img is None:
                print(f"Warning: Could not read image {fname}")
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Try different preprocessing methods for better detection
            detection_success = False
            centers = None
            
            # Method 1: Standard grayscale
            ret, centers = cv2.findCirclesGrid(gray, self.grid_size, None, flags)
            
            if not ret:
                # Method 2: With CLAHE
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                gray_clahe = clahe.apply(gray)
                ret, centers = cv2.findCirclesGrid(gray_clahe, self.grid_size, None, flags)
            
            if not ret:
                # Method 3: With blur
                gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
                ret, centers = cv2.findCirclesGrid(gray_blur, self.grid_size, None, flags)
            
            if ret:
                successful_detections += 1
                self.obj_points.append(self.objp)
                self.img_points.append(centers)
                
                if show_corners:
                    img_with_circles = img.copy()
                    cv2.drawChessboardCorners(img_with_circles, self.grid_size, centers, ret)
                    
                    # Add info to image
                    cv2.putText(img_with_circles, f"Circle Grid {self.grid_size[0]}x{self.grid_size[1]}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(img_with_circles, f"Pattern: {self.pattern_type}", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Resize for display if too large
                    h, w = img_with_circles.shape[:2]
                    if w > 1000:
                        scale = 1000 / w
                        img_with_circles = cv2.resize(img_with_circles, (1000, int(h * scale)))
                    
                    cv2.imshow('Circle Grid Detection', img_with_circles)
                    cv2.waitKey(500)  # Show for 0.5 seconds
                    
                print(f"✓ Circle grid found in {os.path.basename(fname)}")
            else:
                print(f"✗ Circle grid not found in {os.path.basename(fname)}")
                
                # Show problematic image for debugging
                if show_corners:
                    img_debug = img.copy()
                    h, w = img_debug.shape[:2]
                    if w > 1000:
                        scale = 1000 / w
                        img_debug = cv2.resize(img_debug, (1000, int(h * scale)))
                    
                    cv2.putText(img_debug, "CIRCLE GRID NOT DETECTED", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow('Circle Grid Detection', img_debug)
                    cv2.waitKey(300)
        
        print(f"\nSuccessfully detected circle grid in {successful_detections}/{len(images)} images")
        
        if show_corners:
            cv2.destroyAllWindows()
            
        return successful_detections >= 5  # Minimum for good calibration
    
    def find_chessboard_corners(self, image_path_pattern, show_corners=True):
        """
        Also try chessboard detection for your (11, 7) pattern
        """
        images = glob.glob(image_path_pattern)
        
        if not images:
            raise FileNotFoundError(f"No images found matching pattern: {image_path_pattern}")
        
        print(f"Also trying chessboard detection with size (11, 7)")
        
        chessboard_size = (11, 7)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        objp *= self.square_size
        
        chessboard_obj_points = []
        chessboard_img_points = []
        successful_detections = 0
        
        for i, fname in enumerate(images[:10]):  # Test on first 10 images
            img = cv2.imread(fname)
            if img is None:
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Find chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
            
            if ret:
                successful_detections += 1
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                chessboard_obj_points.append(objp)
                chessboard_img_points.append(corners_refined)
                
                if show_corners:
                    img_with_corners = cv2.drawChessboardCorners(img.copy(), chessboard_size, corners_refined, ret)
                    cv2.putText(img_with_corners, f"Chessboard {chessboard_size[0]}x{chessboard_size[1]}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    h, w = img_with_corners.shape[:2]
                    if w > 1000:
                        scale = 1000 / w
                        img_with_corners = cv2.resize(img_with_corners, (1000, int(h * scale)))
                    
                    cv2.imshow('Chessboard Detection', img_with_corners)
                    cv2.waitKey(500)
                    
                print(f"✓ Chessboard found in {os.path.basename(fname)}")
        
        print(f"Chessboard detected in {successful_detections}/10 test images")
        
        if show_corners:
            cv2.destroyAllWindows()
            
        if successful_detections > 0:
            print("You can also use chessboard calibration with size (11, 7)")
            return chessboard_obj_points, chessboard_img_points, chessboard_size
        
        return None, None, None
    
    def calibrate_camera(self, image_size, use_circle_grid=True):
        """
        Perform camera calibration
        
        Args:
            image_size: Tuple of (width, height) for images
            use_circle_grid: Whether to use circle grid or chessboard
        """
        if not self.obj_points or not self.img_points:
            raise ValueError("No calibration data found. Run find_circle_grid_corners first.")
        
        print("Performing camera calibration...")
        print(f"Using {len(self.obj_points)} calibration images")
        print(f"Pattern type: {'Circle Grid' if use_circle_grid else 'Chessboard'}")
        
        if use_circle_grid:
            # For circle grid, we need to use calibrateCamera with the circle centers
            ret, self.camera_matrix, self.dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                self.obj_points, self.img_points, image_size, None, None
            )
        else:
            # For chessboard, same function but with corner points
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
            'grid_size': self.grid_size,
            'pattern_type': self.pattern_type,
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

def main():
    """Main function for circle grid calibration"""
    print("=== CIRCLE GRID CAMERA CALIBRATION ===")
    
    # Initialize calibrator for circle grid
    calibrator = CircleGridCalibrator(
        grid_size=(5, 4),           # Based on diagnostic results
        square_size=0.025,          # Adjust based on your actual pattern size
        pattern_type='symmetric'     # Based on diagnostic results
    )
    
    # Find circle grid centers
    print("Step 1: Finding circle grid centers...")
    success = calibrator.find_circle_grid_corners('resources/images/calibration/*.png', show_corners=True)
    
    if not success:
        print("Not enough calibration images with circle grid detected.")
        print("Trying alternative pattern...")
        
        # Try chessboard pattern as alternative
        chessboard_obj_points, chessboard_img_points, chessboard_size = calibrator.find_chessboard_corners(
            'resources/images/calibration/*.png', show_corners=True
        )
        
        if chessboard_obj_points:
            calibrator.obj_points = chessboard_obj_points
            calibrator.img_points = chessboard_img_points
            calibrator.grid_size = chessboard_size
            success = True
            print("Using chessboard pattern instead")
    
    if not success:
        print("No suitable patterns found in images.")
        return
    
    # Get image size from first image
    images = glob.glob('resources/images/calibration/*.png')
    sample_image = cv2.imread(images[0])
    image_size = (sample_image.shape[1], sample_image.shape[0])
    
    # Perform calibration
    print("\nStep 2: Performing camera calibration...")
    calibrator.calibrate_camera(image_size, use_circle_grid=success)
    
    # Save calibration data
    print("\nStep 3: Saving calibration data...")
    calibrator.save_calibration('camera_calibration.pkl')
    
    # Display calibration results
    print("\n=== CALIBRATION RESULTS ===")
    print(f"Camera Matrix:\n{calibrator.camera_matrix}")
    print(f"Distortion Coefficients:\n{calibrator.dist_coeffs.ravel()}")

if __name__ == "__main__":
    main()