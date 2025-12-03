import numpy as np
import cv2
import pickle
import glob
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy import stats
import matplotlib

# Set style for better plots
plt.style.use('seaborn-v0_8')
matplotlib.rcParams['figure.figsize'] = [12, 8]

class CalibrationVerifier:
    def __init__(self, calibration_file="camera_calibration.pkl"):
        """
        Advanced calibration verification with comprehensive visualizations
        """
        self.calibration_file = calibration_file
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibration_data = None
        self.load_calibration_data()
        
        # Results storage
        self.verification_results = {}
        self.reprojection_errors = []
        self.undistortion_metrics = {}
        
    def load_calibration_data(self):
        """Load camera calibration data"""
        try:
            with open(self.calibration_file, 'rb') as f:
                self.calibration_data = pickle.load(f)
            
            self.camera_matrix = self.calibration_data['camera_matrix']
            self.dist_coeffs = self.calibration_data['dist_coeffs']
            
            print("✓ Calibration data loaded successfully")
            print(f"Pattern type: {self.calibration_data.get('pattern_type', 'Unknown')}")
            print(f"Grid size: {self.calibration_data.get('grid_size', 'Unknown')}")
            print(f"Number of calibration images: {self.calibration_data.get('num_calibration_images', 'Unknown')}")
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Calibration file {self.calibration_file} not found.")
    
    def compute_reprojection_error_analysis(self, image_path_pattern):
        """
        Compute detailed reprojection error analysis
        """
        print("Computing reprojection error analysis...")
        
        images = glob.glob(image_path_pattern)
        if not images:
            raise FileNotFoundError(f"No images found matching pattern: {image_path_pattern}")
        
        # Get calibration parameters
        grid_size = self.calibration_data.get('grid_size', (5, 4))
        square_size = self.calibration_data.get('square_size', 0.025)
        pattern_type = self.calibration_data.get('pattern_type', 'symmetric')
        
        # Prepare object points
        objp = np.zeros((grid_size[0] * grid_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:grid_size[0], 0:grid_size[1]].T.reshape(-1, 2)
        objp *= square_size
        
        all_errors = []
        per_image_errors = []
        all_detected_points = []
        all_reprojected_points = []
        
        for i, img_path in enumerate(images[:20]):  # Use first 20 images for analysis
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detect pattern based on type
            if pattern_type in ['symmetric', 'asymmetric']:
                flags = cv2.CALIB_CB_SYMMETRIC_GRID if pattern_type == 'symmetric' else cv2.CALIB_CB_ASYMMETRIC_GRID
                ret, centers = cv2.findCirclesGrid(gray, grid_size, None, flags)
                if ret:
                    img_points = centers
            else:
                ret, corners = cv2.findChessboardCorners(gray, grid_size, None)
                if ret:
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                    img_points = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            
            if ret:
                # Find pose using solvePnP
                ret_val, rvec, tvec = cv2.solvePnP(objp, img_points, self.camera_matrix, self.dist_coeffs)
                
                if ret_val:
                    # Project points back to image plane
                    reprojected_points, _ = cv2.projectPoints(objp, rvec, tvec, self.camera_matrix, self.dist_coeffs)
                    
                    # Calculate errors
                    errors = np.linalg.norm(img_points - reprojected_points, axis=2).flatten()
                    mean_error = np.mean(errors)
                    
                    all_errors.extend(errors)
                    per_image_errors.append(mean_error)
                    all_detected_points.extend(img_points.reshape(-1, 2))
                    all_reprojected_points.extend(reprojected_points.reshape(-1, 2))
                    
                    print(f"Image {i+1}: Mean reprojection error = {mean_error:.3f} pixels")
        
        if not all_errors:
            raise ValueError("No valid patterns found for reprojection error analysis")
        
        # Store results
        self.reprojection_errors = all_errors
        self.verification_results['reprojection_stats'] = {
            'mean_error': np.mean(all_errors),
            'std_error': np.std(all_errors),
            'max_error': np.max(all_errors),
            'min_error': np.min(all_errors),
            'median_error': np.median(all_errors),
            'rmse': np.sqrt(np.mean(np.array(all_errors) ** 2)),
            'total_points': len(all_errors)
        }
        
        return all_errors, per_image_errors
    
    def plot_reprojection_error_analysis(self, all_errors, per_image_errors):
        """
        Create comprehensive reprojection error visualizations
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Reprojection Error Analysis', fontsize=16, fontweight='bold')
        
        # 1. Histogram of all reprojection errors
        axes[0, 0].hist(all_errors, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].axvline(np.mean(all_errors), color='red', linestyle='--', linewidth=2, 
                          label=f'Mean: {np.mean(all_errors):.3f} px')
        axes[0, 0].axvline(np.median(all_errors), color='green', linestyle='--', linewidth=2, 
                          label=f'Median: {np.median(all_errors):.3f} px')
        axes[0, 0].set_xlabel('Reprojection Error (pixels)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Reprojection Errors')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Per-image mean errors
        axes[0, 1].plot(per_image_errors, 'o-', linewidth=2, markersize=6, color='coral')
        axes[0, 1].axhline(np.mean(per_image_errors), color='red', linestyle='--', 
                          label=f'Overall Mean: {np.mean(per_image_errors):.3f} px')
        axes[0, 1].set_xlabel('Image Index')
        axes[0, 1].set_ylabel('Mean Reprojection Error (pixels)')
        axes[0, 1].set_title('Per-Image Mean Reprojection Errors')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Box plot of errors
        axes[0, 2].boxplot(all_errors, vert=True, patch_artist=True, 
                          boxprops=dict(facecolor='lightgreen', alpha=0.7))
        axes[0, 2].set_ylabel('Reprojection Error (pixels)')
        axes[0, 2].set_title('Box Plot of Reprojection Errors')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Cumulative distribution
        sorted_errors = np.sort(all_errors)
        cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        axes[1, 0].plot(sorted_errors, cdf, linewidth=3, color='purple')
        axes[1, 0].set_xlabel('Reprojection Error (pixels)')
        axes[1, 0].set_ylabel('Cumulative Probability')
        axes[1, 0].set_title('Cumulative Distribution Function')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Error distribution by quantiles
        quantiles = np.percentile(all_errors, [0, 25, 50, 75, 95, 100])
        labels = ['Min', 'Q1', 'Median', 'Q3', '95%', 'Max']
        axes[1, 1].bar(labels, quantiles, color=['lightblue', 'lightgreen', 'gold', 'orange', 'coral', 'red'])
        axes[1, 1].set_ylabel('Reprojection Error (pixels)')
        axes[1, 1].set_title('Error Distribution by Quantiles')
        for i, v in enumerate(quantiles):
            axes[1, 1].text(i, v + 0.01, f'{v:.2f}', ha='center', va='bottom')
        
        # 6. Statistical summary
        stats_text = f"""
        Statistical Summary:
        --------------------
        Mean Error: {np.mean(all_errors):.3f} px
        Std Dev:    {np.std(all_errors):.3f} px
        Median:     {np.median(all_errors):.3f} px
        RMSE:       {np.sqrt(np.mean(np.array(all_errors)**2)):.3f} px
        Max Error:  {np.max(all_errors):.3f} px
        Min Error:  {np.min(all_errors):.3f} px
        95th %ile:  {np.percentile(all_errors, 95):.3f} px
        Points:     {len(all_errors)}
        """
        axes[1, 2].text(0.1, 0.9, stats_text, transform=axes[1, 2].transAxes, 
                       fontfamily='monospace', fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
        axes[1, 2].set_xticks([])
        axes[1, 2].set_yticks([])
        axes[1, 2].set_title('Statistical Summary')
        
        plt.tight_layout()
        plt.savefig('reprojection_error_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_undistortion_quality(self, test_image_path):
        """
        Analyze the quality of undistortion
        """
        print("Analyzing undistortion quality...")
        
        img = cv2.imread(test_image_path)
        if img is None:
            raise ValueError(f"Could not read test image: {test_image_path}")
        
        h, w = img.shape[:2]
        
        # Undistort image
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
        )
        undistorted = cv2.undistort(img, self.camera_matrix, self.dist_coeffs, None, new_camera_matrix)
        
        # Calculate metrics
        original_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        undistorted_gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)
        
        # Edge preservation metric
        original_edges = cv2.Canny(original_gray, 50, 150)
        undistorted_edges = cv2.Canny(undistorted_gray, 50, 150)
        
        edge_preservation = np.sum(original_edges & undistorted_edges) / np.sum(original_edges)
        
        # Sharpness metric (variance of Laplacian)
        original_sharpness = cv2.Laplacian(original_gray, cv2.CV_64F).var()
        undistorted_sharpness = cv2.Laplacian(undistorted_gray, cv2.CV_64F).var()
        
        self.undistortion_metrics = {
            'edge_preservation': edge_preservation,
            'original_sharpness': original_sharpness,
            'undistorted_sharpness': undistorted_sharpness,
            'sharpness_ratio': undistorted_sharpness / original_sharpness,
            'roi': roi
        }
        
        return undistorted, self.undistortion_metrics
    
    def plot_undistortion_analysis(self, original, undistorted, metrics):
        """
        Visualize undistortion results and metrics
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Undistortion Quality Analysis', fontsize=16, fontweight='bold')
        
        # Convert BGR to RGB for display
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        undistorted_rgb = cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB)
        
        # 1. Original image
        axes[0, 0].imshow(original_rgb)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # 2. Undistorted image
        axes[0, 1].imshow(undistorted_rgb)
        axes[0, 1].set_title('Undistorted Image')
        axes[0, 1].axis('off')
        
        # 3. Difference image
        diff = cv2.absdiff(original, undistorted)
        diff_rgb = cv2.cvtColor(diff, cv2.COLOR_BGR2RGB)
        axes[0, 2].imshow(diff_rgb)
        axes[0, 2].set_title('Difference (Original - Undistorted)')
        axes[0, 2].axis('off')
        
        # 4. Edge comparison
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        undistorted_gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)
        
        original_edges = cv2.Canny(original_gray, 50, 150)
        undistorted_edges = cv2.Canny(undistorted_gray, 50, 150)
        
        axes[1, 0].imshow(original_edges, cmap='gray')
        axes[1, 0].set_title('Original Edges')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(undistorted_edges, cmap='gray')
        axes[1, 1].set_title('Undistorted Edges')
        axes[1, 1].axis('off')
        
        # 5. Metrics summary
        metrics_text = f"""
        Undistortion Metrics:
        --------------------
        Edge Preservation: {metrics['edge_preservation']:.3f}
        Original Sharpness: {metrics['original_sharpness']:.1f}
        Undistorted Sharpness: {metrics['undistorted_sharpness']:.1f}
        Sharpness Ratio: {metrics['sharpness_ratio']:.3f}
        
        ROI: {metrics['roi']}
        """
        axes[1, 2].text(0.1, 0.9, metrics_text, transform=axes[1, 2].transAxes, 
                       fontfamily='monospace', fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
        axes[1, 2].set_xticks([])
        axes[1, 2].set_yticks([])
        axes[1, 2].set_title('Quality Metrics')
        
        plt.tight_layout()
        plt.savefig('undistortion_quality_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_camera_parameters(self):
        """
        Analyze and visualize camera intrinsic parameters
        """
        print("Analyzing camera intrinsic parameters...")
        
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]
        
        # Calculate field of view
        image_width = 1024  # Assuming from your images
        image_height = 576
        
        fov_x = 2 * np.arctan(image_width / (2 * fx)) * 180 / np.pi
        fov_y = 2 * np.arctan(image_height / (2 * fy)) * 180 / np.pi
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Camera Intrinsic Parameters Analysis', fontsize=16, fontweight='bold')
        
        # Camera matrix visualization
        im = axes[0].imshow(self.camera_matrix, cmap='viridis', interpolation='nearest')
        axes[0].set_title('Camera Matrix')
        axes[0].set_xticks([0, 1, 2])
        axes[0].set_yticks([0, 1, 2])
        axes[0].set_xticklabels(['X', 'Y', 'Z'])
        axes[0].set_yticklabels(['Row1', 'Row2', 'Row3'])
        
        # Add text annotations
        for i in range(3):
            for j in range(3):
                axes[0].text(j, i, f'{self.camera_matrix[i, j]:.1f}', 
                           ha='center', va='center', color='white', fontweight='bold')
        
        plt.colorbar(im, ax=axes[0])
        
        # Parameters summary
        params_text = f"""
        Camera Parameters:
        -----------------
        Focal Length X: {fx:.2f} px
        Focal Length Y: {fy:.2f} px
        Principal Point: ({cx:.1f}, {cy:.1f})
        
        Field of View:
        -------------
        Horizontal FOV: {fov_x:.1f}°
        Vertical FOV: {fov_y:.1f}°
        
        Distortion Coefficients:
        -----------------------
        """
        dist_coeffs = self.dist_coeffs.flatten()
        for i, coeff in enumerate(dist_coeffs):
            params_text += f"k{i}: {coeff:.6f}\n"
        
        axes[1].text(0.1, 0.9, params_text, transform=axes[1].transAxes, 
                    fontfamily='monospace', fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
        axes[1].set_xticks([])
        axes[1].set_yticks([])
        axes[1].set_title('Parameter Summary')
        
        plt.tight_layout()
        plt.savefig('camera_parameters_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'focal_length_x': fx,
            'focal_length_y': fy,
            'principal_point': (cx, cy),
            'fov_x': fov_x,
            'fov_y': fov_y
        }
    
    def generate_calibration_report(self):
        """
        Generate a comprehensive calibration report
        """
        print("Generating calibration report...")
        
        report = {
            'calibration_info': self.calibration_data,
            'reprojection_stats': self.verification_results.get('reprojection_stats', {}),
            'undistortion_metrics': self.undistortion_metrics,
            'camera_parameters': self.analyze_camera_parameters()
        }
        
        # Print summary report
        print("\n" + "="*60)
        print("CALIBRATION VERIFICATION REPORT")
        print("="*60)
        
        print(f"\n1. CALIBRATION INFORMATION:")
        print(f"   - Pattern Type: {report['calibration_info'].get('pattern_type', 'Unknown')}")
        print(f"   - Grid Size: {report['calibration_info'].get('grid_size', 'Unknown')}")
        print(f"   - Images Used: {report['calibration_info'].get('num_calibration_images', 'Unknown')}")
        print(f"   - Calibration Date: {report['calibration_info'].get('calibration_date', 'Unknown')}")
        
        print(f"\n2. REPROJECTION ACCURACY:")
        stats = report['reprojection_stats']
        if stats:
            print(f"   - Mean Error: {stats.get('mean_error', 'N/A'):.3f} pixels")
            print(f"   - Standard Deviation: {stats.get('std_error', 'N/A'):.3f} pixels")
            print(f"   - RMSE: {stats.get('rmse', 'N/A'):.3f} pixels")
            print(f"   - Max Error: {stats.get('max_error', 'N/A'):.3f} pixels")
            print(f"   - Total Points: {stats.get('total_points', 'N/A')}")
            
            # Quality assessment
            mean_error = stats.get('mean_error', float('inf'))
            if mean_error < 0.1:
                quality = "EXCELLENT"
            elif mean_error < 0.3:
                quality = "GOOD"
            elif mean_error < 0.5:
                quality = "ACCEPTABLE"
            else:
                quality = "POOR"
            print(f"   - QUALITY ASSESSMENT: {quality}")
        
        print(f"\n3. CAMERA PARAMETERS:")
        params = report['camera_parameters']
        print(f"   - Focal Length: ({params.get('focal_length_x', 'N/A'):.1f}, {params.get('focal_length_y', 'N/A'):.1f}) px")
        print(f"   - Principal Point: ({params.get('principal_point', (0, 0))[0]:.1f}, {params.get('principal_point', (0, 0))[1]:.1f})")
        print(f"   - Field of View: ({params.get('fov_x', 'N/A'):.1f}°, {params.get('fov_y', 'N/A'):.1f}°)")
        
        print(f"\n4. UNDISTORTION QUALITY:")
        metrics = report['undistortion_metrics']
        if metrics:
            print(f"   - Edge Preservation: {metrics.get('edge_preservation', 'N/A'):.3f}")
            print(f"   - Sharpness Ratio: {metrics.get('sharpness_ratio', 'N/A'):.3f}")
        
        print("\n" + "="*60)
        
        return report

def main():
    """
    Main function to run comprehensive calibration verification
    """
    print("=== ADVANCED CALIBRATION VERIFICATION ===")
    
    # Initialize verifier
    verifier = CalibrationVerifier('camera_calibration.pkl')
    
    # 1. Reprojection error analysis
    print("\n1. PERFORMING REPROJECTION ERROR ANALYSIS...")
    all_errors, per_image_errors = verifier.compute_reprojection_error_analysis('resources/images/comp/*.png')
    verifier.plot_reprojection_error_analysis(all_errors, per_image_errors)
    
    # 2. Undistortion quality analysis
    print("\n2. ANALYZING UNDISTORTION QUALITY...")
    test_images = glob.glob('resources/images/comp/*.png')
    if test_images:
        undistorted, metrics = verifier.analyze_undistortion_quality(test_images[0])
        verifier.plot_undistortion_analysis(cv2.imread(test_images[0]), undistorted, metrics)
    
    # 3. Camera parameters analysis
    print("\n3. ANALYZING CAMERA PARAMETERS...")
    verifier.analyze_camera_parameters()
    
    # 4. Generate comprehensive report
    print("\n4. GENERATING COMPREHENSIVE REPORT...")
    report = verifier.generate_calibration_report()
    
    print("\n✓ Calibration verification completed!")
    print("✓ Visualizations saved as PNG files")
    print("✓ Report generated successfully")

if __name__ == "__main__":
    main()