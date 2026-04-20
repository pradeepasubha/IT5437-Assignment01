import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# Set output directory to your Windows path
OUTPUT_DIR = r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01"
IMAGE_PATH = os.path.join(OUTPUT_DIR, "a1images", "a1images", "einstein.png")

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("DERIVATIVE OF GAUSSIAN ANALYSIS")
print("=" * 80)

# ============================================================================
# Part (a): Mathematical Derivation
# ============================================================================

print("\n" + "=" * 80)
print("Part (a): Mathematical Derivation of Gaussian Derivatives")
print("=" * 80)

derivation = """
Given: G(x,y) = (1/(2πσ²)) * exp(-(x² + y²)/(2σ²))

To find: ∂G/∂x and ∂G/∂y

DERIVATION FOR ∂G/∂x:
--------------------
Step 1: Apply the chain rule to differentiate G with respect to x
        ∂G/∂x = ∂/∂x[(1/(2πσ²)) * exp(-(x² + y²)/(2σ²))]

Step 2: The constant (1/(2πσ²)) factors out
        ∂G/∂x = (1/(2πσ²)) * ∂/∂x[exp(-(x² + y²)/(2σ²))]

Step 3: Apply chain rule: d/dx[exp(f(x))] = exp(f(x)) * f'(x)
        Here, f(x) = -(x² + y²)/(2σ²)
        f'(x) = ∂/∂x[-(x² + y²)/(2σ²)] = -2x/(2σ²) = -x/σ²

Step 4: Substitute back
        ∂G/∂x = (1/(2πσ²)) * exp(-(x² + y²)/(2σ²)) * (-x/σ²)

Step 5: Recognize that (1/(2πσ²)) * exp(-(x² + y²)/(2σ²)) = G(x,y)
        ∂G/∂x = G(x,y) * (-x/σ²)
        
        Therefore: ∂G/∂x = -(x/σ²) * G(x,y)  ✓

DERIVATION FOR ∂G/∂y:
--------------------
By symmetry, following the same steps:
        ∂G/∂y = -(y/σ²) * G(x,y)  ✓

PHYSICAL INTERPRETATION:
-----------------------
- These derivatives detect edges in the x and y directions
- The negative sign indicates the direction of intensity change
- The factor (x/σ²) or (y/σ²) weights the derivative by distance from center
- Combined with Gaussian smoothing for noise reduction
"""

print(derivation)

# ============================================================================
# Part (b): Compute 5×5 Derivative-of-Gaussian Kernels
# ============================================================================

def compute_gaussian_kernel(size, sigma):
    """
    Compute a normalized Gaussian kernel.
    
    Parameters:
    - size: kernel size (e.g., 5 for a 5×5 kernel)
    - sigma: standard deviation of the Gaussian distribution
    
    Returns:
    - normalized Gaussian kernel
    """
    ax = np.arange(-size // 2 + 1, size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    
    # Compute the 2D Gaussian function
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    
    # Normalize
    kernel = kernel / np.sum(kernel)
    
    return kernel, xx, yy

def compute_dog_kernels(size, sigma):
    """
    Compute Derivative of Gaussian (DoG) kernels for x and y directions.
    
    Using the formulas:
    ∂G/∂x = -(x/σ²) * G(x,y)
    ∂G/∂y = -(y/σ²) * G(x,y)
    
    Parameters:
    - size: kernel size (e.g., 5 for a 5×5 kernel)
    - sigma: standard deviation
    
    Returns:
    - dog_x: derivative in x-direction
    - dog_y: derivative in y-direction
    """
    # Get Gaussian kernel and coordinate grids
    gaussian, xx, yy = compute_gaussian_kernel(size, sigma)
    
    # Apply the derivative formulas
    dog_x = -(xx / (sigma**2)) * gaussian
    dog_y = -(yy / (sigma**2)) * gaussian
    
    # Normalize to have zero sum (important for edge detection)
    # and scale for better visualization
    dog_x = dog_x - np.mean(dog_x)
    dog_y = dog_y - np.mean(dog_y)
    
    return dog_x, dog_y

# Compute 5×5 DoG kernels for σ=2
dog_x_5x5, dog_y_5x5 = compute_dog_kernels(5, 2)

print("\n" + "=" * 80)
print("Part (b): 5×5 Derivative of Gaussian Kernels (σ=2)")
print("=" * 80)

print("\n∂G/∂x kernel (detects vertical edges):")
print(dog_x_5x5)
print(f"Sum: {np.sum(dog_x_5x5):.10f} (should be ≈0 for derivative)")
print(f"Max value: {np.max(dog_x_5x5):.6f}")
print(f"Min value: {np.min(dog_x_5x5):.6f}")

print("\n∂G/∂y kernel (detects horizontal edges):")
print(dog_y_5x5)
print(f"Sum: {np.sum(dog_y_5x5):.10f} (should be ≈0 for derivative)")
print(f"Max value: {np.max(dog_y_5x5):.6f}")
print(f"Min value: {np.min(dog_y_5x5):.6f}")

# ============================================================================
# Part (c): Visualize 51×51 DoG Kernel as 3D Surface
# ============================================================================

print("\n" + "=" * 80)
print("Part (c): 51×51 Derivative of Gaussian Visualization")
print("=" * 80)

# Compute 51×51 DoG kernels
dog_x_51x51, dog_y_51x51 = compute_dog_kernels(51, 2)

# Create comprehensive visualization
fig = plt.figure(figsize=(16, 10))

# 3D surface plot for ∂G/∂x
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
x = np.arange(-25, 26)
y = np.arange(-25, 26)
X, Y = np.meshgrid(x, y)
surf1 = ax1.plot_surface(X, Y, dog_x_51x51, cmap='RdBu_r', 
                         edgecolor='none', alpha=0.9)
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Kernel Value')
ax1.set_title('∂G/∂x - 3D Surface (σ=2)', fontweight='bold')
fig.colorbar(surf1, ax=ax1, shrink=0.5)

# 3D surface plot for ∂G/∂y
ax2 = fig.add_subplot(2, 3, 2, projection='3d')
surf2 = ax2.plot_surface(X, Y, dog_y_51x51, cmap='RdBu_r', 
                         edgecolor='none', alpha=0.9)
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Kernel Value')
ax2.set_title('∂G/∂y - 3D Surface (σ=2)', fontweight='bold')
fig.colorbar(surf2, ax=ax2, shrink=0.5)

# Heatmap for ∂G/∂x
ax3 = fig.add_subplot(2, 3, 4)
im1 = ax3.imshow(dog_x_51x51, cmap='RdBu_r', interpolation='nearest')
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_title('∂G/∂x - Heatmap\n(Detects Vertical Edges)', fontweight='bold')
fig.colorbar(im1, ax=ax3)

# Heatmap for ∂G/∂y
ax4 = fig.add_subplot(2, 3, 5)
im2 = ax4.imshow(dog_y_51x51, cmap='RdBu_r', interpolation='nearest')
ax4.set_xlabel('X')
ax4.set_ylabel('Y')
ax4.set_title('∂G/∂y - Heatmap\n(Detects Horizontal Edges)', fontweight='bold')
fig.colorbar(im2, ax=ax4)

# Cross-sections to show the derivative shape
ax5 = fig.add_subplot(2, 3, 3)
center = 25
ax5.plot(x, dog_x_51x51[center, :], 'b-', linewidth=2, label='∂G/∂x (horizontal slice)')
ax5.plot(x, dog_y_51x51[:, center], 'r-', linewidth=2, label='∂G/∂y (vertical slice)')
ax5.axhline(y=0, color='k', linestyle='--', alpha=0.3)
ax5.axvline(x=0, color='k', linestyle='--', alpha=0.3)
ax5.grid(True, alpha=0.3)
ax5.set_xlabel('Position')
ax5.set_ylabel('Kernel Value')
ax5.set_title('Cross-sections through Center', fontweight='bold')
ax5.legend()

# Show kernel statistics
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')
stats_text = f"""
KERNEL STATISTICS (51×51, σ=2)

∂G/∂x (Vertical Edge Detector):
  Sum: {np.sum(dog_x_51x51):.6f}
  Max: {np.max(dog_x_51x51):.6f}
  Min: {np.min(dog_x_51x51):.6f}
  Range: {np.max(dog_x_51x51) - np.min(dog_x_51x51):.6f}

∂G/∂y (Horizontal Edge Detector):
  Sum: {np.sum(dog_y_51x51):.6f}
  Max: {np.max(dog_y_51x51):.6f}
  Min: {np.min(dog_y_51x51):.6f}
  Range: {np.max(dog_y_51x51) - np.min(dog_y_51x51):.6f}

Properties:
  • Sum ≈ 0 (derivative property)
  • Positive & negative lobes
  • Zero-crossing at center
  • Detects edges in respective directions
"""
ax6.text(0.1, 0.5, stats_text, fontfamily='monospace', fontsize=10, 
         verticalalignment='center')

plt.tight_layout()
viz_file = os.path.join(OUTPUT_DIR, 'dog_kernel_visualization.png')
plt.savefig(viz_file, dpi=150, bbox_inches='tight')
print(f"✓ 3D surface plots saved to: {viz_file}")

# ============================================================================
# Part (d): Apply DoG Kernels to Image
# ============================================================================

def apply_convolution(image, kernel):
    """
    Apply convolution with a kernel to an image.
    """
    from scipy.signal import convolve2d
    result = convolve2d(image, kernel, mode='same', boundary='symm')
    return result

# Load the Einstein image
einstein_img = cv.imread(IMAGE_PATH, cv.IMREAD_GRAYSCALE)

if einstein_img is None:
    print(f"Error: Could not load image from {IMAGE_PATH}")
else:
    print("\n" + "=" * 80)
    print("Part (d): Apply Derivative of Gaussian to Image")
    print("=" * 80)
    print(f"Image loaded from: {IMAGE_PATH}")
    print(f"Image shape: {einstein_img.shape}")
    
    # Apply DoG kernels
    print("Applying ∂G/∂x kernel...")
    gradient_x = apply_convolution(einstein_img.astype(float), dog_x_5x5)
    
    print("Applying ∂G/∂y kernel...")
    gradient_y = apply_convolution(einstein_img.astype(float), dog_y_5x5)
    
    # Compute gradient magnitude
    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    
    # Compute gradient direction
    gradient_direction = np.arctan2(gradient_y, gradient_x) * 180 / np.pi
    
    print("✓ DoG gradients computed!")
    print(f"Gradient X - Min: {np.min(gradient_x):.2f}, Max: {np.max(gradient_x):.2f}")
    print(f"Gradient Y - Min: {np.min(gradient_y):.2f}, Max: {np.max(gradient_y):.2f}")
    print(f"Magnitude - Min: {np.min(gradient_magnitude):.2f}, Max: {np.max(gradient_magnitude):.2f}")
    
    # ========================================================================
    # Part (e): Compare with Sobel Operator
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("Part (e): OpenCV Sobel Operator Comparison")
    print("=" * 80)
    
    # Apply Sobel operator
    sobel_x = cv.Sobel(einstein_img, cv.CV_64F, 1, 0, ksize=5)
    sobel_y = cv.Sobel(einstein_img, cv.CV_64F, 0, 1, ksize=5)
    
    # Compute Sobel magnitude
    sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_direction = np.arctan2(sobel_y, sobel_x) * 180 / np.pi
    
    print("✓ Sobel gradients computed!")
    print(f"Sobel X - Min: {np.min(sobel_x):.2f}, Max: {np.max(sobel_x):.2f}")
    print(f"Sobel Y - Min: {np.min(sobel_y):.2f}, Max: {np.max(sobel_y):.2f}")
    print(f"Magnitude - Min: {np.min(sobel_magnitude):.2f}, Max: {np.max(sobel_magnitude):.2f}")
    
    # Calculate differences
    diff_x = np.abs(gradient_x - sobel_x)
    diff_y = np.abs(gradient_y - sobel_y)
    diff_mag = np.abs(gradient_magnitude - sobel_magnitude)
    
    print("\n" + "=" * 80)
    print("COMPARISON ANALYSIS")
    print("=" * 80)
    print(f"Mean absolute difference (X gradients): {np.mean(diff_x):.4f}")
    print(f"Mean absolute difference (Y gradients): {np.mean(diff_y):.4f}")
    print(f"Mean absolute difference (Magnitude): {np.mean(diff_mag):.4f}")
    
    # Create comprehensive comparison visualization
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Row 1: Original and gradients
    axes[0, 0].imshow(einstein_img, cmap='gray')
    axes[0, 0].set_title('Original Image', fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(gradient_x, cmap='RdBu_r')
    axes[0, 1].set_title('DoG: ∂G/∂x\n(Vertical Edges)', fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(gradient_y, cmap='RdBu_r')
    axes[0, 2].set_title('DoG: ∂G/∂y\n(Horizontal Edges)', fontweight='bold')
    axes[0, 2].axis('off')
    
    axes[0, 3].imshow(gradient_magnitude, cmap='hot')
    axes[0, 3].set_title('DoG: Gradient Magnitude', fontweight='bold')
    axes[0, 3].axis('off')
    
    # Row 2: Sobel results
    axes[1, 0].imshow(einstein_img, cmap='gray')
    axes[1, 0].set_title('Original Image', fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(sobel_x, cmap='RdBu_r')
    axes[1, 1].set_title('Sobel: X Gradient\n(Vertical Edges)', fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(sobel_y, cmap='RdBu_r')
    axes[1, 2].set_title('Sobel: Y Gradient\n(Horizontal Edges)', fontweight='bold')
    axes[1, 2].axis('off')
    
    axes[1, 3].imshow(sobel_magnitude, cmap='hot')
    axes[1, 3].set_title('Sobel: Gradient Magnitude', fontweight='bold')
    axes[1, 3].axis('off')
    
    # Row 3: Differences and analysis
    im1 = axes[2, 0].imshow(diff_x, cmap='viridis')
    axes[2, 0].set_title(f'Difference: X Gradients\n(Mean: {np.mean(diff_x):.2f})', 
                         fontweight='bold')
    axes[2, 0].axis('off')
    plt.colorbar(im1, ax=axes[2, 0], fraction=0.046)
    
    im2 = axes[2, 1].imshow(diff_y, cmap='viridis')
    axes[2, 1].set_title(f'Difference: Y Gradients\n(Mean: {np.mean(diff_y):.2f})', 
                         fontweight='bold')
    axes[2, 1].axis('off')
    plt.colorbar(im2, ax=axes[2, 1], fraction=0.046)
    
    im3 = axes[2, 2].imshow(diff_mag, cmap='viridis')
    axes[2, 2].set_title(f'Difference: Magnitude\n(Mean: {np.mean(diff_mag):.2f})', 
                         fontweight='bold')
    axes[2, 2].axis('off')
    plt.colorbar(im3, ax=axes[2, 2], fraction=0.046)
    
    # Statistics panel
    axes[2, 3].axis('off')
    comparison_text = f"""
COMPARISON SUMMARY

DoG vs Sobel Differences:
  X Gradient:
    Mean: {np.mean(diff_x):.2f}
    Max:  {np.max(diff_x):.2f}
    
  Y Gradient:
    Mean: {np.mean(diff_y):.2f}
    Max:  {np.max(diff_y):.2f}
    
  Magnitude:
    Mean: {np.mean(diff_mag):.2f}
    Max:  {np.max(diff_mag):.2f}

Key Observations:
• Both detect edges effectively
• DoG: Gaussian-based, smoother
• Sobel: Integer weights, faster
• Similar edge locations
• Different magnitude scaling
    """
    axes[2, 3].text(0.1, 0.5, comparison_text, fontfamily='monospace', 
                    fontsize=9, verticalalignment='center')
    
    plt.tight_layout()
    comparison_file = os.path.join(OUTPUT_DIR, 'dog_sobel_comparison.png')
    plt.savefig(comparison_file, dpi=150, bbox_inches='tight')
    print(f"\n✓ Comparison visualization saved to: {comparison_file}")
    
    # Save individual gradient images
    # Normalize for saving
    def normalize_for_display(img):
        img_norm = img - np.min(img)
        img_norm = img_norm / np.max(img_norm) * 255
        return img_norm.astype(np.uint8)
    
    cv.imwrite(os.path.join(OUTPUT_DIR, 'dog_gradient_x.png'), 
               normalize_for_display(gradient_x))
    cv.imwrite(os.path.join(OUTPUT_DIR, 'dog_gradient_y.png'), 
               normalize_for_display(gradient_y))
    cv.imwrite(os.path.join(OUTPUT_DIR, 'dog_gradient_magnitude.png'), 
               normalize_for_display(gradient_magnitude))
    cv.imwrite(os.path.join(OUTPUT_DIR, 'sobel_gradient_magnitude.png'), 
               normalize_for_display(sobel_magnitude))
    
    print("\n" + "=" * 80)
    print("KEY DIFFERENCES: DoG vs Sobel")
    print("=" * 80)
    
    differences = """
1. MATHEMATICAL BASIS:
   DoG (Derivative of Gaussian):
   - Based on continuous Gaussian function derivatives
   - Formula: ∂G/∂x = -(x/σ²) * G(x,y)
   - Smooth, analytically derived weights
   
   Sobel:
   - Based on discrete approximation of derivatives
   - Uses integer weights: [-1, 0, 1] combined with smoothing [1, 2, 1]
   - Designed for computational efficiency

2. KERNEL WEIGHTS:
   DoG:
   - Continuous, floating-point values
   - Symmetric, smooth falloff
   - Controlled by σ parameter
   
   Sobel:
   - Integer values for speed
   - Fixed pattern regardless of size
   - Example 3×3: [[-1,0,1], [-2,0,2], [-1,0,1]]

3. NOISE HANDLING:
   DoG:
   - Inherent Gaussian smoothing (controlled by σ)
   - Better noise suppression for larger σ
   - Smooths before differentiating
   
   Sobel:
   - Fixed smoothing (less flexible)
   - Moderate noise handling
   - Good balance of speed and quality

4. PERFORMANCE:
   DoG:
   - Slower (floating-point operations)
   - More flexible (adjustable σ)
   - Better for theoretical analysis
   
   Sobel:
   - Faster (integer operations, optimized in OpenCV)
   - Fixed behavior
   - Industry standard for real-time applications

5. APPLICATIONS:
   DoG:
   - Research and analysis
   - When noise levels vary
   - Scale-space analysis
   - Feature detection (SIFT, etc.)
   
   Sobel:
   - Real-time edge detection
   - Embedded systems
   - Standard computer vision pipelines
   - Canny edge detector (uses Sobel internally)
    """
    
    print(differences)
    
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print("✓ Part (a): Mathematical derivation shown")
    print("✓ Part (b): 5×5 DoG kernels computed for σ=2")
    print("✓ Part (c): 51×51 DoG kernels visualized as 3D surfaces")
    print("✓ Part (d): DoG kernels applied to Einstein image")
    print("✓ Part (e): Compared with Sobel operator")
    print(f"\nAll outputs saved to:\n{OUTPUT_DIR}")
    print("=" * 80)
    
    plt.close('all')
    print("\n✓ All tasks completed successfully!")