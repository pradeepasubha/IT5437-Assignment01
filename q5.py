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

# ============================================================================
# Part (a): Compute a normalized 5×5 Gaussian kernel for σ=2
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
    # Create a coordinate grid centered at 0
    # For a 5×5 kernel, coordinates range from -2 to 2
    ax = np.arange(-size // 2 + 1, size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    
    # Compute the 2D Gaussian function
    # Formula: G(x,y) = (1/(2πσ²)) * exp(-(x² + y²)/(2σ²))
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    
    # Normalize so that the sum of all elements equals 1
    # This preserves the overall brightness of the image
    kernel = kernel / np.sum(kernel)
    
    return kernel

# Compute 5×5 Gaussian kernel with σ=2
kernel_5x5 = compute_gaussian_kernel(5, 2)

print("=" * 70)
print("Part (a): 5×5 Gaussian Kernel (σ=2)")
print("=" * 70)
print("\nKernel values:")
print(kernel_5x5)
print(f"\nSum of kernel (should be 1.0): {np.sum(kernel_5x5):.10f}")
print(f"Center value (maximum): {kernel_5x5[2, 2]:.6f}")
print(f"Corner value (minimum): {kernel_5x5[0, 0]:.6f}")

# ============================================================================
# Part (b): Visualize 51×51 Gaussian kernel as 3D surface plot
# ============================================================================

# Compute 51×51 Gaussian kernel
kernel_51x51 = compute_gaussian_kernel(51, 2)

# Create 3D surface plot
fig = plt.figure(figsize=(12, 5))

# Surface plot
ax1 = fig.add_subplot(121, projection='3d')
x = np.arange(-25, 26)
y = np.arange(-25, 26)
X, Y = np.meshgrid(x, y)
surf = ax1.plot_surface(X, Y, kernel_51x51, cmap='viridis', 
                        edgecolor='none', alpha=0.9)
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Kernel Value')
ax1.set_title('51×51 Gaussian Kernel (σ=2) - 3D Surface')
fig.colorbar(surf, ax=ax1, shrink=0.5)

# Heatmap for better visualization
ax2 = fig.add_subplot(122)
im = ax2.imshow(kernel_51x51, cmap='viridis', interpolation='nearest')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_title('51×51 Gaussian Kernel - Heatmap')
fig.colorbar(im, ax=ax2)

plt.tight_layout()
output_file = os.path.join(OUTPUT_DIR, 'gaussian_kernel_visualization.png')
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print("\n" + "=" * 70)
print("Part (b): 51×51 Gaussian Kernel Visualization")
print("=" * 70)
print(f"✓ 3D surface plot saved to: {output_file}")

# ============================================================================
# Part (c): Apply Gaussian smoothing using manually computed kernel
# ============================================================================

def manual_gaussian_blur(image, kernel):
    """
    Apply Gaussian blur using manual convolution with the computed kernel.
    
    Parameters:
    - image: input grayscale image
    - kernel: Gaussian kernel
    
    Returns:
    - blurred image
    """
    # Get image and kernel dimensions
    img_height, img_width = image.shape
    kernel_size = kernel.shape[0]
    pad = kernel_size // 2
    
    # Pad the image to handle borders
    # We use reflection padding to avoid edge artifacts
    padded_img = np.pad(image, pad, mode='reflect')
    
    # Initialize output image
    output = np.zeros_like(image, dtype=np.float64)
    
    # Perform convolution
    for i in range(img_height):
        for j in range(img_width):
            # Extract the region of interest
            region = padded_img[i:i+kernel_size, j:j+kernel_size]
            # Apply the kernel (element-wise multiplication and sum)
            output[i, j] = np.sum(region * kernel)
    
    # Convert back to uint8
    output = np.clip(output, 0, 255).astype(np.uint8)
    
    return output

# Load the Einstein image
einstein_img = cv.imread(IMAGE_PATH, cv.IMREAD_GRAYSCALE)

if einstein_img is None:
    print(f"Error: Could not load image from {IMAGE_PATH}")
    print("Please make sure einstein.png is in the correct directory!")
else:
    print("\n" + "=" * 70)
    print("Part (c): Manual Gaussian Blur")
    print("=" * 70)
    print(f"Image loaded from: {IMAGE_PATH}")
    print(f"Image shape: {einstein_img.shape}")
    print(f"Applying 5×5 Gaussian kernel (σ=2)...")
    
    # Apply manual Gaussian blur
    manual_blurred = manual_gaussian_blur(einstein_img, kernel_5x5)
    
    # Also use scipy's convolve2d for comparison (faster)
    from scipy.signal import convolve2d
    scipy_blurred = convolve2d(einstein_img, kernel_5x5, mode='same', boundary='symm')
    scipy_blurred = np.clip(scipy_blurred, 0, 255).astype(np.uint8)
    
    print("✓ Manual convolution completed!")
    
    # ========================================================================
    # Part (d): Apply Gaussian blur using OpenCV's built-in function
    # ========================================================================
    
    print("\n" + "=" * 70)
    print("Part (d): OpenCV GaussianBlur")
    print("=" * 70)
    
    # OpenCV's GaussianBlur
    # kernel size must be odd and positive
    # If sigma is 0, it's computed from kernel size
    opencv_blurred = cv.GaussianBlur(einstein_img, (5, 5), 2)
    
    print(f"Applied cv.GaussianBlur with kernel size (5,5) and σ=2")
    print("✓ OpenCV blur completed!")
    
    # ========================================================================
    # Comparison and Visualization
    # ========================================================================
    
    print("\n" + "=" * 70)
    print("Comparison of Methods")
    print("=" * 70)
    
    # Calculate differences
    diff_manual_opencv = np.abs(manual_blurred.astype(float) - opencv_blurred.astype(float))
    diff_scipy_opencv = np.abs(scipy_blurred.astype(float) - opencv_blurred.astype(float))
    
    print(f"Mean absolute difference (Manual vs OpenCV): {np.mean(diff_manual_opencv):.4f}")
    print(f"Max absolute difference (Manual vs OpenCV): {np.max(diff_manual_opencv):.4f}")
    print(f"Mean absolute difference (Scipy vs OpenCV): {np.mean(diff_scipy_opencv):.4f}")
    
    # Create comprehensive comparison plot
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(einstein_img, cmap='gray')
    axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Manual Gaussian blur
    axes[0, 1].imshow(manual_blurred, cmap='gray')
    axes[0, 1].set_title('Manual Gaussian Blur\n(Custom Convolution)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Scipy convolution (optimized)
    axes[0, 2].imshow(scipy_blurred, cmap='gray')
    axes[0, 2].set_title('Scipy Convolution\n(Optimized)', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # OpenCV Gaussian blur
    axes[1, 0].imshow(opencv_blurred, cmap='gray')
    axes[1, 0].set_title('OpenCV GaussianBlur\n(Built-in Function)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Difference map: Manual vs OpenCV
    im1 = axes[1, 1].imshow(diff_manual_opencv, cmap='hot', vmin=0, vmax=10)
    axes[1, 1].set_title(f'Difference: Manual vs OpenCV\n(Mean: {np.mean(diff_manual_opencv):.2f})', 
                         fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(im1, ax=axes[1, 1], fraction=0.046)
    
    # Difference map: Scipy vs OpenCV
    im2 = axes[1, 2].imshow(diff_scipy_opencv, cmap='hot', vmin=0, vmax=10)
    axes[1, 2].set_title(f'Difference: Scipy vs OpenCV\n(Mean: {np.mean(diff_scipy_opencv):.2f})', 
                         fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    plt.colorbar(im2, ax=axes[1, 2], fraction=0.046)
    
    plt.tight_layout()
    comparison_file = os.path.join(OUTPUT_DIR, 'gaussian_blur_comparison.png')
    plt.savefig(comparison_file, dpi=150, bbox_inches='tight')
    print(f"\n✓ Comparison visualization saved to: {comparison_file}")
    
    # Save individual results
    manual_file = os.path.join(OUTPUT_DIR, 'einstein_manual_blur.png')
    opencv_file = os.path.join(OUTPUT_DIR, 'einstein_opencv_blur.png')
    
    cv.imwrite(manual_file, manual_blurred)
    cv.imwrite(opencv_file, opencv_blurred)
    
    print(f"✓ Manual blur saved to: {manual_file}")
    print(f"✓ OpenCV blur saved to: {opencv_file}")
    
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("✓ Part (a): 5×5 Gaussian kernel computed")
    print("✓ Part (b): 51×51 kernel visualized as 3D surface")
    print("✓ Part (c): Manual Gaussian smoothing applied")
    print("✓ Part (d): OpenCV GaussianBlur applied")
    print(f"\nAll outputs saved to:\n{OUTPUT_DIR}")
    print("=" * 70)

# Show kernel details in a nice format
print("\n" + "=" * 70)
print("Understanding the Gaussian Kernel")
print("=" * 70)
print("""
Key Concepts:

1. What is a Gaussian kernel?
   - A weight matrix based on the Gaussian (normal) distribution
   - Center has highest weight, weights decrease with distance
   - Used for smoothing/blurring images

2. Why normalize?
   - Sum of all weights = 1.0
   - Preserves overall image brightness
   - Without normalization, image would become darker/brighter

3. Parameter σ (sigma):
   - Controls the spread of the Gaussian
   - Larger σ = more blur (weights spread out more)
   - Smaller σ = less blur (weights concentrated in center)

4. Convolution process:
   - Slide kernel over each pixel
   - Multiply kernel weights by pixel values
   - Sum results to get new pixel value
   - This is why blurring removes noise and detail

5. Differences between methods:
   - Manual: Slowest but educational (shows how it works)
   - Scipy: Fast, optimized implementation
   - OpenCV: Fastest, hardware-optimized
   - All produce nearly identical results!
""")

print("\n" + "=" * 70)
print("Files Generated:")
print("=" * 70)
print("1. gaussian_kernel_visualization.png - 3D plot of kernel")
print("2. gaussian_blur_comparison.png - Side-by-side comparison")
print("3. einstein_manual_blur.png - Result of manual method")
print("4. einstein_opencv_blur.png - Result of OpenCV method")
print("=" * 70)

# Don't show plots (just save them)
plt.close('all')
print("\n✓ All tasks completed successfully!")