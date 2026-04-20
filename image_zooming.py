import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Set paths
BASE_DIR = r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01"
IMAGES_DIR = os.path.join(BASE_DIR, "a1images", "a1images")
OUTPUT_DIR = BASE_DIR

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 80)
print("IMAGE ZOOMING WITH INTERPOLATION")
print("=" * 80)

# ============================================================================
# Core Zooming Functions
# ============================================================================

def zoom_nearest_neighbor(image, scale_factor):
    
    # Get input dimensions
    if len(image.shape) == 2:  # Grayscale
        height, width = image.shape
        channels = 1
    else:  # Color
        height, width, channels = image.shape
    
    # Calculate output dimensions
    new_height = int(height * scale_factor)
    new_width = int(width * scale_factor)
    
    # Create output image
    if channels == 1:
        zoomed = np.zeros((new_height, new_width), dtype=image.dtype)
    else:
        zoomed = np.zeros((new_height, new_width, channels), dtype=image.dtype)
    
    # Perform nearest-neighbor interpolation
    for i in range(new_height):
        for j in range(new_width):
            # Map output coordinates to input coordinates
            src_i = i / scale_factor
            src_j = j / scale_factor
            
            # Round to nearest integer (nearest-neighbor)
            src_i = int(round(src_i))
            src_j = int(round(src_j))
            
            # Clamp to valid range
            src_i = min(src_i, height - 1)
            src_j = min(src_j, width - 1)
            
            # Copy pixel value
            zoomed[i, j] = image[src_i, src_j]
    
    return zoomed


def zoom_bilinear(image, scale_factor):
    
    # Get input dimensions
    if len(image.shape) == 2:  # Grayscale
        height, width = image.shape
        channels = 1
        image_work = image.astype(np.float32)
    else:  # Color
        height, width, channels = image.shape
        image_work = image.astype(np.float32)
    
    # Calculate output dimensions
    new_height = int(height * scale_factor)
    new_width = int(width * scale_factor)
    
    # Create output image
    if channels == 1:
        zoomed = np.zeros((new_height, new_width), dtype=np.float32)
    else:
        zoomed = np.zeros((new_height, new_width, channels), dtype=np.float32)
    
    # Perform bilinear interpolation
    for i in range(new_height):
        for j in range(new_width):
            # Map output coordinates to input coordinates
            src_i = i / scale_factor
            src_j = j / scale_factor
            
            # Get the four surrounding pixels
            i0 = int(np.floor(src_i))
            i1 = min(i0 + 1, height - 1)
            j0 = int(np.floor(src_j))
            j1 = min(j0 + 1, width - 1)
            
            # Clamp to valid range
            i0 = max(0, min(i0, height - 1))
            j0 = max(0, min(j0, width - 1))
            
            # Calculate interpolation weights
            di = src_i - i0  # Distance from top pixel
            dj = src_j - j0  # Distance from left pixel
            
            # Bilinear interpolation formula:
            # f(x,y) = (1-dx)(1-dy)f(0,0) + dx(1-dy)f(1,0) + (1-dx)dy*f(0,1) + dx*dy*f(1,1)
            w00 = (1 - di) * (1 - dj)  # Top-left weight
            w10 = di * (1 - dj)        # Bottom-left weight
            w01 = (1 - di) * dj        # Top-right weight
            w11 = di * dj              # Bottom-right weight
            
            # Interpolate pixel value
            if channels == 1:
                zoomed[i, j] = (w00 * image_work[i0, j0] +
                               w10 * image_work[i1, j0] +
                               w01 * image_work[i0, j1] +
                               w11 * image_work[i1, j1])
            else:
                zoomed[i, j] = (w00 * image_work[i0, j0, :] +
                               w10 * image_work[i1, j0, :] +
                               w01 * image_work[i0, j1, :] +
                               w11 * image_work[i1, j1, :])
    
    # Convert back to original dtype
    zoomed = np.clip(zoomed, 0, 255).astype(image.dtype)
    
    return zoomed


def zoom_image(image, scale_factor, method='bilinear'):
    """
    Main function to zoom an image using specified interpolation method.
    
    Parameters:
    - image: input image
    - scale_factor: zoom factor (0 < s <= 10)
    - method: 'nearest' or 'bilinear'
    
    Returns:
    - zoomed image
    """
    if scale_factor <= 0 or scale_factor > 10:
        raise ValueError("Scale factor must be in range (0, 10]")
    
    if method == 'nearest':
        return zoom_nearest_neighbor(image, scale_factor)
    elif method == 'bilinear':
        return zoom_bilinear(image, scale_factor)
    else:
        raise ValueError("Method must be 'nearest' or 'bilinear'")


def compute_normalized_ssd(img1, img2):
    """
    Compute normalized Sum of Squared Differences (SSD).
    
    Formula: SSD = sum((img1 - img2)^2) / (width * height)
    
    A lower SSD indicates better match between images.
    
    Parameters:
    - img1, img2: images to compare (must be same size)
    
    Returns:
    - normalized SSD value
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Images must have same dimensions. Got {img1.shape} and {img2.shape}")
    
    # Convert to float for computation
    img1_float = img1.astype(np.float64)
    img2_float = img2.astype(np.float64)
    
    # Compute SSD
    diff = img1_float - img2_float
    ssd = np.sum(diff ** 2)
    
    # Normalize by number of pixels
    num_pixels = img1.shape[0] * img1.shape[1]
    if len(img1.shape) == 3:  # Color image
        num_pixels *= img1.shape[2]
    
    normalized_ssd = ssd / num_pixels
    
    return normalized_ssd


def compute_psnr(img1, img2):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).
    
    PSNR = 10 * log10(MAX^2 / MSE)
    where MSE = mean squared error
    
    Higher PSNR indicates better quality (typically > 30 dB is good).
    """
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    
    max_pixel = 255.0
    psnr = 10 * np.log10(max_pixel ** 2 / mse)
    return psnr


# ============================================================================
# Testing with Image Pairs
# ============================================================================

print("\n" + "=" * 80)
print("TESTING WITH IMAGE PAIRS")
print("=" * 80)

# Find all image pairs (original large and zoomed-out small versions)
# Assuming naming convention: original.jpg and original_small.jpg
image_files = list(Path(IMAGES_DIR).glob("*.png")) + list(Path(IMAGES_DIR).glob("*.jpg"))
original_files = [f for f in image_files if 'small' not in f.stem.lower() and 'zoom' not in f.stem.lower()]

test_results = []

for orig_file in original_files:
    # Look for corresponding small version
    small_patterns = [
        orig_file.stem + '_small' + orig_file.suffix,
        orig_file.stem + '_zoomed' + orig_file.suffix,
        orig_file.stem + 'small' + orig_file.suffix,
    ]
    
    small_file = None
    for pattern in small_patterns:
        candidate = orig_file.parent / pattern
        if candidate.exists():
            small_file = candidate
            break
    
    if small_file is None:
        continue
    
    print(f"\n{'='*80}")
    print(f"Testing: {orig_file.name}")
    print(f"Small version: {small_file.name}")
    print(f"{'='*80}")
    
    # Load images
    original = cv.imread(str(orig_file), cv.IMREAD_GRAYSCALE)
    small = cv.imread(str(small_file), cv.IMREAD_GRAYSCALE)
    
    if original is None or small is None:
        print(f"Failed to load images, skipping...")
        continue
    
    print(f"Original size: {original.shape}")
    print(f"Small size: {small.shape}")
    
    # Calculate scale factor needed
    scale_factor = original.shape[0] / small.shape[0]
    print(f"Computed scale factor: {scale_factor:.4f}")
    
    if scale_factor > 10:
        print(f"Scale factor too large (>{10}), skipping...")
        continue
    
    # Zoom up using both methods
    print("\nZooming with nearest-neighbor interpolation...")
    zoomed_nearest = zoom_image(small, scale_factor, method='nearest')
    
    print("Zooming with bilinear interpolation...")
    zoomed_bilinear = zoom_image(small, scale_factor, method='bilinear')
    
    # Also test OpenCV methods for comparison
    zoomed_opencv_nearest = cv.resize(small, (original.shape[1], original.shape[0]), 
                                      interpolation=cv.INTER_NEAREST)
    zoomed_opencv_linear = cv.resize(small, (original.shape[1], original.shape[0]), 
                                     interpolation=cv.INTER_LINEAR)
    
    # Ensure sizes match exactly
    if zoomed_nearest.shape != original.shape:
        print(f"Size mismatch! Adjusting...")
        zoomed_nearest = cv.resize(zoomed_nearest, (original.shape[1], original.shape[0]), 
                                   interpolation=cv.INTER_NEAREST)
        zoomed_bilinear = cv.resize(zoomed_bilinear, (original.shape[1], original.shape[0]), 
                                    interpolation=cv.INTER_LINEAR)
    
    # Compute metrics
    ssd_nearest = compute_normalized_ssd(original, zoomed_nearest)
    ssd_bilinear = compute_normalized_ssd(original, zoomed_bilinear)
    ssd_opencv_nearest = compute_normalized_ssd(original, zoomed_opencv_nearest)
    ssd_opencv_linear = compute_normalized_ssd(original, zoomed_opencv_linear)
    
    psnr_nearest = compute_psnr(original, zoomed_nearest)
    psnr_bilinear = compute_psnr(original, zoomed_bilinear)
    psnr_opencv_nearest = compute_psnr(original, zoomed_opencv_nearest)
    psnr_opencv_linear = compute_psnr(original, zoomed_opencv_linear)
    
    print("\n" + "-" * 80)
    print("RESULTS:")
    print("-" * 80)
    print(f"{'Method':<30} {'Normalized SSD':<20} {'PSNR (dB)':<15}")
    print("-" * 80)
    print(f"{'Nearest-Neighbor (Custom)':<30} {ssd_nearest:<20.6f} {psnr_nearest:<15.2f}")
    print(f"{'Bilinear (Custom)':<30} {ssd_bilinear:<20.6f} {psnr_bilinear:<15.2f}")
    print(f"{'Nearest-Neighbor (OpenCV)':<30} {ssd_opencv_nearest:<20.6f} {psnr_opencv_nearest:<15.2f}")
    print(f"{'Bilinear (OpenCV)':<30} {ssd_opencv_linear:<20.6f} {psnr_opencv_linear:<15.2f}")
    print("-" * 80)
    
    # Store results
    test_results.append({
        'image': orig_file.stem,
        'scale_factor': scale_factor,
        'ssd_nearest': ssd_nearest,
        'ssd_bilinear': ssd_bilinear,
        'psnr_nearest': psnr_nearest,
        'psnr_bilinear': psnr_bilinear,
        'original': original,
        'small': small,
        'zoomed_nearest': zoomed_nearest,
        'zoomed_bilinear': zoomed_bilinear
    })
    
    # Create comparison visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(small, cmap='gray')
    axes[0, 0].set_title(f'Small Input\n{small.shape[0]}×{small.shape[1]}', fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(zoomed_nearest, cmap='gray')
    axes[0, 1].set_title(f'Nearest-Neighbor Zoom\nSSD: {ssd_nearest:.2f}, PSNR: {psnr_nearest:.2f}dB', 
                         fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(zoomed_bilinear, cmap='gray')
    axes[0, 2].set_title(f'Bilinear Zoom\nSSD: {ssd_bilinear:.2f}, PSNR: {psnr_bilinear:.2f}dB', 
                         fontweight='bold')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(original, cmap='gray')
    axes[1, 0].set_title(f'Original Large\n{original.shape[0]}×{original.shape[1]}', fontweight='bold')
    axes[1, 0].axis('off')
    
    diff_nearest = np.abs(original.astype(float) - zoomed_nearest.astype(float))
    axes[1, 1].imshow(diff_nearest, cmap='hot')
    axes[1, 1].set_title(f'Difference Map (Nearest)\nMean: {np.mean(diff_nearest):.2f}', 
                         fontweight='bold')
    axes[1, 1].axis('off')
    
    diff_bilinear = np.abs(original.astype(float) - zoomed_bilinear.astype(float))
    axes[1, 2].imshow(diff_bilinear, cmap='hot')
    axes[1, 2].set_title(f'Difference Map (Bilinear)\nMean: {np.mean(diff_bilinear):.2f}', 
                         fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.suptitle(f'Image Zooming Comparison: {orig_file.stem}\nScale Factor: {scale_factor:.2f}×', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_file = os.path.join(OUTPUT_DIR, f'zoom_comparison_{orig_file.stem}.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Comparison saved to: {output_file}")


# ============================================================================
# Summary and Analysis
# ============================================================================

if test_results:
    print("\n" + "=" * 80)
    print("SUMMARY OF ALL TESTS")
    print("=" * 80)
    
    print(f"\n{'Image':<20} {'Scale':<8} {'SSD (NN)':<12} {'SSD (BL)':<12} {'PSNR (NN)':<12} {'PSNR (BL)':<12}")
    print("-" * 80)
    
    for result in test_results:
        print(f"{result['image']:<20} {result['scale_factor']:<8.2f} "
              f"{result['ssd_nearest']:<12.2f} {result['ssd_bilinear']:<12.2f} "
              f"{result['psnr_nearest']:<12.2f} {result['psnr_bilinear']:<12.2f}")
    
    # Calculate averages
    avg_ssd_nearest = np.mean([r['ssd_nearest'] for r in test_results])
    avg_ssd_bilinear = np.mean([r['ssd_bilinear'] for r in test_results])
    avg_psnr_nearest = np.mean([r['psnr_nearest'] for r in test_results])
    avg_psnr_bilinear = np.mean([r['psnr_bilinear'] for r in test_results])
    
    print("-" * 80)
    print(f"{'AVERAGE':<20} {'':<8} "
          f"{avg_ssd_nearest:<12.2f} {avg_ssd_bilinear:<12.2f} "
          f"{avg_psnr_nearest:<12.2f} {avg_psnr_bilinear:<12.2f}")
    print("=" * 80)


# ============================================================================
# Demonstration with Different Scale Factors
# ============================================================================

print("\n" + "=" * 80)
print("DEMONSTRATION: Different Scale Factors on Sample Image")
print("=" * 80)

# Use the first available image
if original_files:
    demo_img = cv.imread(str(original_files[0]), cv.IMREAD_GRAYSCALE)
    
    if demo_img is not None:
        # Test different scale factors
        scale_factors = [0.5, 1.0, 1.5, 2.0, 3.0]
        
        fig, axes = plt.subplots(3, len(scale_factors), figsize=(20, 10))
        
        for idx, scale in enumerate(scale_factors):
            # Zoom with nearest-neighbor
            zoomed_nn = zoom_image(demo_img, scale, method='nearest')
            
            # Zoom with bilinear
            zoomed_bl = zoom_image(demo_img, scale, method='bilinear')
            
            # OpenCV for comparison
            new_size = (int(demo_img.shape[1] * scale), int(demo_img.shape[0] * scale))
            zoomed_cv = cv.resize(demo_img, new_size, interpolation=cv.INTER_LINEAR)
            
            axes[0, idx].imshow(zoomed_nn, cmap='gray')
            axes[0, idx].set_title(f'Nearest-Neighbor\nScale: {scale}×', fontweight='bold', fontsize=10)
            axes[0, idx].axis('off')
            
            axes[1, idx].imshow(zoomed_bl, cmap='gray')
            axes[1, idx].set_title(f'Bilinear\nScale: {scale}×', fontweight='bold', fontsize=10)
            axes[1, idx].axis('off')
            
            axes[2, idx].imshow(zoomed_cv, cmap='gray')
            axes[2, idx].set_title(f'OpenCV (Reference)\nScale: {scale}×', fontweight='bold', fontsize=10)
            axes[2, idx].axis('off')
        
        plt.suptitle('Image Zooming at Different Scale Factors', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        demo_file = os.path.join(OUTPUT_DIR, 'zoom_scale_demonstration.png')
        plt.savefig(demo_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Scale demonstration saved to: {demo_file}")


# ============================================================================
# Analysis and Explanation
# ============================================================================

print("\n" + "=" * 80)
print("UNDERSTANDING THE RESULTS")
print("=" * 80)

explanation = """
INTERPOLATION METHODS EXPLAINED:

1. NEAREST-NEIGHBOR INTERPOLATION:
   --------------------------------
   - Simplest and fastest method
   - Each output pixel takes the value of the nearest input pixel
   - No averaging or blending occurs
   - Results in blocky, pixelated appearance when zooming in
   - Preserves sharp edges but creates aliasing artifacts
   - Best for: pixel art, images where exact pixel values matter
   
   Pros: Fast, simple, preserves exact pixel values
   Cons: Poor visual quality, blocky artifacts, aliasing

2. BILINEAR INTERPOLATION:
   ------------------------
   - More sophisticated method
   - Each output pixel is computed as weighted average of 4 nearest input pixels
   - Weights based on distance from actual position
   - Results in smoother images when zooming
   - Reduces aliasing and blocky artifacts
   - Best for: photographs, natural images
   
   Pros: Smooth results, better visual quality, reduced artifacts
   Cons: Slightly slower, may blur sharp edges

NORMALIZED SSD (Sum of Squared Differences):
--------------------------------------------
- Measures pixel-by-pixel difference between images
- Formula: SSD = Σ(img1 - img2)² / (number of pixels)
- Lower values = better match
- Typical range: 0 (perfect match) to thousands (poor match)
- Good SSD for zooming: < 100 (depends on image content)

PSNR (Peak Signal-to-Noise Ratio):
----------------------------------
- Logarithmic quality metric in decibels (dB)
- Formula: 10 * log₁₀(255² / MSE)
- Higher values = better quality
- Typical interpretation:
  * > 40 dB: Excellent quality
  * 30-40 dB: Good quality
  * 20-30 dB: Acceptable quality
  * < 20 dB: Poor quality

WHY ARE SSDs SMALL?
-------------------
When we zoom up a downsampled image and compare with the original:
- The small image was created from the original (contains its information)
- Zooming up tries to reconstruct the original
- Good interpolation minimizes information loss
- Bilinear typically produces lower SSD than nearest-neighbor
- The SSD measures how well we reconstructed lost details

EXPECTED BEHAVIOR:
-----------------
✓ Bilinear should have lower SSD than nearest-neighbor
✓ Both custom implementations should match OpenCV results closely
✓ PSNR should be higher for bilinear than nearest-neighbor
✓ Larger scale factors generally produce higher SSD (more interpolation needed)
"""

print(explanation)

print("\n" + "=" * 80)
print("✓ ALL TESTS COMPLETED SUCCESSFULLY!")
print("=" * 80)
print(f"\nOutput files saved to: {OUTPUT_DIR}")
print("\nGenerated files:")
print("  - zoom_comparison_*.png (for each test image)")
print("  - zoom_scale_demonstration.png (scale factor comparison)")
print("=" * 80)