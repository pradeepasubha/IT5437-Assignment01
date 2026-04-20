import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------
# (a) Manual bilateral filter for grayscale images
# ---------------------------------------------------
def bilateral_filter_manual(img, d, sigma_s, sigma_r):
    """
    Manual implementation of bilateral filtering for grayscale images.

    Parameters:
        img      : input grayscale image
        d        : kernel diameter
        sigma_s  : spatial standard deviation
        sigma_r  : range (intensity) standard deviation

    Returns:
        output   : filtered grayscale image
    """
    pad = d // 2
    padded = np.pad(img, pad, mode='reflect')
    output = np.zeros_like(img, dtype=np.float32)

    # Create spatial Gaussian kernel
    spatial = np.zeros((d, d), dtype=np.float32)
    for i in range(d):
        for j in range(d):
            x = i - pad
            y = j - pad
            spatial[i, j] = np.exp(-(x*x + y*y) / (2 * sigma_s * sigma_s))

    h, w = img.shape

    for i in range(h):
        for j in range(w):
            region = padded[i:i+d, j:j+d]
            center = padded[i+pad, j+pad]

            # Range Gaussian based on intensity difference
            range_kernel = np.exp(-((region - center) ** 2) / (2 * sigma_r * sigma_r))

            # Combined bilateral weights
            weights = spatial * range_kernel
            output[i, j] = np.sum(weights * region) / np.sum(weights)

    return np.clip(output, 0, 255).astype(np.uint8)

# ---------------------------------------------------
# Read image
# ---------------------------------------------------
img = cv.imread(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\a1images\a1images\emma.jpg", cv.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image not found. Check the file path.")

# ---------------------------------------------------
# (b) Gaussian smoothing using OpenCV
# ---------------------------------------------------
gaussian_result = cv.GaussianBlur(img, (7, 7), 1.5)

# ---------------------------------------------------
# (c) Bilateral filtering using OpenCV
# ---------------------------------------------------
bilateral_opencv = cv.bilateralFilter(img, d=7, sigmaColor=75, sigmaSpace=50)

# ---------------------------------------------------
# (d) Manual bilateral filtering
# ---------------------------------------------------
bilateral_manual = bilateral_filter_manual(img, d=7, sigma_s=50, sigma_r=75)

# ---------------------------------------------------
# Save outputs
# ---------------------------------------------------
cv.imwrite(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\emma_gaussian.png", gaussian_result)
cv.imwrite(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\emma_bilateral_opencv.png", bilateral_opencv)
cv.imwrite(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\emma_bilateral_manual.png", bilateral_manual)

# ---------------------------------------------------
# Display results
# ---------------------------------------------------
plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gaussian_result, cmap='gray')
plt.title("Gaussian Smoothing")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(bilateral_opencv, cmap='gray')
plt.title("OpenCV Bilateral Filter")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(bilateral_manual, cmap='gray')
plt.title("Manual Bilateral Filter")
plt.axis("off")

plt.tight_layout()
plt.show()