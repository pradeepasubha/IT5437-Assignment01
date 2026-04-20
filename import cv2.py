import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load runway image in grayscale
img = cv2.imread(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\runway.png", 0)

# Custom histogram equalization function
def my_hist_equalization(image):
    # Compute histogram
    hist = np.zeros(256, dtype=int)
    for pixel in image.flatten():
        hist[pixel] += 1

    # Compute cumulative distribution function (CDF)
    cdf = hist.cumsum()

    # Normalize the CDF
    cdf_min = cdf[np.nonzero(cdf)][0]
    total_pixels = image.size

    cdf_normalized = ((cdf - cdf_min) / (total_pixels - cdf_min)) * 255
    cdf_normalized = np.clip(cdf_normalized, 0, 255).astype(np.uint8)

    # Map original pixel values using normalized CDF
    equalized_image = cdf_normalized[image]

    return equalized_image

# Apply custom equalization
eq_img = my_hist_equalization(img)

# Save result
cv2.imwrite(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\runway_equalized.png", eq_img)

# Display original and equalized images
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Runway Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(eq_img, cmap='gray')
plt.title("Histogram Equalized Image")
plt.axis("off")

plt.show()

# Plot histograms
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(img.flatten(), bins=50, color='gray')
plt.title("Original Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")

plt.subplot(1, 2, 2)
plt.hist(eq_img.flatten(), bins=50, color='gray')
plt.title("Equalized Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")

plt.show()