import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
img = cv2.imread(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\ronak-valobobhai-unsplash.jpg")

if img is None:
    raise ValueError("Image not loaded. Check path!")

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Otsu thresholding
threshold_value, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

print("Otsu Threshold Value:", threshold_value)

# Show grayscale and binary mask
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(binary, cmap='gray')
plt.title("Binary Mask using Otsu Thresholding")
plt.axis("off")

plt.show()

# Custom histogram equalization function
def my_hist_equalization(values):
    hist = np.zeros(256, dtype=int)
    for pixel in values:
        hist[pixel] += 1

    cdf = hist.cumsum()
    nonzero = np.nonzero(cdf)[0]
    if len(nonzero) == 0:
        return values

    cdf_min = cdf[nonzero[0]]
    total_pixels = len(values)

    cdf_normalized = ((cdf - cdf_min) / (total_pixels - cdf_min)) * 255
    cdf_normalized = np.clip(cdf_normalized, 0, 255).astype(np.uint8)

    return cdf_normalized[values]

# Apply equalization only to foreground
mask = binary == 255
equalized = gray.copy()

equalized[mask] = my_hist_equalization(gray[mask])

# Show result
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.imshow(gray, cmap='gray')
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(equalized, cmap='gray')
plt.title("Foreground Equalized")
plt.axis("off")

plt.show()

# Save result
cv2.imwrite(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\foreground_equalized.png", equalized)