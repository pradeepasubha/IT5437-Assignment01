import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# Read the image in grayscale
img = cv.imread(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\a1images\a1images\shells.tif", cv.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image not found. Check the file path.")

# Gaussian blur
blurred = cv.GaussianBlur(img, (7, 7), 1.5)

# Unsharp masking
k = 1.5
sharpened = cv.addWeighted(img, 1 + k, blurred, -k, 0)

# Save result
cv.imwrite(r"C:\Users\Administrator\Desktop\UOM\Sem3\Computer Vision - Dr Ranga\Assignment 01\shells_sharpened.png", sharpened)

# Display results
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(blurred, cmap='gray')
plt.title("Gaussian Blurred")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(sharpened, cmap='gray')
plt.title("Sharpened Image")
plt.axis("off")

plt.tight_layout()
plt.show()