import numpy as np

def gaussian_derivative_kernel(size, sigma, direction='x'):
    ax = np.arange(-(size//2), size//2 + 1)
    xx, yy = np.meshgrid(ax, ax)

    # Gaussian
    G = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    G = G / np.sum(G)

    if direction == 'x':
        kernel = -(xx / sigma**2) * G
    else:
        kernel = -(yy / sigma**2) * G

    # Normalize (important for stability)
    kernel = kernel - np.mean(kernel)

    return kernel

kx = gaussian_derivative_kernel(5, 2, 'x')
ky = gaussian_derivative_kernel(5, 2, 'y')

print("Derivative kernel (x-direction):\n", kx)
print("\nDerivative kernel (y-direction):\n", ky)

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

kernel_51 = gaussian_derivative_kernel(51, 2, 'x')

x = np.arange(-(51//2), 51//2 + 1)
y = np.arange(-(51//2), 51//2 + 1)
X, Y = np.meshgrid(x, y)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, kernel_51, cmap='viridis')

ax.set_title("Derivative of Gaussian (X-direction)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Value")

plt.show()

##

import cv2 as cv

img = cv.imread("your_image.jpg", cv.IMREAD_GRAYSCALE)

gx = cv.filter2D(img, -1, kx)
gy = cv.filter2D(img, -1, ky)

# Gradient magnitude
grad_mag = np.sqrt(gx**2 + gy**2)

# Display
import matplotlib.pyplot as plt

plt.figure(figsize=(12,4))

plt.subplot(1,4,1)
plt.imshow(img, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1,4,2)
plt.imshow(gx, cmap='gray')
plt.title("Gx")
plt.axis('off')

plt.subplot(1,4,3)
plt.imshow(gy, cmap='gray')
plt.title("Gy")
plt.axis('off')

plt.subplot(1,4,4)
plt.imshow(grad_mag, cmap='gray')
plt.title("Gradient Magnitude")
plt.axis('off')

plt.show()