import cv2
import numpy as np

# Read grayscale image
img = cv2.imread("image.jpg", 0)

# Gamma transformation
gamma = 0.5
result = 255 * (img / 255.0) ** gamma
result = np.uint8(result)

cv2.imshow("Original", img)
cv2.imshow("Gamma Transformed", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
