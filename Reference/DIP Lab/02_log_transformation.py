import cv2
import numpy as np

# Read grayscale image
img = cv2.imread("image.jpg", 0)

# Log transformation
c = 255 / np.log(256)
log_img = c * np.log(1 + img)
log_img = np.uint8(log_img)

cv2.imshow("Original", img)
cv2.imshow("Log Transformed", log_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
