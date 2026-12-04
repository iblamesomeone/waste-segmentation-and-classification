import cv2
import numpy as np

img = cv2.imread("image.jpg", 0)
kernel = np.ones((5, 5), np.uint8)

erosion = cv2.erode(img, kernel)
dilation = cv2.dilate(img, kernel)

cv2.imshow("Erosion", erosion)
cv2.imshow("Dilation", dilation)
cv2.waitKey(0)
cv2.destroyAllWindows()
