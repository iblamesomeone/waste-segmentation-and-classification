import cv2

# Read grayscale image
img = cv2.imread("image.jpg", 0)

# Negative transformation
negative = 255 - img

cv2.imshow("Original", img)
cv2.imshow("Negative", negative)
cv2.waitKey(0)
cv2.destroyAllWindows()
