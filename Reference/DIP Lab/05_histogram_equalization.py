import cv2

img = cv2.imread("image.jpg", 0)
equalized = cv2.equalizeHist(img)

cv2.imshow("Original", img)
cv2.imshow("Histogram Equalized", equalized)
cv2.waitKey(0)
cv2.destroyAllWindows()
