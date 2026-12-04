import cv2

img = cv2.imread("image.jpg", 0)
_, segmented = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

cv2.imshow("Original", img)
cv2.imshow("Segmented", segmented)
cv2.waitKey(0)
cv2.destroyAllWindows()
