import cv2

img = cv2.imread("image.jpg")
filtered = cv2.GaussianBlur(img, (5, 5), 0)

cv2.imshow("Original", img)
cv2.imshow("Filtered", filtered)
cv2.waitKey(0)
cv2.destroyAllWindows()
