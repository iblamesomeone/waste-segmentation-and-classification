import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

print("OpenCV Version:", cv2.__version__)

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Unable to load Haar Cascade model!")

print("Face Detection Model Loaded Successfully!")

root = Tk()
root.withdraw()

# Image Face Detection
image_path = filedialog.askopenfilename(title="Select an Image")

image = cv2.imread(image_path)

if image is None:
    raise ValueError("Unable to read image!")

original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
)

print("Total Faces Detected:", len(faces))

result = image.copy()

for i, (x, y, w, h) in enumerate(faces):
    cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.putText(result, f"Face {i+1}", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
plt.imshow(result_rgb)
plt.title(f"Face Detection Output - {len(faces)} Faces")
plt.axis("off")
plt.show()

cv2.imwrite("face_detection_output.jpg", result)
print("Image Output Saved!")

# Video Face Detection
video_path = filedialog.askopenfilename(title="Select an MP4 Video")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Unable to open video!")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

writer = cv2.VideoWriter(
    "face_detection_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

total_frames = 0
total_detected = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detected_faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    for x, y, w, h in detected_faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, "Face", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Faces: {len(detected_faces)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    writer.write(frame)
    total_frames += 1
    total_detected += len(detected_faces)

cap.release()
writer.release()
root.destroy()

print("Video Processing Completed!")
print("Total Frames:", total_frames)
print("Total Face Detections:", total_detected)
print("Video saved as face_detection_video.mp4")
