import cv2
import urllib.request
from pupil_apriltags import Detector
import os


#  https://github.com/rgov/apriltag-pdfs/tree/main/tag36h11/us_letter/100mm
local_path = "tag36h11_100mm_id000.png"

# Load gray image
img = cv2.imread(local_path, cv2.IMREAD_GRAYSCALE)
print("shape:", img.shape)


detector = Detector(families="tag36h11")

results = detector.detect(img)
print("Detected:", len(results))


# Draw results
img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
for r in results:
    pts = r.corners.astype(int)
    for i in range(4):
        cv2.line(img_color, tuple(pts[i]), tuple(pts[(i+1)%4]), (0,255,0), 2)
    cv2.circle(img_color, tuple(r.center.astype(int)), 5, (0,0,255), -1)


cv2.namedWindow("AprilTag Detection", cv2.WINDOW_NORMAL)
cv2.imshow("AprilTag Detection", img_color)
cv2.resizeWindow("AprilTag Detection", 800, 800)
cv2.waitKey(0)
