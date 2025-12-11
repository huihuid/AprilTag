
import cv2
import time
from pupil_apriltags import Detector


def main(camera_index=0, families="tag36h11"):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Cannot open camera, index={camera_index}")
        return

    detector = Detector(families=families)

    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Cannot read frame from camera, exiting")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            results = detector.detect(gray)

            # Draw results similar to example1
            img_color = frame.copy()
            for r in results:
                pts = r.corners.astype(int)
                for i in range(4):
                    cv2.line(img_color, tuple(pts[i]), tuple(pts[(i+1)%4]), (0,255,0), 2)
                cv2.circle(img_color, tuple(r.center.astype(int)), 5, (0,0,255), -1)
                # draw id near center
                try:
                    pos = tuple((r.center + [10, -10]).astype(int))
                except Exception:
                    pos = tuple(r.center.astype(int) + (10, -10))
                cv2.putText(img_color, str(r.tag_id), pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

            # FPS calculation
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else (1.0 / dt)

            # Overlays: detection count and fps
            cv2.putText(img_color, f"Detected: {len(results)}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
            cv2.putText(img_color, f"FPS: {fps:.1f}", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            cv2.imshow("AprilTag Realtime", img_color)

            key = cv2.waitKey(1) & 0xFF
            # press 'q' or ESC to quit
            if key == ord('q') or key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # default camera index 0. Change to the desired camera index
    main(camera_index=0, families="tag36h11")
