import argparse
import time
import cv2
import numpy as np
from fer import FER

def put_text(img, text, org, scale=0.7, thickness=2, bg=True):
    """Draw text with background."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    if bg:
        cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + 6), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)

def draw_box_and_label(frame, box, label):
    """Draw bounding box with emotion label."""
    x, y, w, h = box  # <-- fixed unpacking
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 255), 2)
    put_text(frame, label, (x, max(20, y - 8)))


def format_top_emotion(emotions):
    """Return the dominant emotion and confidence."""
    if not emotions:
        return "unknown", 0.0
    emo, conf = max(emotions.items(), key=lambda kv: kv[1])
    return emo, float(conf)

def analyze_single_image(path, use_mtcnn=True):
    """Detect emotions from a single image."""
    detector = FER(mtcnn=use_mtcnn)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    detections = detector.detect_emotions(img)

    if not detections:
        print("No faces detected.")
        put_text(img, "No face detected", (10, 30))
    else:
        for det in detections:
            top_emo, conf = format_top_emotion(det["emotions"])
            label = f"{top_emo} ({conf*100:.1f}%)"
            draw_box_and_label(img, det["box"], label)
            print(f"Detected: {label}")

    cv2.imshow("Emotion Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def analyze_webcam(cam_index=0, use_mtcnn=True):
    """Detect emotions in real-time using webcam."""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {cam_index}")

    detector = FER(mtcnn=use_mtcnn)
    prev_time = time.time()
    fps = 0.0

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.detect_emotions(frame)
        display = frame.copy()

        for det in detections:
            top_emo, conf = format_top_emotion(det["emotions"])
            label = f"{top_emo} ({conf*100:.1f}%)"
            draw_box_and_label(display, det["box"], label)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / (now - prev_time))
        prev_time = now
        put_text(display, f"FPS: {fps:.1f}", (10, 28))

        cv2.imshow("Real-Time Emotion Detection", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Facial Emotion Detection using FER CNN.")
    parser.add_argument("--image", type=str, help="Path to image file.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index.")
    parser.add_argument("--no-mtcnn", action="store_true", help="Disable MTCNN (faster, less accurate).")
    args = parser.parse_args()

    use_mtcnn = not args.no_mtcnn

    if args.image:
        analyze_single_image(args.image, use_mtcnn)
    else:
        analyze_webcam(cam_index=args.camera, use_mtcnn=use_mtcnn)

if __name__ == "__main__":
    main()
