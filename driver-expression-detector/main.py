"""Entry point for real-time driver expression monitoring."""

import cv2

from detector import DriverMonitor


def _open_camera():
    """Try common camera indices and return the first opened capture."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        for camera_index in [0, 1, 2]:
            cap = cv2.VideoCapture(camera_index, backend)
            if cap.isOpened():
                return cap
            cap.release()
    return None


def main() -> None:
    """Run webcam loop and display live detection UI."""
    monitor = DriverMonitor()
    cap = _open_camera()

    if cap is None:
        raise RuntimeError("Could not open webcam. Check camera permissions or device index.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            class_confidences, dominant, dominant_conf = monitor.process_frame(frame)
            frame = monitor.draw_ui(frame, class_confidences, dominant, dominant_conf)

            cv2.imshow("Driver Expression Detector", frame)

            # Exit when the user presses q.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting cleanly.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
