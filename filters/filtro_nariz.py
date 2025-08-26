from .base_filter import filter_base
import cv2

class FiltroNariz(filter_base):
    def apply(self, frame, landmarks):
        # Dibuja un punto rojo en la punta de la nariz usando landmarks
        if landmarks:
            nose_landmark = landmarks[0].landmark[1]  # MediaPipe: punto 1 es la nariz
            h, w = frame.shape[:2]
            x = int(nose_landmark.x * w)
            y = int(nose_landmark.y * h)
            cv2.circle(frame, (x, y), 7, (0, 0, 255), -1)
        return frame
