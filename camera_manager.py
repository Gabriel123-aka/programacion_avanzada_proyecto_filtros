import numpy as np
import cv2 as cv 
import mediapipe as mp

class CameraManager:
    def __init__(self, camera_index=0):
        self.cap = cv.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise Exception("No se pudo abrir la cámara.")

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        # Imagen espejeada
        return cv.flip(frame, 1)

    def release(self):
        if self.cap:
            self.cap.release()
        cv.destroyAllWindows()
