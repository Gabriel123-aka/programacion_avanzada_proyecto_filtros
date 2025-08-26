import cv2
import numpy as np


class GlassFilter:
    def __init__(self, Temp_path, scale_factor, y_offset_ratio):
        self.rgba = cv2.imread(Temp_path, cv2.IMREAD_UNCHANGED)
        if self.rgba is None:
            raise ValueError(f"No se pudo cargar la imagen: {Temp_path}")
        self.scale_factor = float(scale_factor)
        self.y_offset_ratio = float(y_offset_ratio)

    def _eye_span_and_center(self, frame, landmarks):
        # Usa los landmarks de los ojos para calcular distancia y centro
        left_eye = landmarks[0].landmark[33]  # Ojo izquierdo
        right_eye = landmarks[0].landmark[263]  # Ojo derecho
        x_left, y_left = self.landmark_to_xy(left_eye, frame)
        x_right, y_right = self.landmark_to_xy(right_eye, frame)
        # Distancia euclidiana
        eye_span = np.sqrt((x_right - x_left) ** 2 + (y_right - y_left) ** 2)
        # Punto medio
        x_center = (x_left + x_right) // 2
        y_center = (y_left + y_right) // 2
        return eye_span, (x_center, y_center)

    def apply(self, frame, landmarks):
        if not landmarks:
            return frame
        eye_span, (x_center, y_center) = self._eye_span_and_center(frame, landmarks)
        oh, ow = self.rgba.shape[:2]
        # Usar landmarks de los ojos para posicionar los lentes
        left_eye = landmarks[0].landmark[33]  # Ojo izquierdo
        right_eye = landmarks[0].landmark[263]  # Ojo derecho
        x_left, y_left = self.landmark_to_xy(left_eye, frame)
        x_right, y_right = self.landmark_to_xy(right_eye, frame)
        # Distancia euclidiana
        eye_span = np.sqrt((x_right - x_left) ** 2 + (y_right - y_left) ** 2)
        # Punto medio
        x_center = (x_left + x_right) // 2
        y_center = (y_left + y_right) // 2
        new_w = max(120, int(frame.shape[1] * 0.45))
        new_h = max(40, int(oh * (new_w / ow)))
        glasses_resized = cv2.resize(self.rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)
        y = y_center - new_h // 2
        x = x_center - new_w // 2
        x = max(0, min(x, frame.shape[1] - new_w))
        y = max(0, min(y, frame.shape[0] - new_h))
        return self.overlay_rgba_on_bgr(frame, glasses_resized, x, y)

    def landmark_to_xy(self, landmark, frame):
        h, w = frame.shape[:2]
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        return x, y

    def overlay_rgba_on_bgr(self, frame, rgba, x, y):
        h, w = frame.shape[:2]
        oh, ow = rgba.shape[:2]
        x1, x2 = max(0, x), min(w, x + ow)
        y1, y2 = max(0, y), min(h, y + oh)
        crop_x1 = max(0, -x) if x < 0 else 0
        crop_x2 = ow - max(0, (x + ow) - w)
        crop_y1 = max(0, -y) if y < 0 else 0
        crop_y2 = oh - max(0, (y + oh) - h)
        crop = rgba[crop_y1:crop_y2, crop_x1:crop_x2]
        roi = frame[y1:y2, x1:x2]
        # Validar shapes antes de mezclar
        if crop.shape[0] == 0 or crop.shape[1] == 0 or roi.shape[0] == 0 or roi.shape[1] == 0:
            return frame
        # Asegurar que crop tenga 4 canales y roi tenga 3
        if crop.shape[2] != 4 or roi.shape[2] != 3:
            return frame
        rgb = crop[..., :3]
        alpha = crop[..., 3:4] / 255.0
        # Asegurar shapes compatibles
        if rgb.shape != roi.shape or alpha.shape[:2] != roi.shape[:2]:
            return frame
        blended = alpha * rgb + (1 - alpha) * roi
        roi[:] = blended.astype(np.uint8)
        return frame