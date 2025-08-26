import cv2
import numpy as np


class MustacheFilter:
	def __init__(self, png_paths, target_width_px, y_offset_px):
		# Inicializar lista de PNGs de mostacho desde main.py
		self.assets = png_paths
		self.asset_index = 0
		self.offset_x = 0
		# Cargar la imagen PNG del bigote con canal alfa
		self.overlay_rgba = cv2.imread(self.assets[self.asset_index], cv2.IMREAD_UNCHANGED)
		if self.overlay_rgba is None:
			raise ValueError(f"No se pudo cargar la imagen: {self.assets[self.asset_index]}")
		if self.overlay_rgba.shape[2] != 4:
			raise ValueError("La imagen debe tener 4 canales (RGBA)")
		# Guardar el ancho objetivo del bigote en píxeles
		self.target_width_px = int(target_width_px)
		# Guardar el desplazamiento vertical
		self.y_offset_px = int(y_offset_px)

	def next_asset(self):
		# Avanza al siguiente PNG en la lista y vuelve al primero si llega al final
		self.asset_index = (self.asset_index + 1) % len(self.assets)
		self.overlay_rgba = cv2.imread(self.assets[self.asset_index], cv2.IMREAD_UNCHANGED)
		if self.overlay_rgba is None:
			raise ValueError(f"No se pudo cargar la imagen: {self.assets[self.asset_index]}")
		if self.overlay_rgba.shape[2] != 4:
			raise ValueError("La imagen debe tener 4 canales (RGBA)")

	def add_offset_x(self, dx):
		# Mueve el mostacho horizontalmente sumando dx
		self.offset_x += int(dx)

	def landmark_to_xy(self, landmark, frame):
		h, w = frame.shape[:2]
		x = int(landmark.x * w)
		y = int(landmark.y * h)
		return x, y

	def apply(self, frame, landmarks):
		# Verifica que existan landmarks
		if not landmarks:
			return frame
		# Obtiene alto y ancho del overlay
		oh, ow = self.overlay_rgba.shape[:2]
		# Bigote tipo Whitebeard (solo el último): usar boca izquierda/derecha y nariz para mejor alineación
		# Todos los bigotes usan la lógica estándar (solo nariz)
		oh, ow = self.overlay_rgba.shape[:2]
		scale = self.target_width_px / ow
		new_w = int(ow * scale)
		new_h = int(oh * scale)
		nose_landmark = landmarks[0].landmark[1]
		x_nose, y_nose = self.landmark_to_xy(nose_landmark, frame)
		x = x_nose - new_w // 2
		y = y_nose + self.y_offset_px - new_h // 2
		mustache_resized = cv2.resize(self.overlay_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)
		# Superpone el bigote en el frame (solo si está dentro de los límites)
		y1, y2 = max(0, y), min(frame.shape[0], y + new_h)
		x1, x2 = max(0, x), min(frame.shape[1], x + new_w)
		mustache_crop = mustache_resized[0:(y2-y1), 0:(x2-x1)]
		alpha_s = mustache_crop[:, :, 3] / 255.0
		alpha_l = 1.0 - alpha_s
		for c in range(3):
			frame[y1:y2, x1:x2, c] = (alpha_s * mustache_crop[:, :, c] + alpha_l * frame[y1:y2, x1:x2, c]).astype(frame.dtype)
		return frame

	def overlay_rgba_on_bgr(self, frame, rgba, x, y):
		
		h, w = frame.shape[:2]
		oh, ow = rgba.shape[:2]
		# Calcular límites para el área de superposición
		x1, x2 = max(0, x), min(w, x + ow)
		y1, y2 = max(0, y), min(h, y + oh)
		# Recortar el PNG a la parte visible
		crop = rgba[0:(y2-y1), 0:(x2-x1)]
		# Seleccionar el área de destino en el frame
		roi = frame[y1:y2, x1:x2]
		# Separar canales RGB y Alpha
		rgb = crop[..., :3]
		alpha = crop[..., 3:4] / 255.0
		# Mezclar usando el canal alfa
		blended = alpha * rgb + (1 - alpha) * roi
		roi[:] = blended.astype(np.uint8)
