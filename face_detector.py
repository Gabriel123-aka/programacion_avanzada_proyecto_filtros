


import mediapipe as mp

class FaceDetector:
	def __init__(self, static_image_mode: bool, max_num_faces: int, refine_landmarks: bool, min_detection_confidence: float, min_tracking_confidence: float):
		# Guardar parámetros
		self.static_image_mode = static_image_mode
		self.max_num_faces = max_num_faces
		self.refine_landmarks = refine_landmarks
		self.min_detection_confidence = min_detection_confidence
		self.min_tracking_confidence = min_tracking_confidence
		# Guardar el módulo de FaceMesh
		self.mp_face_mesh = mp.solutions.face_mesh
		# Crear el objeto detector FaceMesh
		self.face_mesh = self.mp_face_mesh.FaceMesh(
			static_image_mode=self.static_image_mode,
			max_num_faces=self.max_num_faces,
			refine_landmarks=self.refine_landmarks,
			min_detection_confidence=self.min_detection_confidence,
			min_tracking_confidence=self.min_tracking_confidence
		)
		# Guardar el módulo para dibujar
		self.mp_drawing = mp.solutions.drawing_utils

	def detect(self, image):
		import cv2
		# Convertir BGR a RGB
		rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
		# Procesar la imagen para obtener resultados
		results = self.face_mesh.process(rgb_image)
		# Retornar los landmarks detectados
		return results.multi_face_landmarks

	def draw(self, image, tesselation=True):
		# Procesar la imagen y obtener los landmarks
		landmarks = self.detect(image)
		# Importar estilos si existen
		try:
			self.styles = self.mp_face_mesh.DrawingStyles
		except AttributeError:
			self.styles = None
		# Dibujar landmarks si se detectan caras
		if landmarks:
			for face_landmarks in landmarks:
				# Dibujar teselación si está activada
				if tesselation:
					self.mp_drawing.draw_landmarks(
						image=image,
						landmark_list=face_landmarks,
						connections=self.mp_face_mesh.FACEMESH_TESSELATION,
						landmark_drawing_spec=None,
						connection_drawing_spec=self.styles.get_default_face_mesh_tesselation_style() if self.styles else self.mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1)
					)
				# Dibujar contornos
				self.mp_drawing.draw_landmarks(
					image=image,
					landmark_list=face_landmarks,
					connections=self.mp_face_mesh.FACEMESH_CONTOURS,
					landmark_drawing_spec=None,
					connection_drawing_spec=self.styles.get_default_face_mesh_contours_style() if self.styles else self.mp_drawing.DrawingSpec(color=(0,0,255), thickness=1, circle_radius=1)
				)
		return image

	def landmark_xy(self, landmark, image_shape):
		"""
		Convierte coordenadas normalizadas de un landmark de MediaPipe a píxeles enteros.
		:param landmark: objeto landmark de MediaPipe (con .x y .y normalizados)
		:param image_shape: tupla (alto, ancho) de la imagen
		:return: (x, y) en píxeles enteros
		"""
		height, width = image_shape[:2]
		x = int(landmark.x * width)
		y = int(landmark.y * height)
		return x, y






