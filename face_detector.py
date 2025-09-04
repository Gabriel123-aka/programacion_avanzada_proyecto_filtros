import mediapipe as mp

class FaceDetector:
    def __init__(self, static_image_mode: bool, max_num_faces: int, refine_landmarks: bool, min_detection_confidence: float, min_tracking_confidence: float):
        # Guardar el módulo de FaceMesh de MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        # Crear el objeto detector FaceMesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        # Guardar el módulo para dibujar
        self.mp_drawing = mp.solutions.drawing_utils