
import numpy as np
import cv2 as cv
import mediapipe as mp
import os

from camera_manager import CameraManager
from face_detector import FaceDetector
from filters.MustacheFilter import MustacheFilter

# Configuración de parámetros
static_image_mode = False
max_num_faces = 1
refine_landmarks = True
min_detection_confidence = 0.5
min_tracking_confidence = 0.5

# Rutas de los bigotes (solo PNG con canal alfa)
mustache_images = []
for f in os.listdir("C:/Temp"):
    if f.endswith(".png"):
        img_path = os.path.join("C:/Temp", f)
        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        if img is not None and img.shape[2] == 4:
            mustache_images.append(img_path)

if not mustache_images:
    raise ValueError("No se encontraron imágenes PNG válidas con canal alfa en C:/Temp.")

# Inicializar clases
cam = CameraManager(camera_index=1)
face_detector = FaceDetector(static_image_mode, max_num_faces, refine_landmarks, min_detection_confidence, min_tracking_confidence)
mustache_filter = MustacheFilter(mustache_images, target_width_px=120, y_offset_px=30)

while True:
    frame = cam.get_frame()
    if frame is None:
        continue

    # Procesar frame con MediaPipe
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = face_detector.face_mesh.process(rgb_frame)
    landmarks = results.multi_face_landmarks

    # Aplicar filtro de bigote
    frame = mustache_filter.apply(frame, landmarks)

    # Mostrar resultado
    cv.imshow("Filtro Bigote", frame)

    key = cv.waitKey(1) & 0xFF
    if key == 27:  # ESC para salir
        break
    elif key == ord('t'):  # Cambiar bigote con 't'
        mustache_filter.next_asset()

cam.release()
cv.destroyAllWindows()
import os

from camera_manager import CameraManager
from face_detector import FaceDetector
from filters.MustacheFilter import MustacheFilter

# Configuración de parámetros
static_image_mode = False
max_num_faces = 1
refine_landmarks = True
min_detection_confidence = 0.5
min_tracking_confidence = 0.5

# Rutas de los bigotes
mustache_images = [os.path.join("C:/Temp", f) for f in os.listdir("C:/Temp") if f.endswith(".png")]

# Inicializar clases
cam = CameraManager()
face_detector = FaceDetector(static_image_mode, max_num_faces, refine_landmarks, min_detection_confidence, min_tracking_confidence)
mustache_filter = MustacheFilter(mustache_images, target_width_px=120, y_offset_px=30)

while True:
    frame = cam.get_frame()
    if frame is None:
        continue

    # Procesar frame con MediaPipe
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = face_detector.face_mesh.process(rgb_frame)
    landmarks = results.multi_face_landmarks

    # Aplicar filtro de bigote
    frame = mustache_filter.apply(frame, landmarks)

    # Mostrar resultado
    cv.imshow("Filtro Bigote", frame)
    key = cv.waitKey(1)
    if key == 27:  # ESC para salir
        break
    elif key == ord('n'):  # Cambiar bigote con 'n'
        mustache_filter.next_asset()

cam.release()
cv.destroyAllWindows()






