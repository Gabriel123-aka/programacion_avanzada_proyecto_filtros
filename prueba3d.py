import cv2
import numpy as np
import trimesh
from camera_manager import CameraManager

def load_3d_model(model_path):
    """
    Carga un modelo 3D usando trimesh.
    """
    mesh = trimesh.load(model_path)
    return mesh

def project_model_to_2d(mesh, image_shape, scale=200, offset=(0, 0, 1000)):
    """
    Proyecta los vértices del modelo 3D a 2D usando una proyección simple.
    """
    h, w = image_shape[:2]
    vertices = mesh.vertices * scale + np.array(offset)
    points_2d = vertices[:, :2]
    points_2d[:, 0] += w // 2
    points_2d[:, 1] += h // 2
    return points_2d.astype(int)

def overlay_model_on_frame(frame, points_2d, mesh):
    """
    Dibuja el modelo 3D proyectado sobre el frame.
    """
    for face in mesh.faces:
        pts = points_2d[face]
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=1)
    return frame

def main():
    import os
    model_path = r"C:\Users\gabos\OneDrive\Escritorio\3 er Cuatrimestre\Programación Avanzada\Clase 1\Hybridge.obj"
    if not os.path.exists(model_path):
        print(f"No se encontró el modelo 3D en: {model_path}")
        return
    mesh = load_3d_model(model_path)
    cam = CameraManager(camera_index=1)
    print("Presiona 'q' para salir.")
    while True:
        frame = cam.get_frame()
        if frame is None:
            break
        points_2d = project_model_to_2d(mesh, frame.shape)
        frame_with_model = overlay_model_on_frame(frame.copy(), points_2d, mesh)
        cv2.imshow("3D Overlay", frame_with_model)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.release()

if __name__ == "__main__":
    main()