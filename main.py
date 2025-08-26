import cv2
from face_detector import FaceDetector
from filters.filtro_nariz import FiltroNariz
import glob
import os

def main():
    # Menú para elegir filtro
    print("Selecciona el filtro a utilizar:")
    print("1. Nariz")
    print("2. Mustacho")
    print("3. Lentes")
    opcion = input("Opción (1/2/3): ").strip()

    # Buscar todos los PNGs de mostacho en C:\Temp, excluyendo el de lentes
    mostacho_pngs = [p for p in glob.glob(r'C:\Temp\*.png') if 'Lentes' not in os.path.basename(p)]
    if not mostacho_pngs:
        print('No se encontraron archivos PNG de bigote en C:Temp')
        return

    # Si el usuario elige lentes, verifica que exista el PNG
    if opcion == "3":
        from filters.GlassFilter import GlassFilter
        lentes_png = r'C:\Temp\Lentes.png'
        if not os.path.exists(lentes_png):
            print(f'No se encontró el archivo de lentes en {lentes_png}')
            return
        glass_filter = GlassFilter(lentes_png, scale_factor=2.0, y_offset_ratio=0.0)

    # Inicializa el detector de rostro
    detector = FaceDetector(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Selecciona la cámara (0 por defecto)
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return

    # Crear el filtro MustacheFilter con la lista de PNGs
    from filters.MustacheFilter import MustacheFilter
    # Ajustes para los bigotes
    mostacho_configs = []
    for i, path in enumerate(mostacho_pngs):
        if i == len(mostacho_pngs) - 1:
            # Último bigote: igual que antes, pero más arriba
            mostacho_configs.append({'path': path, 'width': 400, 'y_offset': -10})  # subido más
        else:
            # Primeros 3 bigotes: tamaño y posición actual
            mostacho_configs.append({'path': path, 'width': 250, 'y_offset': 30})
    # Crear filtro con los bigotes
    mustache_filter = MustacheFilter(
        [cfg['path'] for cfg in mostacho_configs],
        target_width_px=mostacho_configs[0]['width'],
        y_offset_px=mostacho_configs[0]['y_offset']
    )
    current_index = 0

    # En el bucle principal, cambiar el asset y sus parámetros
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detectar landmarks
        landmarks = detector.detect(frame)

        # Aplicar el filtro seleccionado
        if opcion == "1":
            filtro = FiltroNariz(frame, landmarks)
            frame = filtro.apply(frame, landmarks)
        elif opcion == "2":
            mustache_filter.current_index = current_index
            mustache_filter.target_width_px = mostacho_configs[current_index]['width']
            mustache_filter.y_offset_px = mostacho_configs[current_index]['y_offset']
            frame = mustache_filter.apply(frame, landmarks)
        elif opcion == "3":
            frame = glass_filter.apply(frame, landmarks)
        else:
            cv2.putText(frame, "Opción inválida", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Filtro Facial', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t') and opcion == "2":
            current_index = (current_index + 1) % len(mostacho_configs)
            mustache_filter.next_asset()
        elif key == ord('a') and opcion == "2":
            mustache_filter.add_offset_x(-10)
        elif key == ord('d') and opcion == "2":
            mustache_filter.add_offset_x(10)
        elif key == ord(' '):
            if opcion == "2":
                mustache_filter.target_width_px += 20  # Zoom in
        elif key == ord('z'):
            if opcion == "2":
                mustache_filter.target_width_px = max(20, mustache_filter.target_width_px - 20)  # Zoom out

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
