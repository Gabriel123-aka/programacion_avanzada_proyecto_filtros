import os

ruta_carpeta = r"C:\Temp"
archivos = os.listdir(ruta_carpeta)

print("Archivos en C:\\Temp:")
for a in archivos:
    print(a)
