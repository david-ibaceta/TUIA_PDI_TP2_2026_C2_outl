# Librerías necesarias
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Leer la imagen, convertir a escala de grises y suavizar
ruta_imagen = './TP_2/git/TUIA_PDI_TP2_2026_C2_outl/monedas.jpg'
imagen_orig = cv2.imread(ruta_imagen)
imagen = imagen_orig.copy()  # Copiar la imagen original para no modificarla
# Convertir el espacio de color de BGR a RGB
imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
imagen_gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

# Aplicar CLAHE para mejorar el contraste
clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(4, 4))
imagen_clahe = clahe.apply(imagen_gris)

imagen_suavizada = cv2.GaussianBlur(imagen_clahe, (5, 5), 0)

# Aplicar un umbral simple para segmentar los objetos (monedas y dados)
_, umbral = cv2.threshold(imagen_suavizada, 150, 255, cv2.THRESH_BINARY)

# Transformaciones morfológicas para mejorar la segmentación
kernel = np.ones((3, 3), np.uint8)
binary_2 = cv2.erode(umbral, kernel, iterations=2)
binary_3 = cv2.dilate(binary_2, kernel, iterations=2)

# Encontrar contornos de los objetos segmentados
contornos, _ = cv2.findContours(binary_3,
                                cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)

# Dibujar los contornos en la imagen original
imagen_contornos = imagen_rgb.copy()   
cv2.drawContours(imagen_contornos, contornos, -1, (0, 255, 0), 2)
    


# Visualizar los resultados
plt.figure(figsize=(10, 8))
#plt.imshow(imagen_clahe, cmap='gray')
#plt.imshow(imagen_suavizada, cmap='gray')
plt.imshow(umbral, cmap='gray')
#cv2.imshow('Imagen en Escala de Grises', imagen_gris)
#cv2.imshow('Imagen Suavizada', imagen_suavizada)
#plt.imshow(umbral, cmap='gray')   
cv2.waitKey(0)
cv2.destroyAllWindows()
plt.show()