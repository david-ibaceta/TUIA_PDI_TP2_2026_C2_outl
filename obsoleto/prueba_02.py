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
imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB) #Para visualizar correctamente con matplotlib
imagen_gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

# Umbralización de la imagen para segmentar los objetos (monedas y dados)
# Umbral en 175 para aislar los dados
_, imagen_umbral = cv2.threshold(imagen_gris, 175, 255, cv2.THRESH_BINARY)

# Aplicamos Clahe para mejorar el contraste de la imagen
clahe = cv2.createCLAHE(clipLimit=16.0, tileGridSize=(8, 8))
imagen_clahe = clahe.apply(imagen_gris)

imagen_suavizada = cv2.GaussianBlur(imagen_clahe, (5, 5), 2)


# Detectar bordes usando el operador Canny
bordes = cv2.Canny(imagen_suavizada, 50, 250)



# Visualizar los resultados
plt.figure(figsize=(10, 8))
#plt.imshow(imagen_gris, cmap='gray')
#plt.title('Imagen en Escala de Grises')
#plt.imshow(imagen_umbral, cmap='gray')
#plt.title('Imagen Umbralizada')
plt.imshow(imagen_clahe, cmap='gray')
plt.title('Imagen Clahe')
#plt.imshow(bordes, cmap='gray')
#plt.title('Bordes Detectados')
plt.axis('off')
plt.show()