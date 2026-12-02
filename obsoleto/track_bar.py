import cv2
import matplotlib.pyplot as plt

def nothing(x):
    pass

# 1. Cargar una imagen en escala de grises (cambia 'tu_imagen.jpg' por tu archivo)
# Si no tienes una, puedes usar cv2.imread(0) con cualquier ruta válida
imagen_original = cv2.imread('./TP_2/git/TUIA_PDI_TP2_2026_C2_outl/monedas.jpg', cv2.IMREAD_GRAYSCALE)

if imagen_original is None:
    print("Error: No se pudo cargar la imagen. Verifica la ruta.")
    exit()

# 2. Crear la ventana interactiva
cv2.namedWindow('Control de Umbral')

# 3. Crear los Trackbars
# Umbral: de 0 a 255 (valor inicial en 127)
cv2.createTrackbar('Valor Umbral', 'Control de Umbral', 127, 255, nothing)

# Tipo de umbralización: 0 a 4 (representa los diferentes modos de OpenCV)
# 0: Binario, 1: Binario Invertido, 2: Truncado, 3: A Cero, 4: A Cero Invertido
cv2.createTrackbar('Tipo (0-4)', 'Control de Umbral', 0, 4, nothing)

while True:
    # 4. Leer las posiciones actuales de las barras
    umbral_valor = cv2.getTrackbarPos('Valor Umbral', 'Control de Umbral')
    tipo_umbral = cv2.getTrackbarPos('Tipo (0-4)', 'Control de Umbral')

    # 5. Aplicar la umbralización según los valores del Trackbar
    # El valor máximo al superar el umbral suele ser 255 (blanco puro)
    _, imagen_umbral = cv2.threshold(imagen_original, umbral_valor, 255, tipo_umbral)

    # 6. Mostrar el resultado
    plt.imshow(imagen_umbral, cmap='gray')
    plt.title('Control de Umbral')
    plt.axis('off')
    plt.show()

    # Salir con la tecla 'q' o ESC (27)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q') or k == 27:
        break

cv2.destroyAllWindows()
