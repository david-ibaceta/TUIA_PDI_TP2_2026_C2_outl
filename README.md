# UNR | TUIA | PDI

## Trabajo Práctico N.º 2 — 2026, 2.º semestre

Este repositorio contiene programas de procesamiento de imágenes para:

1. Detectar y clasificar monedas y dados.
2. Detectar y recortar patentes de vehículos.

## Requisitos

- Python 3.11.18
- `pip`.
- Entorno gráfico disponible para mostrar las ventanas de Matplotlib.

### Librerías principales y versiones

Las versiones siguientes son las registradas en `requirements.txt`:

| Librería | Paquete de instalación | Versión |
| --- | --- | ---: |
| NumPy | `numpy` | 2.4.6 |
| pandas | `pandas` | 3.1.1 |
| Matplotlib | `matplotlib` | 3.11.2 |
| OpenCV | `opencv-python` | 4.10.0 |
| scikit-learn | `scikit-learn` | 1.9.1 |
| SciPy | `scipy` | 1.17.1 |
| Pillow | `pillow` | 11.1.0 |

Los scripts importan `cv2`, que corresponde al paquete `opencv-python`. `requirements.txt` contiene el listado completo de paquetes y versiones del entorno registrado, incluidas dependencias de Jupyter y paquetes específicos de Windows.

> Para ejecutar los scripts con ventanas gráficas, usa `opencv-python`. Evita instalar al mismo tiempo `opencv-python` y `opencv-python-headless`, ya que ambos proporcionan el módulo `cv2`. Si la instalación completa desde `requirements.txt` da problemas, instala las dependencias principales como se indica más abajo.

## Instalación

Clona el repositorio y accede a su directorio:

```bash
git clone https://github.com/david-ibaceta/TUIA_PDI_TP2_2026_C2_outl.git
cd TUIA_PDI_TP2_2026_C2_outl
```

Se recomienda crear un entorno virtual:

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Para instalar las dependencias principales con las versiones registradas:

```bash
python -m pip install --upgrade pip
python -m pip install numpy==2.4.6 pandas==3.1.1 matplotlib==3.11.2 opencv-python==4.10.0 scikit-learn==1.9.1
```

También puedes instalar el listado completo con:

```bash
python -m pip install -r requirements.txt
```

Si este último comando falla por incompatibilidades del sistema operativo o por los dos paquetes de OpenCV incluidos en el archivo, instala las dependencias principales con el comando anterior. No instales `opencv-python-headless` junto con `opencv-python` para ejecutar los programas con interfaz gráfica.

## Ejecución de los scripts vigentes

Ejecuta los comandos desde la carpeta raíz del repositorio para que las rutas de entrada y salida coincidan con las esperadas.

### Problema 1: monedas y dados

```bash
python TP_2_PDI_problema_1.py
```

El programa lee `images/monedas.jpg`, procesa la imagen, clasifica los objetos e imprime un resumen en la terminal. También muestra las etapas intermedias y el resultado final en ventanas gráficas.

### Problema 2: detección de patentes

```bash
python TP_2_PDI_problema_2.py
```

El programa procesa las imágenes `img01.png` a `img12.png` dentro de `images/`. Muestra las imágenes y los resultados en ventanas; puede ser necesario hacer clic en ellas para avanzar. Guarda los recortes detectados en `imagen_patentes_detectadas/` y presenta el resumen en la terminal.

Si se ejecuta desde un directorio distinto de la raíz del repositorio, la carpeta de salida podría crearse en ese otro directorio.

## Scripts archivados

La carpeta `obsoleto/` contiene pruebas y versiones anteriores. No forman parte del flujo principal de ejecución y algunos usan rutas locales antiguas o esperan encontrar las imágenes en el directorio de trabajo actual.

## Estructura del repositorio

```text
.
├── TP_2_PDI_problema_1.py
├── TP_2_PDI_problema_2.py
├── requirements.txt
├── images/
│   ├── monedas.jpg
│   └── img01.png ... img12.png
├── imagen_patentes_detectadas/  # recortes de patentes
├── obsoleto/                    # scripts y notebooks anteriores
├── Informe_Tecnico_TP2_PDI_Problema_1_Monedas_Dados.pdf
└── Informe_Tecnico_TP2_PDI_Problema_2.pdf
```

## Informes técnicos

En la raíz del repositorio se incluyen los informes técnicos en PDF correspondientes a los problemas 1 y 2.
````