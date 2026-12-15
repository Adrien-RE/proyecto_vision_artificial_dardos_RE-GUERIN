# Puntuación automática de dardos con visión artificial

**Adrien RE · Thomas GUERIN**
Proyecto de *Visión Artificial y Reconocimiento de Patrones*, Universidad de Castilla-La Mancha (UCLM), curso 2026-2027.

A partir de **una sola foto** de una diana, el sistema localiza las puntas de los dardos y cuatro puntos de calibración. Con esos cuatro puntos se calcula una homografía que lleva la foto a una diana de referencia vista de frente, y la puntuación de cada dardo se obtiene a partir de su radio y su ángulo. Partimos del conjunto de datos y del artículo **DeepDarts** (McNally et al., 2021) y comparamos varias familias de métodos: visión clásica, clasificadores de parches, YOLO, SAM y un modelo de visión-lenguaje. Por último, reajustamos YOLO con fotos de nuestra propia diana.

![Cadena de procesamiento](figuras/fig1_cadena_es.png)

## Resultados principales

La métrica es el **PCS**, el porcentaje de fotos cuya puntuación total es exacta. Una predicción cuenta como acierto si cae a menos de 5 px del punto anotado.

| Método | D1 (frontal) | D2 (en ángulo) | Cuaderno |
|---|---|---|---|
| DeepDarts (artículo, referencia) | 94,7 % | 84,0 % | |
| Calibración clásica + puntas anotadas | 92,6 % | 92,7 % | 02 |
| CNN de parches + ventana deslizante (calibración predicha) | 15,5 % | 0 % | 03, 04 |
| CNN de parches + ventana deslizante (calibración anotada) | 42,0 % | 0 % | 03, 04 |
| YOLO11n entrenado sobre DeepDarts | 92,0 % | 72,7 % | 05 |
| VLM Qwen2-VL-2B (sin entrenamiento) | 0 % | | 06b |

El cuaderno 04 se evalúa sobre un subconjunto (200 imágenes de D1 y 100 de D2), y el 06b sobre 50 imágenes de D1.

**Nuestras dianas (cuaderno 07).** El YOLO del cuaderno 05 no acierta ninguna foto de nuestras dianas electrónicas (0 %). Lo reajustamos con nuestras fotos anotadas, repartidas por *tirada* para que las fotos del mismo lanzamiento nunca estén a la vez en entrenamiento y en test:

| Conjunto de test | YOLO 05 sin ajustar | YOLO reajustado |
|---|---|---|
| Nuestra diana, tiradas no vistas (16 fotos) | 0 % | **81,2 %** (13/16) |
| Otra diana (bar, 16 fotos) | 0 % | 0 % |

El reajuste cuesta algo de rendimiento en DeepDarts (D1 92,0 → 86,1 %, D2 72,7 → 60,7 %).

## Contenido del repositorio

```
flechettes.py                 código común (geometría, homografía, puntuación, datos, métricas)
notebooks/
  Flechettes_01_donnees_et_geometrie.ipynb   datos, particiones y geometría de la diana
  Flechettes_02_calibracion_clasica.ipynb    calibración con visión clásica (Hough, color, homografía)
  Flechettes_03_detection_par_patchs.ipynb   clasificadores de parches 32x32 (MLP, HOG+SVM, CNN, DINOv2)
  Flechettes_04_ventana_deslizante.ipynb     de los parches a la imagen entera (ventana deslizante + NMS)
  Flechettes_05_YOLO.ipynb                   entrenamiento y evaluación de YOLO11n
  Flechettes_06_SAM.ipynb                    segmentación de la diana con SAM
  Flechettes_06b_VLM.ipynb                   modelo de visión-lenguaje Qwen2-VL-2B
  Flechettes_fotos_propias.ipynb             de nuestras anotaciones al formato DeepDarts
  Flechettes_07_YOLO_propias.ipynb           YOLO reajustado con nuestras fotos
herramientas/Annotateur_flechettes.html     anotador en el navegador (4 calibraciones + puntas)
datos/annotations.json                       anotaciones de las fotos del bar
datos/annotations_2.json                     anotaciones de las fotos de nuestra diana
figuras/                                     figuras de la memoria
```

Los cuadernos se guardan **ejecutados**, con sus salidas. El cuaderno 01 está redactado en francés; los demás, en español.

## Cómo reproducir

Los cuadernos están pensados para **Google Colab** con GPU y leen y escriben en una carpeta de Google Drive, `MyDrive/deepdarts/`, que debe contener:

- `flechettes.py` (este repositorio);
- los zip de DeepDarts, `labels_pkl.zip` y `cropped_images.zip` (ver *Datos*);
- para los cuadernos con fotos propias, `annotations*.json` (carpeta `datos/`) y los zip de fotos `mes_images_flechettes*.zip`.

Cada cuaderno monta Drive, añade esa carpeta al `sys.path` e importa `flechettes`. Los resultados se escriben en `MyDrive/deepdarts/resultats/` y los pesos de YOLO en `MyDrive/deepdarts/runs/`.

Orden de ejecución: 01 → 02 → 03 → 04 → 05 → 06 → 06b → fotos_propias → 07. El 07 necesita los pesos del 05 (`runs/yolo11n_800/weights/best.pt`), y el 04 el CNN guardado por el 03.

Para trabajar en local, instala las dependencias con `pip install -r requirements.txt` y cambia `DRIVE_DIR` en `flechettes.py` por una carpeta propia.

La semilla aleatoria es `SEED = 0` (en `flechettes.py`).

## Datos

- **DeepDarts:** imágenes y etiquetas del conjunto publicado por los autores del artículo ([repositorio deep-darts](https://github.com/wmcnally/deep-darts)). No se incluyen en este repositorio.
- **Fotos propias:** 81 fotos de nuestra diana electrónica y unas 20 de una diana de bar, anotadas con `herramientas/Annotateur_flechettes.html`. Las anotaciones están en `datos/`. Las fotos no se publican; están disponibles bajo petición.

## Referencias

- W. McNally, P. Walters, K. Vats, A. Wong, J. McPhee. *DeepDarts: Modeling Keypoints as Objects for Automatic Scorekeeping in Darts using a Single Camera*. CVPR Workshops, 2021. arXiv:2105.09880.
- Ultralytics YOLO11. https://github.com/ultralytics/ultralytics
- A. Kirillov et al. *Segment Anything*. ICCV, 2023.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR, 2024. arXiv:2304.07193.
- P. Wang et al. *Qwen2-VL*. arXiv:2409.12191, 2024.
