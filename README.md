# Detección de armas blancas en rayos X

Detector que localiza cuchillos, navajas y tijeras en imágenes de rayos X. Está entrenado con YOLOv8.

![Predicciones del modelo sobre imágenes de validación](runs/detect/final_version/val_batch0_pred.jpg)

## Datos

- 5 clases: cuchillo recto, tijeras, navaja multiusos, navaja plegable y cúter.
- 18.585 imágenes de entrenamiento y 1.326 de validación.
- Dataset alojado en Roboflow, en formato YOLOv8.

## Entrenamiento

- YOLOv8s preentrenado, 21 épocas, imágenes a 640 px.
- 1 hora y 20 minutos en una RTX 4070 de portátil.
- Antes hice una versión de prueba con 2 clases y 6.197 imágenes, para comprobar que todo el flujo funcionaba. Está en `modelo0.ipynb`. La versión final está en `modelo.ipynb`.

## Resultados

Validación con los mejores pesos, `best.pt`. En la última época el mAP50 fue 0,87.

| Clase | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Todas | 0,895 | 0,831 | 0,890 | 0,415 |
| Tijeras | 0,990 | 0,982 | 0,986 | 0,517 |
| Navaja plegable | 0,917 | 0,900 | 0,928 | 0,414 |
| Navaja multiusos | 0,860 | 0,852 | 0,914 | 0,425 |
| Cúter | 0,890 | 0,749 | 0,846 | 0,400 |
| Cuchillo recto | 0,816 | 0,670 | 0,776 | 0,318 |

Las tijeras salen casi perfectas. El cuchillo recto es la clase más floja: se le escapa uno de cada tres, y en validación tiene la mitad de ejemplos que las demás.

![Curvas de entrenamiento](runs/detect/final_version/results.png)

![Matriz de confusión](runs/detect/final_version/confusion_matrix_normalized.png)

## Probarlo

```python
from ultralytics import YOLO

modelo = YOLO("runs/detect/final_version/weights/best.pt")
modelo.predict(source="Prueba1.jpg", save=True)
```

## Siguientes pasos

- Más ejemplos de cuchillo recto, que es donde más falla.
- Separar un conjunto de test que el modelo no vea ni en validación.
- Exportar a ONNX y medir la velocidad en CPU.
