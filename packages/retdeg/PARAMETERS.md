# Parámetros de `retdeg`

**Todos los valores de `src/retdeg/config/default.yaml` son supuestos iniciales.** Se han elegido por inspección visual sobre imágenes sintéticas, que no son realistas. No están calibrados con un retinógrafo ni validados por un oftalmólogo, y no deben presentarse como medidas.

| Familia | Depende de | Forma |
| --- | --- | --- |
| Desenfoque | \|Δd\| | Disco cuyo radio crece con el error de distancia, con zona muerta |
| Viñeteo | Pupila, \|Δd\|, descentrado | Atenuación radial con rampa suave |
| Iluminación | Descentrado, \|Δd\| | Gradiente orientado más campo aleatorio de baja frecuencia |
| Semiluna | Descentrado (vector) | Aditivo fuera de un disco desplazado, en el lado del descentrado |
| Reflejo | \|Δd\|, descentrado | Halo gaussiano aditivo |
| Recorte por pupila | Pupila, descentrado | Reduce el campo útil por debajo de `start_mm` |
| Parpadeo | Estado de parpadeo | Párpado arqueado que desciende desde arriba |
| Movimiento | Velocidad, exposición, ángulo | Núcleo lineal |
| Ruido | `shot_noise`, `read_noise` | Poisson-Gaussiano aproximado, en dominio lineal |
| JPEG | Calidad | Compresión real en CPU |

**Descentrado efectivo:** e = δ + θ · `theta_to_mm`, como vector.

**Retina visible:** se mide sobre el campo real de cada imagen (`field_support`: el círculo menos las bandas que corta la cámara), no sobre el círculo completo. Un píxel cuenta como visible si la pupila y el párpado dejan pasar al menos la mitad de la luz, igual que en `valid_mask`.

**Umbral de entrenamiento (provisional, 50 %):** las tomas que dejan menos retina visible se **truncan**, no se rechazan. Solo cambian la pupila y el parpadeo de esas tomas. Primero, la pupila se vuelve a muestrear de forma uniforme por encima del diámetro mínimo que cumple el umbral con el parpadeo más leve del nivel. Después, si el parpadeo aún tapa demasiado, se vuelve a muestrear de forma uniforme por debajo del máximo que lo cumple. El resto de parámetros conserva su valor. En evaluación no se aplica. La proporción de tomas truncadas por nivel está en `results/retdeg_lesion_visibility/thresholds.csv`.

**Fuentes:** la división en perturbación de luz, desenfoque y artefactos sigue la idea general de Shen et al. (*Modeling and Enhancing Low-Quality Retinal Fundus Images*, IEEE TMI). Allí la degradación no depende de la pose; **la dependencia de la pose y todos los valores numéricos son propuestas nuestras**. Hay que confirmar la cita completa antes de usarla.

**A revisar con el oftalmólogo:** color e intensidad de semilunas y reflejos, aspecto del párpado, y si las lesiones siguen siendo visibles a cada severidad.
