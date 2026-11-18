# Plan de análisis de P1 (congelado el 11 nov 2026)

**Estado: congelado** tras la revisión final de Adrián (`reviews/revision_final_plan_11nov.md`), con el tag de git `analysis-plan-frozen` y el SHA-256 de este fichero en `PROGRESS.md`. Se congeló **antes de abrir test** y **después de un ensayo general sobre val** (11 nov, un modelo por régimen). Las hipótesis, los criterios, los márgenes y las secuencias no se cambiaron por lo visto en ese ensayo. Lo añadido después de él está marcado como tal y es secundario o exploratorio. Desde la congelación solo se admiten erratas, registradas en §6. Nada de este documento se ajusta mirando test.

## 0. Datos, modelos y reglas fijas

- **Particiones** congeladas el 8 nov (manifiesto `71a656a5…`). `test` y `reserved_p4` solo se abren en la fase 4 (`phase4=True`).
- **Messidor-2** es el test externo: 1.748 imágenes, de las que se excluyen las 4 no gradables. Con los grados de Krause, adjudicados, es **la referencia con etiquetas limpias**. Las etiquetas de Kaggle de EyePACS tienen ruido conocido en el límite entre los grados 1 y 2: los errores más seguros de a0 en `val` son de ese tipo.
- **Modelos:** regímenes (a), (b) y (c), cada uno con un ensemble de 5 miembros (semillas preregistradas en `configs/train.yaml`), más **un modelo de MC-dropout, solo en el régimen (c)** (cMC), como en `reviews/plan_P1.md`: 16 modelos. cMC lleva la semilla aparte preregistrada, dropout de 0,2 antes de las cabezas y 30 pasadas en inferencia.
- **Peso de la pérdida de calidad en (c):** 0,5 (`quality_loss_weight`), fijado el 10 nov (commit `9bc2fad`) antes de entrenar ningún modelo de (c), y no ajustado después. `reviews/plan_P1.md` preveía una búsqueda pequeña en `val` de este peso, que no se hizo: solo se ajustó el lr, con la regla de abajo.
- **Entrenamiento:** 12 épocas en todos los regímenes; se guarda la mejor época según el AUC en `val`. Se guarda la curva completa (`history.json`: pérdidas, AUC y ECE de `val` sin calibrar en cada época) para el material suplementario. a0 sobreajusta pronto: la pérdida de `val` sube desde la época 3 y el mejor AUC está en la época 2. Aun así se mantienen las 12 épocas, porque `retdeg` regulariza y (b) y (c) pueden tener el óptimo más tarde.
- **Learning rate (regla preregistrada):** se entrena el régimen (a), miembro 0, con 5·10⁻⁵, 10⁻⁴ y 2·10⁻⁴. Gana el lr con mayor AUC en `val` (en su mejor época); si su ventaja sobre 10⁻⁴ es menor de 0,002, se queda 10⁻⁴ (`scripts/lr_decision.py`). El ganador se aplica igual a los tres regímenes. Si favorece a alguno, es al régimen base, lo que hace conservadora la prueba de H1. No se ajusta nada más.
- **Calibración y conformal:** una temperatura común, ajustada en `calib_T` sobre la predicción del ensemble. Los umbrales conformales se ajustan en `calib_C`. Ningún entrenamiento lee `calib_T` ni `calib_C`, lo que comprueba un test.
- **Estratos de calidad:** EyeQ real (Good, Usable, Reject) y el estrato predicho por la cabeza de (c). Las imágenes sin EyeQ en `val`, `calib_*` y `test` no entran en los análisis estratificados ni en Mondrian-EyeQ, pero sí en Mondrian-predicho y en las métricas marginales. Se informa de las dos versiones: todas las imágenes y solo las que tienen EyeQ.
- **Degradaciones sintéticas de evaluación:** `retdeg` r5.3 congelada (`2a20c2d1…`), con todo el rango de cada nivel, sin truncar y con la fracción de retina visible de cada nivel. Solo el nivel severo se presenta como calibrado frente a datos reales; el moderado es "estrés leve-intermedio" (`docs/retdeg_configs.md`). `pose_stress` se usa solo para el análisis de postura.

## 1. Hipótesis y criterios

### H1. El aumento por degradación mejora el AUC en baja calidad sin empeorarlo en buena calidad
- **Comparaciones primarias:** (b) frente a (a) y (c) frente a (a), con el ensemble de cada régimen, en el `test` interno.
- **"Baja calidad" es Usable ∪ Reject según EyeQ**, como está preregistrado en `reviews/plan_P1.md` (§4).
  - El borrador anterior de este plan usaba solo Reject: era un error, y está corregido.
  - Usable y Reject por separado son análisis secundarios.
- **Mejora en baja calidad:** diferencia de AUC en Usable ∪ Reject. Se cumple si el límite inferior del IC del 95 % de la diferencia es > 0.
  - **Su potencia no se puede calcular sin conocer el efecto real,** que no se conoce ni se estima en test. Por eso no se declara una potencia para este paso.
- **No inferioridad en buena calidad:** diferencia de AUC en el estrato Good, con margen Δ. Se cumple si el límite inferior del IC del 95 % bootstrap de la diferencia es > −Δ.
  - **Regla de Δ, preregistrada antes de conocer las cifras:** Δ es el menor valor de {0,01; 0,015} con potencia ≥ 80 % en la simulación de §3.1.
  - La simulación usa el AUC en Good y la correlación de las puntuaciones de (a) y (b) estimados en **val**, en el ensayo general. Nunca se usa test para esto.
  - El ensayo aplica la regla y registra el resultado en `PROGRESS.md` y en §3.1.
- **Una sola cadena en secuencia fija** (§3):
  1. (b) supera a (a) en baja calidad;
  2. (b) no es inferior a (a) en Good;
  3. (c) supera a (a) en baja calidad;
  4. (c) no es inferior a (a) en Good.
  - (c) es (b) más la cabeza de calidad, así que la jerarquía tiene sentido y da la máxima potencia al resultado principal sobre `retdeg`.
- **Atajo de calidad:** en Reject la prevalencia es mayor. Se compara con un clasificador trivial que solo usa la calidad, para comprobar que la mejora no la explica la calidad.
- **Secundarios:**
  - el AUC por nivel sintético (leve, moderado, severo) sobre las Good de test degradadas;
  - Messidor-2;
  - el estrato Usable;
  - (c) frente a (b).

### H2. La incertidumbre, sobre todo la epistémica, crece con la degradación y se correlaciona con la calidad
- **Medida:** información mutua del ensemble (epistémica) y entropía media de los miembros (aleatórica), en nats. MC-dropout como línea base, **solo en el régimen (c)** (cMC).
- **Régimen de la familia de H2:** el ensemble de (c), el mismo que el de H3 y el único con línea base de MC-dropout. Es una aclaración: estaba fijado en `scripts/evaluate.py` (`--h2-regime c`) antes del ensayo general. En (a) y (b), los mismos contrastes se informan como secundarios.
- **Alcance de MC-dropout:** el único dropout de `DiagnosticNet` está antes de las cabezas lineales, así que MC-dropout equivale aquí a **"dropout de última capa"**. El backbone es determinista y solo varía la cabeza.
  - **Implementación:** las características se calculan una vez y se les aplican 30 máscaras (`src/retdx/eval/inference.py`). Es exacto para este modelo e igual a 30 pasadas con `enable_mc_dropout()`.
  - **Limitación:** es una línea base débil de incertidumbre bayesiana aproximada, y así se presenta en el paper: no captura la incertidumbre del extractor de características.
  - **Sensibilidad, solo si sobra tiempo (no prioritaria):** stochastic depth (drop path) del ConvNeXt activo en inferencia, con 30 pasadas completas.
- **Conjunto degradado determinista** (`src/retdx/eval/degraded_set.py`):
  - cada imagen y nivel tiene su semilla, el SHA-256 de "imagen|nivel|semilla global";
  - se genera una sola vez, en PNG sin pérdida, con un manifiesto de semillas, fracciones visibles y SHA-256 por fichero;
  - el hash del manifiesto identifica el conjunto y va en los resultados;
  - todos los modelos leen los mismos ficheros.
- **Contraste 1, con degradación sintética:** sobre las Good de test, cada imagen se evalúa sin degradar y en los tres niveles (0 < leve < moderado < severo). El estadístico es la correlación de Spearman entre la epistémica y el nivel, con todas las parejas imagen-nivel. Se cumple si es > 0 y su IC del 95 % excluye el 0. El IC sale de un bootstrap por paciente, que arrastra los cuatro niveles de cada imagen.
- **Contraste 2, con calidad real:** Spearman entre la epistémica y el estrato EyeQ (Good < Usable < Reject) en test, con un IC del 95 % por bootstrap de paciente que excluya el 0.
- **Contraste 3, "sobre todo la epistémica":** ρ epistémica − ρ aleatórica, con ρ la correlación de Spearman con el estrato EyeQ en test. Se cumple si el límite inferior del IC del 95 % es > 0. La diferencia es pareada, con el mismo remuestreo por paciente para las dos correlaciones.
  - Está preregistrado en `reviews/plan_P1.md` (§4).
  - El borrador anterior de este plan no lo recogía: está restituido.
- **Familia de H2:** los 3 contrastes, con Holm sobre los niveles de confianza (§3).
- **Robustez y secundarios:**
  - Jonckheere–Terpstra para la tendencia ordenada en los dos contrastes;
  - el AUROC de la epistémica para separar Reject de Good;
  - lo mismo con la aleatórica y con MC-dropout;
  - la tendencia frente a la fracción de retina visible y frente a los errores de postura de `pose_stress`.

### H3. La conformal estándar pierde cobertura en baja calidad y la Mondrian por estrato la recupera
- **Método primario: LAC**, sobre el ensemble con temperatura, con objetivo 1 − α = 0,90 (α = 0,10). Solo LAC decide si H3 se acepta o se rechaza.
- **Régimen de la secuencia de H3:** el ensemble de (c), cuya cabeza de calidad da el estrato predicho. Es una aclaración: estaba fijado en `scripts/evaluate.py` antes del ensayo general. La cobertura de (a) y (b) se informa como secundaria.
- **Secundarios:**
  - **APS** (aleatorizado, con semilla), como análisis de robustez, con su propia familia de Holm, sin contar para la decisión;
  - α = 0,05;
  - la variante sin temperatura. **La variante con temperatura es la principal,** porque así está definido el método primario; la variante sin temperatura es secundaria.
- **Estimando primario: la cobertura condicionada a la calibración** ("training-conditional"; Vovk 2012; Bian y Barber 2023; `reviews/potencia_H3_revision.md`).
  - Lo que se despliega es un único predictor calibrado con `calib_C`, así que el IC primario sale de un bootstrap por paciente solo sobre test, con la calibración fija.
  - **Secundario:** la cobertura con `calib_C` remuestreado también, para informar de cuánto varía con la calibración.
- **Secuencia fija preregistrada** (gatekeeping; cada paso con su IC del 95 % sin ajustar, y solo si el anterior se cumplió):
  1. **H3a, la conformal marginal infracubre en Reject:** límite superior < 0,90.
  2. **H3b, Mondrian-EyeQ no es inferior:** en Reject, límite inferior ≥ 0,90 − δ, con el estrato EyeQ real (oráculo).
  3. **H3c, Mondrian con el estrato predicho no es inferior:** el mismo criterio, con el estrato de la cabeza de calidad de (c). Es la versión utilizable en la práctica, porque no necesita etiquetas oráculo.
  - Si un paso falla, los siguientes se informan como exploratorios.
  - APS sigue la misma secuencia en su familia secundaria.
  - **δ = 0,03,** aprobado el 11 nov (`reviews/potencia_decisiones_11nov.md`). Es el menor δ con potencia ≥ 80 % para H3b (§3.1).
    - **Justificación clínica:** en imágenes rechazables, el conjunto de predicción no deja escapar más de 3 casos de cada 100 por encima del objetivo.
  - **H3c va en último lugar,** con el mismo δ y sin márgenes especiales.
    - **Potencia declarada: del 73 al 82 %,** condicionada a superar H3a y H3b, con el tamaño real del estrato predicho de `calib_C` (1.255 imágenes) medido en el ensayo general (§3.1). Antes del ensayo, con tamaños supuestos, el rango era del 67 al 81 %.
    - **Si H3c falla,** se informa como resultado (el estrato predicho no basta para recuperar la cobertura), no como un fallo del estudio.
    - No se reordena la secuencia ni se reparte α: H3b es el resultado central.
- **"El IC incluye 0,90" no es criterio.** Se informa solo de forma descriptiva: es ausencia de evidencia y se cumple más fácilmente cuanto menos preciso es el intervalo.
- **Siempre se informa de:**
  - la cobertura por estrato **y por clase**, porque un fallo en los positivos es lo clínicamente grave;
  - el tamaño medio de los conjuntos;
  - el número de imágenes de calibración de cada estrato.
- **Añadido tras el ensayo general en val. Exploratorio, no confirmatorio:**
  - **Motivo:** en val, la cobertura de los positivos de Reject fue de 0,49 a 0,66, también con Mondrian. Informar de la cobertura por clase ya estaba preregistrado; lo que sigue se añade después de ver ese resultado.
  - **Mondrian por estrato × clase:** conformal condicionada a la etiqueta dentro de cada estrato, con un umbral por celda (estrato, clase). Se informa del número de imágenes de calibración de cada celda. Con el estrato EyeQ y con el predicho, para LAC y APS.
  - **Tasa de referables perdidos:** fracción de imágenes referables cuyo conjunto es {no referable}, por estrato y por variante (marginal, Mondrian y Mondrian por estrato × clase).
  - Es el resultado clínicamente relevante de la contribución C4 (fallos silenciosos). No entra en ninguna secuencia ni cambia ningún criterio.

## 2. Métricas

- **Clasificación**, global y por estrato de calidad: AUC, ECE con 15 bins de igual masa, Brier, NLL y AURC (confianza max(p, 1 − p)).
- **Conformal:** cobertura, tamaño medio del conjunto y fracción de conjuntos vacíos o completos.
- **Implementación** en `src/retdx/eval/` y `src/retdx/metrics/`, con tests sobre datos sintéticos de solución conocida.

## 3. Inferencia

- **Intervalos:** bootstrap por paciente, con 2.000 remuestras y percentiles al 95 %. Los dos ojos de un paciente van juntos, y los pacientes enlazados por duplicados forman un clúster. Las comparaciones entre regímenes son pareadas: se usa el mismo remuestreo para ambos.
- **Cobertura conformal:**
  - **primaria:** condicionada a la calibración, con bootstrap por paciente solo sobre test y `calib_C` fijo (§1, H3);
  - **secundaria:** con `calib_C` remuestreado también por paciente.
- **Modelos fijos en H1:** los regímenes entrenados son los que se comparan, y el bootstrap por paciente es solo sobre test.
- **Messidor-2:** bootstrap por componente de duplicados internos (68 pares). Como sensibilidad, se excluye una imagen de cada par.
- **Multiplicidad.**
  - **H1 y H3: secuencia fija** (gatekeeping), con IC del 95 % sin ajustar en cada paso (`retdx.eval.bootstrap.fixed_sequence`). Un paso solo es confirmatorio si todos los anteriores se cumplieron; tras el primer fallo, el resto se informa como exploratorio. El error de familia queda en el 5 % sin repartir α.
    - **H3 (LAC):** H3a → H3b → H3c (§1). **APS:** la misma secuencia, en una familia secundaria.
    - **H1, una sola cadena** (aprobado el 11 nov):
      1. (b) − (a) en Usable ∪ Reject > 0;
      2. (b) − (a) en Good > −Δ;
      3. (c) − (a) en Usable ∪ Reject > 0;
      4. (c) − (a) en Good > −Δ.
      - Si (b) no mejora en baja calidad, nada de (c) es confirmatorio. Se acepta a cambio de no repartir α.
  - **H2: Holm sobre los niveles de confianza** de sus 3 contrastes (`holm_intervals`):
    - se ordenan por el equivalente bootstrap del valor p;
    - el j-ésimo de m se evalúa con el IC de nivel 1 − 0,05/(m − j + 1);
    - en cuanto uno falla, se paran.
  - **Lo secundario** se informa sin corregir y marcado como exploratorio.

### 3.1 Potencia

**Script y semilla:** `scripts/power_analysis.py`, commit `cb30a45`, semilla 20261111, 2.000 simulaciones con 1.000 remuestras por paciente cada una. Resultado en `results/power/power_h3_h1_cb30a45.json`. El error de Monte Carlo es de ±0,9 puntos con una potencia del 80 %.

**Solo tamaños, nunca resultados.** Se usan los tamaños y la estructura de pacientes de las particiones congeladas:

| Conjunto | Imágenes | Pacientes | Con los dos ojos |
| --- | --- | --- | --- |
| Reject de `calib_C` | 822 | 704 | 118 |
| Reject de test | 1.645 | 1.397 | 248 |
| Todo `calib_C` | 6.168 | 3.084 | 3.084 |
| Good de test | 4.918 | 3.250 | 1.668 |

La proporción de referables en el Good de test es 0,1706.

**Simulación de H3:**
- **Puntuaciones LAC** uniformes e intercambiables dentro del grupo de Mondrian, con correlación entre los ojos de un paciente ρ_ojo ∈ {0; 0,5}.
- **`calib_C` se vuelve a sortear en cada réplica,** así que la cobertura condicionada verdadera fluctúa alrededor de 0,90: DE de 0,0102 a 0,0109 y media de 0,900 a 0,901.
- **El IC sale solo de test.** Su semiamplitud media es de 0,0144 a 0,0149.
- **Escenarios:**
  - cobertura marginal real en Reject de 0,85 y de 0,87;
  - tamaño del estrato predicho de Reject en `calib_C` de 616, 822 y 1.028 imágenes (0,75, 1 y 1,25 veces el de EyeQ).
  - El tamaño real del estrato predicho saldrá de la cabeza de (c) sobre `calib_C` en el ensayo general.

**H3: potencia por paso de la secuencia** (cada paso incluye haber superado los anteriores). Rango sobre ρ_ojo y el tamaño del estrato predicho:

| Paso | Cobertura marginal real | δ = 0,015 | δ = 0,02 | δ = 0,025 | δ = 0,03 |
| --- | --- | --- | --- | --- | --- |
| H3a | 0,85 | 1,00 | 1,00 | 1,00 | 1,00 |
| H3a | 0,87 | 0,92–0,96 | 0,92–0,96 | 0,92–0,96 | 0,92–0,96 |
| H3b (sin la puerta de H3a) | — | 0,50–0,53 | 0,65–0,70 | 0,76–0,80 | **0,86–0,88** |
| H3b tras H3a | 0,85 | 0,50–0,53 | 0,65–0,70 | 0,76–0,80 | **0,86–0,88** |
| H3b tras H3a | 0,87 | 0,45–0,50 | 0,59–0,66 | 0,70–0,76 | 0,79–0,84 |
| H3c tras H3a y H3b | 0,85 | 0,32–0,34 | 0,48–0,53 | 0,62–0,67 | 0,75–0,81 |
| H3c tras H3a y H3b | 0,87 | 0,27–0,31 | 0,42–0,49 | 0,55–0,63 | 0,67–0,76 |

**Decisión sobre δ, aprobada el 11 nov** (regla: el menor δ del conjunto con potencia ≥ 80 %): **δ = 0,03**.
- Con δ = 0,03, H3b llega al 86-88 % si la cobertura marginal real es 0,85.
- Si es 0,87, queda en el 79-84 %, en el límite.
- δ = 0,025 da el 76-80 %, por debajo.
- **Justificación clínica:** en imágenes rechazables, el conjunto de predicción no deja escapar más de 3 casos de cada 100 por encima del objetivo del 10 %.
- **H3c,** en último lugar de la secuencia: con δ = 0,03 tiene una potencia del 67-81 %, condicionada a superar H3a y H3b. Con el tamaño real del estrato predicho (ensayo general, más abajo), la potencia declarada es del 73-82 %.

**H3a:** potencia de 1,00 para detectar una cobertura marginal real de 0,85, y de 0,92 a 0,96 para una de 0,87.

**H1: no inferioridad en Good** (regla de Δ en §1: el menor de {0,01; 0,015} con potencia ≥ 80 %, con las entradas de val) (Δ = 0,01, IC del 95 %, modelos fijos, bootstrap por paciente sobre test, correlación entre ojos de 0,5). Es la potencia del paso por sí solo. En la secuencia hay que superar antes la mejora en Reject, cuyo efecto real no se conoce.

| AUC en Good | Correlación de puntuaciones entre (a) y (b) | Δ = 0,01 | Δ = 0,015 | Δ = 0,02 |
| --- | --- | --- | --- | --- |
| 0,93 | 0,7 | 0,65 | 0,94 | 1,00 |
| 0,93 | 0,8 | 0,79 | 0,99 | 1,00 |
| 0,93 | 0,9 | 0,97 | 1,00 | 1,00 |
| 0,96 | 0,7 | 0,87 | 1,00 | 1,00 |
| 0,96 | 0,8 | 0,96 | 1,00 | 1,00 |
| 0,96 | 0,9 | 1,00 | 1,00 | 1,00 |

- **Con Δ = 0,01**, la potencia llega al 80 % salvo con un AUC en Good de 0,93 y una correlación ≤ 0,8.
- **Con Δ = 0,015**, llega en todos los escenarios.
- **Lo que fija el valor:** el ensayo general estima en val el AUC en Good y la correlación de las puntuaciones de (a) y (b). Después repite esta simulación con esos valores (`power_h1_val_inputs.json`) y la de H3c con el tamaño real del estrato predicho (`power_h3_pred_size.json`). Esas cifras están a continuación.

**Cifras del ensayo general sobre val (11 nov, commit `f459bcb`; salidas en `/raid/adcogra/outputs/eval_dryrun/val_11nov/`).** Las entradas salen de val, con un solo modelo por régimen. No se ha mirado test.

- **H1:** el AUC en Good de (b) es 0,957 y la correlación de puntuaciones dentro de clase entre (a) y (b) es 0,92 (0,91 en negativos y 0,99 en positivos). Con estas entradas, la potencia es de 1,00 tanto con Δ = 0,01 como con Δ = 0,015; la semianchura media del IC del 95 % es de 0,0034. **Por la regla, Δ = 0,01** (`h1_margin_decision.json`).
- **H3c:** el estrato Reject predicho por la cabeza de (c) en `calib_C` tiene **1.255 imágenes**, frente a 822 en Reject de EyeQ. Con δ = 0,03, la potencia de H3c, condicionada a superar H3a y H3b, es del **73-82 %** (ρ_ojo de 0 a 0,5 y cobertura marginal real de 0,85 o 0,87). **Esta es la potencia declarada de H3c** (`power_h3_pred_size.json`).

## 4. Análisis de sensibilidad

- **Recortes problemáticos:** se excluyen los recortes de respaldo (`fallback_bbox` y `fallback_full`) y las 27 imágenes casi negras.
- **Duplicados:** se excluyen del test las imágenes con un posible duplicado en train según las versiones de la auditoría con 12 y 16 celdas (`results/duplicate_audit_v3/sensitivity.csv`), y se comprueba que los resultados no cambian.
- **Imágenes sin EyeQ:** dos versiones, todas y solo con EyeQ.
- **Variabilidad entre semillas:** ampliación A, si llega a tiempo.

## 5. Ampliaciones (recetas fijadas de antemano)

- **A. Semillas:** 2 ensembles más por régimen y MC-dropout en cada semilla.
- **B. Familia excluida:** el régimen (b) se entrena sin el desenfoque por error de foco (`exclude_families: [defocus]`) y se evalúa con él (ensemble de 3).
- **C. Segundo test externo: APTOS 2019** (train público), con referable = grado ≥ 2.
  - Al no tener etiquetas de calidad, los estratos salen de la cabeza de calidad de (c).
  - Mismo protocolo que con Messidor-2, pero con bootstrap por imagen, porque no hay identificador de paciente. Se declara como limitación: las imágenes del mismo paciente pueden no ser independientes.
  - **Solo si el núcleo ha terminado antes del 2 de diciembre.** La descarga tiene términos de Kaggle: la hace Adrián.

## 6. Registro de cambios

**Referencia temporal:** el ensayo general sobre val se ejecutó el 11 nov de 21:32 a 21:59 (commit `f459bcb`), con un modelo por régimen, salvo (a), con los tres del barrido de lr. Fue la primera vez que se vieron resultados de la evaluación, y solo de val. **Test no se ha abierto.** Cada cambio indica si es anterior o posterior a ese ensayo.

| N.º | Fecha | Cambio | Motivo | Commit | Respecto al ensayo |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 nov | Borrador del plan: H1-H3 con los criterios de `reviews/plan_P1.md` §4 | Primera versión | `16215bb` | Antes |
| 2 | 10 nov | Cierre con las respuestas de Adrián: margen de no inferioridad de 0,01 en H1; APTOS 2019 como ampliación C; Mondrian-predicho en la familia primaria de H3; Messidor-2 como referencia con etiquetas limpias; 12 épocas en todos los regímenes; curva y ECE de val por época para el suplementario; margen de 0,002 en la regla del lr | `reviews/estado_10nov_a0_revision.md` | `02ca1aa` | Antes |
| 3 | 11 nov | LAC es el método primario de H3 y APS, secundario en su propia familia; Holm sobre los niveles de confianza; contrastes y familia de H2 | `reviews/estado_11nov_revision.md` | `b2d6487` | Antes |
| 4 | 11 nov | Un MC-dropout por régimen (aMC, bMC, cMC). **Revertido en el cambio 14** | `reviews/estado_11nov_revision.md` §4 | `b2d6487` | Antes |
| 5 | 11 nov | H3 reformulada como H3a (infracobertura marginal) y H3b (no inferioridad de Mondrian), en lugar de "el IC incluye 0,90"; conjunto degradado determinista; alcance de MC-dropout como dropout de última capa | `reviews/estado_11nov_tarde_revision.md` | `fc66846` | Antes |
| 6 | 11 nov | **Estimando primario de H3: cobertura condicionada a la calibración** (bootstrap solo sobre test); con `calib_C` remuestreado, secundario | `reviews/potencia_H3_revision.md` | `a9f708e` | Antes |
| 7 | 11 nov | **Secuencia fija** (gatekeeping) en H1 y H3, en lugar de Holm; Holm se mantiene en H2 | `reviews/potencia_H3_revision.md` | `a9f708e` | Antes |
| 8 | 11 nov | **δ = 0,03** en H3b y H3c, por la regla del menor δ con potencia ≥ 80 % en una simulación que solo usa tamaños | `reviews/potencia_decisiones_11nov.md`; §3.1 | `a9f708e`, `2819474` | Antes |
| 9 | 11 nov | H3c en último lugar de la secuencia, con el mismo δ y su potencia declarada (67-81 % con tamaños supuestos) | `reviews/potencia_decisiones_11nov.md` | `2819474` | Antes |
| 10 | 11 nov | **"Baja calidad" de H1 es Usable ∪ Reject**, no solo Reject; una sola cadena de 4 pasos | Corrección: así estaba preregistrado en `reviews/plan_P1.md` §4 | `2819474` | Antes |
| 11 | 11 nov | **Contraste ρ epistémica − ρ aleatórica restituido** como tercer contraste de H2 | Corrección: estaba preregistrado en `reviews/plan_P1.md` §4 y faltaba | `2819474` | Antes |
| 12 | 11 nov | Regla de Δ de H1: el menor de {0,01; 0,015} con potencia ≥ 80 %, con entradas de val | `reviews/potencia_decisiones_11nov.md` | `2819474` | Antes (la regla) |
| 13 | 11 nov | **Δ = 0,01** por la regla del cambio 12, y **potencia declarada de H3c del 73-82 %** con el tamaño real del estrato predicho (1.255 imágenes) | Resultado de las reglas ya fijadas, con entradas del ensayo en val | `7edd621` | Después (aplicación de reglas anteriores) |
| 14 | 11 nov | **MC-dropout solo en (c)** (cMC): 16 modelos. aMC y bMC no se entrenan | Se restituye `reviews/plan_P1.md`; el cambio 4 fue un error de la revisión. `scripts/train.py` ya lo exigía | Congelación | Después (vuelve a lo preregistrado) |
| 15 | 11 nov | **La variante con temperatura es la principal** en H3; sin temperatura, secundaria. Se elimina "se decide en val" | Así está definido el método primario ("LAC sobre el ensemble con temperatura") | Congelación | Después (decisión tomada sin usar los resultados) |
| 16 | 11 nov | **Añadido exploratorio:** Mondrian por estrato × clase, con el tamaño de calibración de cada celda, y tasa de referables perdidos por estrato y variante | En val, la cobertura de los positivos de Reject fue de 0,49-0,66, también con Mondrian | Congelación | **Después. Motivado por lo visto en val; no confirmatorio** |
| 17 | 11 nov | Aclaraciones: la secuencia de H3 y la familia de H2 usan el ensemble de (c); el peso de la pérdida de calidad de (c) es 0,5, sin búsqueda | Ya estaba fijado en el código (`7cf47f6`, `2819474`, `9bc2fad`) y faltaba en el texto | Congelación | Después (sin cambios de valor) |

**Criterios sustituidos, que ya no rigen:**
- "El IC incluye 0,90 o su límite inferior es ≥ 0,89" (H3, `reviews/plan_P1.md`): sustituido por H3a y H3b con δ = 0,03 (cambios 5 y 8).
- Holm en H1 y H3: sustituido por la secuencia fija (cambio 7).
- "Baja calidad" como solo Reject: era un error del borrador (cambio 10).

**Limitaciones registradas:**
- a0 con lr 10⁻⁴ se entrenó antes de añadir la ECE por época (commit `d3f8afa`), así que su `history.json` no la tiene. No afecta al núcleo, que usa lr 5·10⁻⁵.
- El ensayo general usó en (a) los tres modelos del barrido de lr y un solo miembro en (b) y (c). Sus cifras no son resultados del paper.

**Erratas tras la congelación:**
1. **12 nov** (`reviews/fase_4_lista_jobs_revision.md`, decisión 2; solo cambia este apartado). Precisión del cambio 17: que la secuencia de H3 se decide con el ensemble de (c) estaba fijado en `scripts/evaluate.py` desde el commit `7cf47f6` (11 nov, 12:47), y que la familia de H2 usa (c) por defecto (`--h2-regime c`), desde `2819474` (11 nov, 16:10). Los dos son anteriores al ensayo general (11 nov, 21:32). Las mismas secuencias se informan para (a) y (b) como secundarias, en la misma tabla (`sequences.csv`), para que se vea que la conclusión no depende del régimen elegido. El peso de 0,5 de la pérdida de calidad se mantiene sin la búsqueda en val que preveía `reviews/plan_P1.md`: es una desviación declarada de ese plan. SHA-256 del fichero congelado el 11 nov: `32dfe58988a7b0f119854de8ff846b68c82d4cf69935cb686c73002e28cd7131`; el de esta versión está en `PROGRESS.md`.
2. **12 nov** (visto bueno de Adrián tras el ensayo final en val; solo cambia este apartado). **Potencia declarada de H3c: del 72 al 80 %,** condicionada a superar H3a y H3b, con δ = 0,03. Sustituye al 73-82 % del §1 y del §3.1, que se calculó con 1.255 imágenes de Reject predicho en `calib_C`: ese tamaño salió de un solo modelo de (c) en el ensayo del 11 nov. Con el ensemble de 5 de (c), que es el que se evalúa, el estrato tiene **1.092 imágenes** (ensayo final en val, 12 nov, commit `46028d2`). Mismo script, semilla y número de simulaciones (`scripts/power_analysis.py --only h3 --pred-calib-images 1092 --n-sim 1000`, commit `19af641`): 0,795 y 0,778 con cobertura marginal real de 0,85 (ρ_ojo de 0 y de 0,5), y 0,749 y 0,718 con 0,87. El tamaño del estrato predicho es una entrada de tamaños, no un resultado; no cambia ningún criterio, margen ni secuencia. Test seguía sin abrir.
3. **12 nov, tras abrir test** (`reviews/fase_4_resultados_revision.md` §2). **Se añade H4 (§7)**, preregistrada para APTOS 2019 antes de descargarlo. Es una hipótesis nueva, no cambia H1-H3 ni sus criterios. Su motivación es un resultado exploratorio de test interno (referables perdidos con Mondrian estrato × clase), y por eso solo se contrasta en datos que nadie ha visto. Tag `h4-preregistered`. El mismo día, antes de obtener APTOS, se añadió el análisis secundario de recalibración local en dos mitades y se movió el tag.
4. **12 nov, con APTOS descargado y preprocesado pero sin abrir** (sin inferencia, sin métricas y sin ver imágenes ni etiquetas). Lo pide Adrián. **Enmienda al bootstrap de H4 (§7):**
   - **Unidad de remuestreo:** el bootstrap de H4, principal y secundario, se hace por componente de duplicados de APTOS, no por imagen.
   - **Mitades:** la división en mitades de la recalibración local mantiene juntos los componentes.
   - **Sensibilidad:** el análisis por imagen pasa a sensibilidad.
   - **Componentes:** salen de la auditoría v3 de APTOS consigo mismo y frente al train de EyePACS (`scripts/audit_duplicates_aptos.py`). Usa solo imágenes, el método y los umbrales de la v3 (14 celdas, 20 inliers) y la regla contra cadenas, con la imagen como unidad porque APTOS no tiene identificador de paciente: un componente de más de 12 imágenes se rehace con enlaces de 16 celdas o más, y lo que siga pasando el límite no se fusiona.
   - **Resultado de la auditoría, antes de abrir APTOS** (`a472606`):
     - **Pares confirmados:** 170 dentro de APTOS y 0 entre APTOS y el train de EyePACS.
     - **Componentes:** 153 de 2 imágenes o más (146 de 2, 6 de 3 y 1 de 4), con 314 imágenes. La regla contra cadenas no se aplicó a ninguno. En total hay 3.501 clústeres.
     - **Fichero:** `outputs/audit/duplicates_aptos_v3/aptos_components.csv`, protegido contra escritura, con SHA-256 `082033c583d1b3cde0d4feedaf9ddd08b7cbeb75f8ff3a12f27294b4d1a58602`. H4 usa ese fichero.
   - **Lo que no cambia:** el criterio, el estadístico, el número de remuestras, la semilla y el mínimo de 30 referables. Tag `h4-preregistered` movido.
5. **13 nov** (Adrián; solo cambia este apartado). **La ampliación B (§5) no se realiza, por prioridades.** No se entrenó ni se evaluó ningún modelo sin la familia de desenfoque por error de foco. Lo que dice §5 de B queda como receta no ejecutada; ningún resultado del paper sale de ella.

## 7. H4 (preregistrada el 12 nov, antes de obtener APTOS)

**Origen.** En test interno, Mondrian por estrato × clase perdió menos referables en Reject que Mondrian por estrato (0,088 frente a 0,241 con el estrato predicho). Ese análisis es **exploratorio**: se añadió tras el ensayo general en val (§6, cambio 16). Solo puede pasar a confirmatorio en datos que nadie ha visto. APTOS 2019 (ampliación C) **no se ha descargado** cuando se escribe y se congela esta sección (`reviews/fase_4_resultados_revision.md` §2). La descarga la hace Adrián después del tag `h4-preregistered`.

- **Datos:** APTOS 2019, partición train pública, referable = grado ≥ 2 (§5, C). Preprocesado con el mismo recorte y la misma resolución que EyePACS; las imágenes cuyo recorte falle se cuentan y se informan, sin quitarlas en silencio. No hay etiquetas de calidad ni identificador de paciente.
- **Modelo y calibración:** el ensemble de 5 de (c) del núcleo, con su temperatura de `calib_T`. Umbrales de `calib_C` de EyePACS, los mismos que en test interno (`thresholds.json` del tag `test-opened`), sin recalibrar en APTOS. LAC, α = 0,10. Estrato = el predicho por la cabeza de calidad de (c).
- **H4, criterio confirmatorio:** en el estrato **Reject predicho** de APTOS, la tasa de referables perdidos (fracción de imágenes referables cuyo conjunto es exactamente {no referable}) es menor con **Mondrian estrato × clase** que con **Mondrian por estrato**. Estadístico: diferencia pareada (estrato × clase − estrato) sobre las mismas imágenes. IC del 95 % por percentiles con 2.000 remuestras **por componente de duplicados de APTOS** (enmienda del 12 nov, cambio 4 del §6), semilla 20261112. Se remuestrean los componentes de las imágenes del estrato, con todas sus imágenes del estrato, y el número de referables varía. **Se cumple si el límite superior es < 0.** Una sola hipótesis: sin corrección por multiplicidad.
- **Secundarios (descriptivos, sin criterio):**
  - lo mismo en el estrato **Usable predicho**;
  - la cobertura global y por estrato predicho de las dos variantes;
  - el tamaño medio de los conjuntos y la fracción de conjuntos completos, como coste de proteger a los positivos;
  - el número de imágenes y de referables de APTOS en cada estrato predicho y en cada celda de calibración.
- **Componentes de duplicados** (enmienda del 12 nov):
  - **Origen:** la auditoría v3 de APTOS consigo mismo y frente al train de EyePACS, solo con imágenes. Mismo método, 14 celdas y 20 inliers.
  - **Regla contra cadenas:** con la imagen como unidad, porque APTOS no tiene identificador de paciente. Un componente de más de 12 imágenes se rehace con enlaces de 16 celdas o más, y lo que siga pasando el límite no se fusiona.
  - **Imágenes sin duplicados:** cada una es su propio componente.
  - **Sensibilidad:** los mismos IC y la misma división en mitades, pero por imagen suelta.
- **Limitaciones declaradas:** los componentes de duplicados no son pacientes. Las imágenes de un mismo paciente que no son duplicados (por ejemplo, los dos ojos) pueden no ser independientes, y eso estrecha los IC. Hay cambio de dominio respecto a EyePACS.
- **Si el estrato Reject predicho de APTOS tiene menos de 30 referables,** H4 no se evalúa como confirmatoria y se informa como descriptiva, con el recuento.
- **Secundario, recalibración local** (añadido el 12 nov, antes de obtener APTOS; Adrián): APTOS se divide al azar en dos mitades **que mantienen juntos los componentes de duplicados** (enmienda del 12 nov). Los componentes, ordenados por nombre, se permutan con numpy (`numpy.random.default_rng(20261112)`) y se recorren en ese orden: van a la mitad de calibración mientras el total acumulado de imágenes no pase de la mitad redondeada hacia abajo, y el resto se evalúa. Con imágenes sueltas, esta regla coincide con la permutación por imagen de la versión anterior, que queda como sensibilidad. Las dos variantes (Mondrian por estrato y Mondrian estrato × clase, con el estrato predicho) se recalibran en la mitad de calibración y se evalúan en la otra mitad, con las mismas magnitudes que el análisis principal: la diferencia pareada de referables perdidos en Reject y Usable predichos, la cobertura y el tamaño medio. Bootstrap por componente sobre la mitad de evaluación, con la calibración fija. Es descriptivo y no cambia el criterio de H4, que se decide con los umbrales de `calib_C`. Si una celda de calibración (estrato, clase) de la mitad de calibración tiene menos de 9 imágenes, su umbral es infinito (el conjunto incluye esa clase), como en el resto del estudio, y se informa del recuento de cada celda.

**Potencia** (`scripts/power_h4.py`, semilla 20261112, 2.000 simulaciones con 2.000 remuestras; `results/power/power_h4.json`). Solo entran tamaños supuestos y el efecto pareado observado en test interno (626 referables en Reject predicho: los dos fallan en 55, solo Mondrian por estrato en 96, solo estrato × clase en 0). El tamaño real de APTOS por estrato no se conoce hasta tenerlo.

| Efecto supuesto | Prevalencia de referables en Reject predicho | n = 200 | n = 400 | n = 800 |
| --- | --- | --- | --- | --- |
| El observado en EyePACS | 0,29 | 0,98 | 1,00 | 1,00 |
| El observado en EyePACS | 0,50 | 1,00 | 1,00 | 1,00 |
| La mitad | 0,29 | 0,65 | 0,98 | 1,00 |
| La mitad | 0,50 | 0,95 | 1,00 | 1,00 |
| La mitad, con un 2 % de referables que solo pierde estrato × clase | 0,29 | 0,26 | 0,50 | 0,81 |
| La mitad, con un 2 % de referables que solo pierde estrato × clase | 0,50 | 0,44 | 0,74 | 0,96 |

- Con el efecto de EyePACS, la potencia es ≥ 0,98 desde 200 imágenes en Reject predicho.
- Si el efecto se reduce a la mitad fuera de dominio y aparecen pérdidas que solo tiene estrato × clase (en EyePACS no hubo ninguna), la potencia baja al 26-96 % según el tamaño: **se declara así.**
