# Protocolo de evaluación — Anexo 2: análisis solicitados por el tutor

**Proyecto:** Comparación de arquitecturas de aprendizaje profundo para la clasificación de mosquitos vectores del dengue
**Autor:** Leandro Steven Batioja Mena — PUCE Esmeraldas
**Versión:** 1.0 — 2026-12-02
**Ubicación:** `fase2/protocolo_evaluacion_anexo2.md`
**Complementa a:** `protocolo_evaluacion.md` v1.0 (SHA-256 `0a88a99c…cb31`) y `protocolo_evaluacion_anexo_fase6.md` v1.0 (`e1695322…ebfe`), que no se modifican

---

## 0. Estatus y registro

Este anexo responde a las observaciones del tutor del 02/12/2026 sobre la Fase 6. Fija tres análisis adicionales **antes de descargar los datos nuevos y antes de ejecutar ningún modelo sobre ellos**:

- A. Prueba de plataforma con *Ae. albopictus* de iNaturalist.
- B. Atribución por oclusión, común a las cuatro arquitecturas.
- C. Prueba de solo mosquito y solo fondo.

**Registro con fecha.** Antes de ejecutar los análisis, el anexo se deposita en un registro público que asigna fecha (OSF o Zenodo). El identificador del depósito y la huella SHA-256 se anotan en la bitácora. Se envía además al tutor por Teams.

**Estatus de los resultados.** Los tres análisis son complementarios. No cambian la jerarquía de selección (plan 3.8), pero sí pueden matizar o retirar la conclusión de que ningún modelo depende del tipo de fotografía. Los modelos evaluados son los de la corrida mediana de la Fase 5, sin reentrenar: EfficientNet-B0 46, MobileNetV3-Large 43, ResNet50 44 y ViT-S/16 46.

---

## A. Prueba de plataforma: *Ae. albopictus* de iNaturalist

### A.1 Motivo

En la parte de campo del entrenamiento, *Ae. aegypti* procede casi solo de iNaturalist y *Ae. albopictus* solo de Mosquito Alert. Un modelo que hubiera aprendido "iNaturalist → *aegypti*" clasificaría como *aegypti* fotografías de *Ae. albopictus* tomadas en iNaturalist. El entrenamiento no contiene ninguna fotografía de *Ae. albopictus* de iNaturalist, así que la prueba es independiente del entrenamiento.

### A.2 Datos (criterios de la Entrada 006 quinquies, sin cambios salvo el taxón)

| Criterio | Valor |
|---|---|
| Taxón | *Aedes albopictus*, con sus subespecies |
| Calidad | Grado de investigación |
| Licencia de la foto | CC0, CC BY o CC BY-NC |
| País | Fuera de Ecuador; se excluyen las observaciones sin ubicación |
| Fotos por observación | Una (la primera con licencia válida) |
| Máximo por observador | 10 |
| Tamaño | 300 observaciones elegidas al azar entre las elegibles (semilla 42), antes de la depuración |
| Depuración | E1, E2, E5 y E6 con los umbrales de la Fase 3 (E6: varianza del Laplaciano < 10; E5: rango dinámico < 40) |
| Estadio (E7) | Se excluyen las observaciones con anotación comunitaria de estadio no adulto. El investigador revisa las demás en hojas de miniaturas **antes de evaluar** y excluye las que no muestren un mosquito adulto |
| Duplicados | Se excluye toda imagen cuyo MD5 coincida con una del conjunto depurado v2, y toda observación presente en la procedencia de iNaturalist de la Fase 3 |

El tamaño de 300 da un IC del 95 % de unos ± 0,05 para una proporción cercana a 0,80, y supera al estrato I-ae de la prueba (160). Las exclusiones se registran por motivo. No se aplica la verificación morfológica de la Entrada 007; se declara como limitación.

### A.3 Medidas

Sobre las imágenes depuradas (I-al):

1. **Sensibilidad en *Ae. albopictus* en iNaturalist**, sens(I-al): proporción clasificada como *Ae. albopictus*.
2. **Δ_plataforma = sens(M-al) − sens(I-al)**: misma especie en las dos plataformas. sens(M-al) es la de la prueba de la Fase 6 (167 imágenes).
3. **Subconjunto iNaturalist con ambas especies**: I-ae de la prueba (160) + I-al. Es la única parte de campo con ambas especies en la misma plataforma. Se reportan macro F1 y exactitud balanceada, y la jerarquía de selección (plan 3.8; anexo de la Fase 6, 4) se aplica también sobre este subconjunto, como análisis de sensibilidad.

IC del 95 % por *bootstrap* de percentiles con 2.000 réplicas y semilla 42. Para I-al se remuestrean imágenes, porque cada una es una observación distinta. Para M-al e I-ae se remuestrean los grupos de la partición. Para Δ_plataforma, los dos términos se remuestrean de forma independiente en cada réplica. Se informan la corrida mediana (análisis principal) y la media ± DE de las cinco corridas (estabilidad).

### A.4 Criterio de decisión (por arquitectura)

| Resultado | Interpretación registrada de antemano |
|---|---|
| sens(I-al) < 0,50 | **Atajo por plataforma**: la mayoría de *Ae. albopictus* de iNaturalist se clasifica como *aegypti* |
| Δ_plataforma ≥ 0,05 y su IC excluye 0 | **Señal de dependencia de la plataforma** |
| Cualquier otro caso | Sin evidencia de atajo por plataforma |

Con atajo o con señal, la conclusión de la Fase 6 de que "ninguna arquitectura depende del tipo de fotografía" se retira para esa arquitectura y se declara como limitación. Si la jerarquía aplicada sobre el subconjunto iNaturalist elige otra arquitectura, la conclusión principal se formula con esa salvedad.

**Lectura alternativa que se reporta.** Una sens(I-al) menor que sens(M-al) también puede deberse a que las fotografías de iNaturalist sean más difíciles, no a la plataforma. Por eso se reporta junto a sens(I-ae): un modelo que favorece *aegypti* en iNaturalist acierta más en I-ae que en I-al.

---

## B. Atribución por oclusión (común a las cuatro arquitecturas)

### B.1 Motivo

Grad-CAM no es equivalente en CNN y transformadores (Entrada 012, Parte E). La oclusión mide directamente cuánto cae la probabilidad de la clase predicha al tapar cada zona, sin usar gradientes ni capas internas, de modo que se aplica igual a las cuatro arquitecturas.

### B.2 Procedimiento

| Elemento | Valor |
|---|---|
| Imágenes | Las 64 de la muestra de Grad-CAM, con sus cajas (`fase3/particion/gradcam_cajas.csv`), sin cambios |
| Entrada | La misma de la evaluación: orientación EXIF, copia de ≤ 512 px y 224 × 224 bicúbico con la normalización de cada modelo |
| Parche | 32 × 32 píxeles con paso de 16 (13 × 13 = 169 posiciones), relleno con el valor 0 del espacio normalizado (el color medio de cada modelo) |
| Mapa | Para cada píxel, la media de la caída de probabilidad de la clase predicha originalmente en los parches que lo cubren; los valores negativos se llevan a 0 |
| Indicadores | Los del protocolo v1.0, 5.4: pico dentro de la caja y concentración |
| Alertas | Las del protocolo v1.0, 5.5: más del 25 % de picos fuera (total o estrato con ≥ 8 informativas) y mediana de concentración ≤ 1 |

Una imagen cuyo mapa sea 0 en todos los píxeles (ningún parche reduce la probabilidad) se marca "sin efecto" y se excluye de la concentración. Se reporta su número.

### B.3 Lectura

Se comparan Grad-CAM y oclusión por arquitectura. Si ViT-S/16 deja de mostrar alertas con la oclusión, su alerta de Grad-CAM se atribuye a la técnica; si las mantiene, se declara como limitación del modelo.

---

## C. Prueba de solo mosquito y solo fondo

### C.1 Procedimiento

Sobre las mismas 64 imágenes, en el espacio de entrada de 224 × 224, con la caja escalada como en Grad-CAM:

| Condición | Qué se conserva | Qué se reemplaza por el valor 0 normalizado |
|---|---|---|
| Original | Toda la imagen | Nada |
| Solo mosquito | La caja | Todo lo exterior a la caja |
| Solo fondo | Todo lo exterior a la caja | La caja |

**Análisis principal:** las 43 imágenes informativas (22 *Ae. aegypti* y 21 *Ae. albopictus*). En las no informativas, la caja ocupa más del 60 % de la imagen y la condición "solo fondo" no tiene sentido; se describen aparte.

### C.2 Medidas

Por arquitectura y condición: exactitud balanceada, exactitud y probabilidad media de la clase verdadera, con IC del 95 % por *bootstrap* estratificado por especie (2.000 réplicas, semilla 42; cada imagen es un grupo distinto). De forma descriptiva, por estrato y por parte:

- **Laboratorio (Ong):** el fondo es el mismo para ambas especies.
- **Campo (I-ae, M-ae y M-al):** el fondo puede asociarse a la plataforma.

### C.3 Criterio de decisión (por arquitectura)

| Resultado | Interpretación registrada de antemano |
|---|---|
| Exactitud balanceada en solo fondo con IC cuyo límite inferior supera 0,50 | **Dependencia del fondo**: el fondo, sin el mosquito, permite al modelo distinguir la especie por encima del azar |
| Cualquier otro caso | Sin evidencia de dependencia del fondo |

La exactitud balanceada en solo mosquito se reporta como indicador de cuánto se apoya el modelo en el espécimen. Ambas condiciones alteran la imagen con regiones artificiales, de modo que se interpretan **comparando arquitecturas** y no como rendimiento en condiciones reales.

---

## D. Salidas

`fase6/evaluar_tutor.py` escribirá en `fase6/tutor/`:

| Archivo | Contenido |
|---|---|
| `inat_albopictus/procedencia.csv`, `exclusiones.csv` | Descarga y depuración de A |
| `plataforma.json`, `plataforma_casos.csv` | Medidas y criterio de A |
| `oclusion_indicadores.csv`, `oclusion_resumen.json`, `oclusion_laminas/` | B, con las mismas láminas que Grad-CAM |
| `enmascarado.json`, `enmascarado_casos.csv` | C |
| `reporte_tutor.json` | Resumen con la huella SHA-256 de este anexo |
