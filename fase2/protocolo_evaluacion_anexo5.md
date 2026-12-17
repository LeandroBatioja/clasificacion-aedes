# Protocolo de evaluación — Anexo 5: etiquetas, fuente y fuentes no vistas

**Proyecto:** Comparación de arquitecturas de aprendizaje profundo para la clasificación de mosquitos vectores del dengue
**Autor:** Leandro Steven Batioja Mena — PUCE Esmeraldas
**Versión:** 1.0 — 2026-12-16
**Ubicación:** `fase2/protocolo_evaluacion_anexo5.md`
**Complementa a:** `protocolo_evaluacion.md` v1.0 (SHA-256 `0a88a99c…cb31`), `protocolo_evaluacion_anexo_fase6.md` v1.0 (`e1695322…ebfe`), Anexo 2 v1.0 (`c1c81e94…bed5`, doi:10.5281/zenodo.24766141), Anexo 3 v1.0 (`47c87201…644d`, doi:10.5281/zenodo.24991890) y Anexo 4 v1.0 (`e067d569…123c`, doi:10.5281/zenodo.25078342), que no se modifican

---

## 0. Estatus y registro

Este anexo responde a las observaciones del tutor del 16/12/2026. Fija los datos, las medidas y los criterios **antes de descargar los datos nuevos, antes de la revisión de etiquetas y antes de calcular cualquier medida nueva**. Se deposita en Zenodo antes de ejecutar; el identificador y la huella SHA-256 se anotan en la bitácora.

No se entrena ningún modelo. Se usan los 20 modelos originales de la Fase 5 (O) y los 20 balanceados del Anexo 4 (B), y las predicciones ya guardadas cuando existen.

**Consulta previa.** Antes de redactar el anexo se consultó en GBIF, sin descargar imágenes ni ejecutar modelos, cuántas ocurrencias con fotografía de cada especie hay fuera de iNaturalist y Mosquito Alert (`fase7/consulta_gbif.txt`, 16/12/2026):

| Fuente no vista | *Ae. aegypti* | *Ae. albopictus* |
|---|---|---|
| International Barcode of Life (iBOL) | 126 | 250 |
| Observation.org | 5 | 356 |
| BugGuide | 24 | 99 |
| NABU\|naturgucker | 2 | 70 |
| Otras fuentes ciudadanas (sin Biodiversity4all, derivada de iNaturalist) | 4 | 17 |

Fuera de iNaturalist y Mosquito Alert no hay suficientes *Ae. aegypti* de fuentes ciudadanas para una prueba con ambas especies; por eso se definen dos pruebas distintas (sección 4).

---

## 1. Motivo

| Observación del tutor | Análisis |
|---|---|
| 1. Los 286 *Ae. albopictus* de iNaturalist (I-al) no pasaron por la verificación de etiquetas y son la base del hallazgo principal | Sección 2 |
| 2. Mosquito Alert es casi todo europeo e iNaturalist de muchos países: el atajo puede ser de fuente (país, cámara, fondos) y no solo de la plataforma | Sección 3 |
| 3. El modelo balanceado ya vio *Ae. albopictus* de iNaturalist: la mejora puede corregir la falta de cobertura de esa fuente sin que el modelo deje de usar la fuente | Sección 4 |
| 4. Hasta 10 fotos por observador en las fotos nuevas | Sección 5 |

---

## 2. Verificación ciega de etiquetas (V)

**Muestra.** 60 imágenes de I-al (Anexo 2) y 60 de I-ae2 (Anexo 3), por muestreo aleatorio simple con semilla 42. Las 120 se mezclan en orden aleatorio (semilla 42) y se renombran con un código (V001 a V120); se retiran el nombre de archivo, la ubicación, el observador y la especie. La tabla de correspondencia (`clave.csv`) no se abre hasta terminar la revisión.

**Procedimiento** (el mismo de la Entrada 007, sección 2.1 del artículo): un asistente de IA generativa propone, para cada código, la especie observable en el escudo torácico según las claves de Rueda (2004), o la marca como indeterminable; el investigador revisa una por una las propuestas y decide. Después se abre la clave.

**Categorías.** *Confirmada* (la especie decidida coincide con la etiqueta), *discrepante* (no coincide) e *indeterminable*.

**Medidas.** Para I-al y para I-ae2: proporción de confirmadas, discrepantes e indeterminables; sensibilidad de los modelos O y B (corrida mediana) en las 60 imágenes y **solo en las confirmadas**, con IC del 95 % por *bootstrap* de observadores. Se informa también la sensibilidad en el grupo completo (286 y 238) como referencia.

**Criterios.**
- Si la sensibilidad solo con las confirmadas difiere en menos de 0,05 de la de las 60 imágenes, las etiquetas no explican el resultado.
- Si las discrepantes superan el 10 % en I-al, se declara como limitación del hallazgo y se informa su efecto sobre la sensibilidad.

---

## 3. Fuente y geografía (G)

**Región.** El país de cada observación se obtiene de sus coordenadas con geocodificación inversa sin conexión (`reverse_geocoder`, datos GeoNames). Se considera **Europa** el conjunto de países europeos; se excluyen Turquía, Chipre, Georgia, Armenia, Azerbaiyán y Kazajistán, y Rusia solo cuenta como Europa al oeste de 60° E. Los territorios de un país europeo cuentan con ese país.

**Medidas** (modelos O y B, corrida mediana):
- sens(I-al Europa), sens(I-al resto) y Δ_geo = sens(Europa) − sens(resto), con IC por *bootstrap* de observadores estratificado por región.
- La misma comparación en la prueba F2 (sección 4) entre sus observaciones europeas y no europeas.

**Criterios.**
- Si sens(I-al Europa) < 0,5 en el modelo O, el atajo no se explica solo por la geografía: los *Ae. albopictus* europeos de iNaturalist también se clasifican como *Ae. aegypti*.
- Si Δ_geo ≥ 0,10 con un IC que excluye 0, la región contribuye al atajo.
- Con cualquier resultado, en la discusión el fenómeno se denomina **atajo por fuente** (plataforma, región, dispositivo y fondo), del que la plataforma es una parte.
- Si un grupo regional tiene menos de 20 imágenes, sus resultados son solo descriptivos.

---

## 4. Fuentes que ningún modelo vio

### 4.1 Datos

Ocurrencias de GBIF con fotografía (`mediaType=StillImage`), licencia CC0, CC BY o CC BY-NC, una fotografía por ocurrencia (la primera), sin las de iNaturalist ni Mosquito Alert ni las de conjuntos derivados de iNaturalist (Biodiversity4all y otros sitios de la red iNaturalist).

| Prueba | Fuente | Especies | Tamaño |
|---|---|---|---|
| **F1** | iBOL (`040c5662-da76-4782-a48e-cdea1892d14c`): ejemplares de colección identificados por código de barras de ADN | *Ae. aegypti* y *Ae. albopictus* | Todas las disponibles |
| **F2** | Observaciones humanas (`basisOfRecord = HUMAN_OBSERVATION`) de las demás fuentes ciudadanas: Observation.org, BugGuide, NABU\|naturgucker y otras | *Ae. albopictus* (análisis); *Ae. aegypti* (descriptivo) | Todas las disponibles, máximo 10 por observador |

Depuración: E1, E2, E5 y E6 con los umbrales de la Fase 3; duplicados MD5 con el conjunto depurado v2, I-al, I-ae2, I-alM o entre sí. Revisión visual del investigador en hojas de miniaturas, antes de evaluar: se excluyen las imágenes que no muestran un mosquito adulto (larvas, pupas, solo patas o genitalia, placas, etiquetas, recipientes). Las imágenes de un mosquito adulto se conservan aunque estén montadas, en alcohol, borrosas o dañadas.

### 4.2 Medidas (modelos O y B, corrida mediana; cinco corridas como descriptivo)

- **F1:** macro F1, sensibilidad por especie, exactitud balanceada y tasa de predicción de *Ae. aegypti* por especie; diferencia B − O de cada una. IC por *bootstrap* pareado de imágenes estratificado por especie.
- **F2:** sensibilidad en *Ae. albopictus* y diferencia ΔF2 = sens_B − sens_O, con IC por *bootstrap* pareado de observadores. Sensibilidad en *Ae. aegypti*, solo descriptiva.

### 4.3 Criterios

- **Mitigación fuera de iNaturalist (F2):** si ΔF2 ≥ 0,10 con IC que excluye 0, la mejora del modelo balanceado se extiende a una fuente ciudadana no vista; si no, la mejora no se demuestra fuera de iNaturalist y se interpreta como corrección de la falta de cobertura de esa fuente.
- **Fuente sin asociación con la especie (F1):** se informa el macro F1 de O y de B; una diferencia B − O ≥ 0,05 con IC que excluye 0 (en cualquier sentido) se interpreta como mejora o pérdida en una fuente no vista.
- Si F1 tiene menos de 30 imágenes de alguna especie tras la depuración, sus resultados son solo descriptivos.
- **Atajo en F2:** se mantiene el criterio del Anexo 3: si más de la mitad de los *Ae. albopictus* de F2 se clasifica como *Ae. aegypti*, el atajo se extiende a esa fuente.

---

## 5. *Bootstrap* por observador (O)

Como análisis de sensibilidad, se recalculan con *bootstrap* de observadores (columna `autor`; 2.000 réplicas, semilla 42) los intervalos de las medidas que usan fotografías de I-al e I-ae2: sens(I-al), Δ_plataforma, sens(I-ae2), Δ_descarga y macro F1 del subconjunto iNaturalist independiente (modelos O), y R, ΔI y la diferencia de macro F1 independiente del Anexo 4 (O frente a B). La parte de la prueba sigue remuestreando especímenes, como en los anexos originales. **Los resultados registrados en los Anexos 2, 3 y 4 no cambian**; si algún criterio cambia de veredicto con estos intervalos, se informa.

---

## 6. Parámetros comunes y salidas

*Bootstrap*: 2.000 réplicas, semilla 42, IC de percentiles. Corrida mediana: la de la Fase 5 (O) y la del Anexo 4 (B).

| Script | Salida |
|---|---|
| `fase7/preparar_verificacion.py` | `fase7/anexo5/verificacion/`: `hojas/`, `codigos.csv`, `clave.csv`, `revision.csv` |
| `fase7/preparar_gbif.py` | `fase7/anexo5/gbif/`: `procedencia.csv`, `exclusiones.csv`, `hojas/`, `no_adultos.txt`, `conjunto_F1.csv`, `conjunto_F2.csv` |
| `fase7/evaluar_anexo5.py` | `fase7/anexo5/`: `predicciones/`, `anexo5.json`, `log_anexo5.txt`, con la huella SHA-256 de este anexo |
