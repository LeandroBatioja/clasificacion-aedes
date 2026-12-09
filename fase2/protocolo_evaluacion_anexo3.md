# Protocolo de evaluación — Anexo 3: plataforma frente a país

**Proyecto:** Comparación de arquitecturas de aprendizaje profundo para la clasificación de mosquitos vectores del dengue
**Autor:** Leandro Steven Batioja Mena — PUCE Esmeraldas
**Versión:** 1.0 — 2026-12-08
**Ubicación:** `fase2/protocolo_evaluacion_anexo3.md`
**Complementa a:** `protocolo_evaluacion.md` v1.0 (SHA-256 `0a88a99c…cb31`), `protocolo_evaluacion_anexo_fase6.md` v1.0 (`e1695322…ebfe`) y `protocolo_evaluacion_anexo2.md` v1.0 (`c1c81e94…bed5`, Zenodo doi:10.5281/zenodo.24766141), que no se modifican

---

## 0. Estatus y registro

Este anexo responde a la observación del tutor del 08/12/2026: probar con *Ae. aegypti* de iNaturalist tomados fuera de Ecuador que no estén en el entrenamiento, para separar el efecto de la plataforma del efecto del país. Fija los datos, las medidas y los criterios **antes de descargar los datos nuevos y antes de ejecutar ningún modelo sobre ellos**.

**Registro con fecha.** El anexo se deposita en Zenodo antes de ejecutar. El identificador del depósito y la huella SHA-256 se anotan en la bitácora.

**Estatus de los resultados.** El análisis es complementario: no cambia la jerarquía de selección ni los resultados de la Fase 6 y del Anexo 2. Puede cambiar cómo se interpreta el rendimiento en el conjunto ecuatoriano y cómo se estima el rendimiento dentro de iNaturalist. Los modelos son los de la corrida mediana de la Fase 5, sin reentrenar (EfficientNet-B0 46, MobileNetV3-Large 43, ResNet50 44 y ViT-S/16 46), y las cinco corridas para la estabilidad.

---

## 1. Motivo

El conjunto ecuatoriano procede de iNaturalist, la plataforma que los modelos asocian con *Ae. aegypti* (Anexo 2, análisis A). Su sensibilidad en *Ae. aegypti* (0,65–0,82) puede deberse a la plataforma y no a que los modelos generalicen a fotografías de Ecuador. Para separarlo hace falta un grupo de la misma plataforma y la misma especie, tomado fuera de Ecuador y sin relación con el entrenamiento:

| Grupo | Plataforma | País | Especie | En el entrenamiento |
|---|---|---|---|---|
| EC-ae (Fase 6) | iNaturalist | Ecuador | *Ae. aegypti* | No |
| **I-ae2 (nuevo)** | iNaturalist | Fuera de Ecuador | *Ae. aegypti* | **No** |
| I-ae (prueba de la Fase 6) | iNaturalist | Fuera de Ecuador | *Ae. aegypti* | No, pero de la misma descarga que el entrenamiento |
| I-al (Anexo 2) | iNaturalist | Fuera de Ecuador | *Ae. albopictus* | No |

- **I-ae2 frente a EC-ae** cambia solo el país: separa plataforma de país.
- **I-ae2 frente a I-ae** comprueba si la prueba de la Fase 6 se benefició de compartir descarga, época y observadores con el entrenamiento.
- **I-ae2 junto a I-al** forma un subconjunto de iNaturalist con ambas especies totalmente independiente del entrenamiento.

---

## 2. Datos (I-ae2)

Mismos criterios que la descarga original de *Ae. aegypti* (Entrada 006 quinquies) y que I-al (Anexo 2, A.2), salvo la exclusión de todo lo ya descargado:

| Criterio | Valor |
|---|---|
| Taxón | *Aedes aegypti*, con sus subespecies |
| Calidad | Grado de investigación |
| Licencia de la foto | CC0, CC BY o CC BY-NC |
| País | Fuera de Ecuador; se excluyen las observaciones sin ubicación |
| **Exclusión del entrenamiento** | Se excluye toda observación presente en la procedencia de iNaturalist de la Fase 3 (las 1.100 descargadas, que incluyen las de entrenamiento, validación y prueba), y toda imagen cuyo MD5 coincida con una del conjunto depurado v2 o de I-al |
| Fotos por observación | Una (la primera con licencia válida) |
| Máximo por observador | 10 dentro de I-ae2 |
| Tamaño | 300 observaciones elegidas al azar entre las elegibles (semilla 42), antes de la depuración |
| Depuración | E1, E2, E5 y E6 con los umbrales de la Fase 3 |
| Estadio (E7) | Se excluyen las observaciones con anotación comunitaria de estadio no adulto. El investigador revisa las demás en hojas de miniaturas **antes de evaluar** y excluye las que no muestren un mosquito adulto |

Se registra para cada imagen si su observador ya aparece en la procedencia de iNaturalist de la Fase 3. No se aplica la verificación morfológica de la Entrada 007; se declara como limitación, igual que en I-al.

---

## 3. Medidas

Sobre las imágenes depuradas de I-ae2:

1. **sens(I-ae2):** proporción clasificada como *Ae. aegypti*.
2. **Δ_país = sens(I-ae2) − sens(EC-ae)**, con EC-ae = las 71 imágenes de *Ae. aegypti* en grado de investigación del conjunto ecuatoriano (Fase 6; anexo de la Fase 6, 6).
3. **Δ_descarga = sens(I-ae) − sens(I-ae2)**, con I-ae = las 160 imágenes de *Ae. aegypti* de iNaturalist de la prueba.
4. **Subconjunto iNaturalist independiente:** I-ae2 + I-al. Macro F1, exactitud balanceada y tasa de predicción de *Ae. aegypti* en cada especie. La jerarquía de selección (plan 3.8; anexo de la Fase 6, 4) se aplica también sobre este subconjunto.

**Intervalos.** IC del 95 % por *bootstrap* de percentiles con 2.000 réplicas y semilla 42. En I-ae2 e I-al se remuestrean imágenes (cada una es una observación distinta); en EC-ae, observaciones de iNaturalist; en I-ae, los grupos de la partición. En cada diferencia, los dos términos se remuestrean de forma independiente.

Se informan la corrida mediana (análisis principal) y la media ± DE de las cinco corridas.

**Análisis de sensibilidad (descriptivos).**
- Δ_país sin la observación 156329843 (32 vistas parciales al microscopio; anexo de la Fase 6, 6.1).
- sens(I-ae2) solo en las imágenes cuyo observador no aparece en la procedencia de la Fase 3.

---

## 4. Criterios de decisión (por arquitectura)

**País (Δ_país):**

| Resultado | Interpretación registrada de antemano |
|---|---|
| Δ_país ≥ 0,05 y su IC excluye 0 | **Efecto de país:** las fotografías de Ecuador se reconocen peor que las de iNaturalist de fuera de Ecuador |
| Δ_país ≤ −0,05 y su IC excluye 0 | **Efecto de país inverso:** las fotografías de Ecuador se reconocen mejor |
| Cualquier otro caso | **Sin evidencia de efecto de país:** el rendimiento en Ecuador es el esperable para la plataforma; no puede leerse como generalización al país |

Con EC-ae (71 imágenes, 19 observaciones) el IC será amplio. Un resultado "sin evidencia" no demuestra que no haya efecto de país: se reporta con el ancho del intervalo.

**Descarga (Δ_descarga):**

| Resultado | Interpretación registrada de antemano |
|---|---|
| Δ_descarga ≥ 0,05 y su IC excluye 0 | **Ventaja de la prueba:** I-ae se benefició de compartir descarga con el entrenamiento. El subconjunto iNaturalist independiente (I-ae2 + I-al) sustituye al del Anexo 2 como estimación principal dentro de iNaturalist |
| Cualquier otro caso | Sin evidencia de ventaja; se reportan ambos subconjuntos |

**Atajo con datos independientes.** Se confirma el atajo por plataforma del Anexo 2 si, en el subconjunto I-ae2 + I-al, la tasa de predicción de *Ae. aegypti* supera 0,50 en **ambas** especies: el modelo llama *aegypti* a la mayoría de las fotografías de iNaturalist sea cual sea la especie.

---

## 5. Salidas

| Script | Salida |
|---|---|
| `fase3/preparar_inat_aegypti.py` | `fase6/anexo3/inat_aegypti/`: `procedencia.csv`, `exclusiones.csv`, `indice.csv`, `hojas/`, `no_adultos.txt`, `conjunto_I-ae2.csv`, `resumen.json` |
| `fase6/evaluar_anexo3.py` | `fase6/anexo3/`: `predicciones/`, `anexo3.json`, `anexo3_casos.csv`, `log_anexo3.txt` y `reporte_anexo3.json`, con la huella SHA-256 de este anexo |
