# Protocolo de evaluación — Anexo 5, Enmienda 1: licencias, miniaturas de BugGuide y revisión de etiquetas sin propuesta de IA

**Proyecto:** Comparación de arquitecturas de aprendizaje profundo para la clasificación de mosquitos vectores del dengue
**Autor:** Leandro Steven Batioja Mena — PUCE Esmeraldas
**Versión:** 1.0 — 2026-12-17
**Ubicación:** `fase2/protocolo_evaluacion_anexo5_enmienda1.md`
**Modifica a:** Anexo 5 v1.0 (`94a32d4d…c360`, doi:10.5281/zenodo.25314189), que no se edita: este documento lo complementa y prevalece solo en los puntos que enumera

---

## 0. Estatus y registro

Esta enmienda se redacta **después de descargar las imágenes de GBIF y de la revisión ciega de etiquetas, y antes de la revisión visual de las imágenes de GBIF y de pasar cualquier modelo por ellas**. Hasta este momento no se ha calculado ninguna medida del Anexo 5 ni se ha abierto `clave.csv`. Se deposita en Zenodo antes de ejecutar `evaluar_anexo5.py`; el identificador y la huella SHA-256 se anotan en la bitácora.

**Lo que se conocía al redactarla** (`fase7/anexo5/log_gbif.txt`, 17/12/2026), con los filtros del Anexo 5 v1.0:

| Prueba | Aceptadas tras depuración | Observación |
|---|---|---|
| F1 *Ae. aegypti* (iBOL) | 69 | 55 de 126 excluidas por licencia CC BY-NC-SA y 2 por CC BY-NC-ND |
| F1 *Ae. albopictus* (iBOL) | 60 | 189 de 250 excluidas por CC BY-NC-SA y 1 por CC BY-SA |
| F2 *Ae. albopictus* | 73 | 53 son de BugGuide; 346 de 542 ocurrencias excluidas por CC BY-NC-ND (Observation.org aporta 356 de las 542) |
| F2 *Ae. aegypti* | 10 | 6 son de BugGuide |

En las 61 exclusiones por resolución (E2), todas de BugGuide, el enlace que GBIF publica para cada fotografía de BugGuide (`bugguide.net/images/cache/…`) es una miniatura de 125 px de ancho, y el registro no incluye enlace a la fotografía original. Las miniaturas que superan el umbral de 100 px de E2 entran a la prueba con una resolución menor que la entrada de los modelos (224 px), de modo que F2 mediría sobre todo el efecto de la resolución y no el de la fuente.

---

## 1. Cambios

**E1. Licencias (F1 y F2; sustituye la frase "licencia CC0, CC BY o CC BY-NC" de la sección 4.1).** Se admite cualquier licencia Creative Commons de la fotografía: CC0, CC BY, CC BY-NC, CC BY-SA, CC BY-NC-SA, CC BY-ND y CC BY-NC-ND. Se excluyen las fotografías sin licencia Creative Commons. Justificación: las imágenes solo se usan para evaluar los modelos; no se redistribuyen, no se publican ni se publica ninguna versión modificada. Se publica únicamente la lista de ocurrencias con su autor, licencia y enlace, como en los anexos anteriores. Como en el Anexo 5, cuenta la licencia de la fotografía y, si no la tiene, la del registro.

**E2. BugGuide (F2).** Se excluyen las ocurrencias de BugGuide (`BugGuide - Identification, Images, & Information For Insects`), porque GBIF solo publica la miniatura de sus fotografías. No se buscan las fotografías originales fuera de GBIF.

**E3. Revisión ciega de etiquetas (sección 2).** La revisión de V001–V120 la hizo el investigador sin propuesta de la IA (columna `propuesta_ia` vacía), con la clave de Rueda y las mismas categorías (`aegypti`, `albopictus`, `indeterminable`). La revisión ya está hecha y no se modifica. La declaración de uso de IA del artículo no incluye la verificación de etiquetas del Anexo 5.

---

## 2. Lo que no cambia

Todo lo demás del Anexo 5 v1.0: conjuntos excluidos (iNaturalist, Mosquito Alert, red iNaturalist), una fotografía por ocurrencia (la primera con licencia admitida), máximo 10 por observador en F2 con orden aleatorio de semilla 42, depuración E1, E2, E5 y E6 con los umbrales de la Fase 3, duplicados MD5, revisión visual de adultos antes de evaluar, medidas, criterios (incluido el mínimo de 30 imágenes por especie en F1 para un análisis no descriptivo), *bootstrap* y salidas.

Si con estos cambios F2 queda con menos de 30 *Ae. albopictus*, sus resultados son solo descriptivos y el resumen y las conclusiones se moderan, como pide la observación 3 del tutor.

---

## 3. Ejecución

`fase7/preparar_gbif.py` y `fase7/evaluar_anexo5.py` verifican la huella SHA-256 del Anexo 5 v1.0 y de esta enmienda. `preparar_gbif.py` se ejecuta de nuevo sobre los metadatos ya descargados (las fotografías ya bajadas se reutilizan); la numeración de las hojas de revisión visual se genera de nuevo y la revisión visual se hace sobre esas hojas.
