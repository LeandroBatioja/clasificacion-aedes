# Protocolo de evaluación — Anexo 4: mitigación del atajo por plataforma

**Proyecto:** Comparación de arquitecturas de aprendizaje profundo para la clasificación de mosquitos vectores del dengue
**Autor:** Leandro Steven Batioja Mena — PUCE Esmeraldas
**Versión:** 1.0 — 2026-12-10
**Ubicación:** `fase2/protocolo_evaluacion_anexo4.md`
**Complementa a:** `protocolo_evaluacion.md` v1.0 (SHA-256 `0a88a99c…cb31`), `protocolo_evaluacion_anexo_fase6.md` v1.0 (`e1695322…ebfe`), `protocolo_evaluacion_anexo2.md` v1.0 (`c1c81e94…bed5`, Zenodo doi:10.5281/zenodo.24766141) y `protocolo_evaluacion_anexo3.md` v1.0 (`47c87201…644d`, Zenodo doi:10.5281/zenodo.24991890), que no se modifican

---

## 0. Estatus y registro

Este anexo responde a la observación del tutor del 10/12/2026: reentrenar con las plataformas balanceadas y comprobar si baja la brecha entre plataformas. Fija los datos, el entrenamiento, las medidas y los criterios **antes de descargar los datos nuevos y antes de entrenar ningún modelo**.

**Registro con fecha.** El anexo se deposita en Zenodo antes de ejecutar. El identificador del depósito y la huella SHA-256 se anotan en la bitácora.

**Estatus de los resultados.** Es un experimento adicional. No sustituye a los modelos de la Fase 5 ni cambia los resultados de la Fase 6 y de los Anexos 2 y 3. Responde a si el atajo puede reducirse cambiando la composición del entrenamiento.

---

## 1. Motivo

En la parte de campo del entrenamiento, la plataforma predice la especie: iNaturalist aporta 744 *Ae. aegypti* y ningún *Ae. albopictus*; Mosquito Alert, 37 y 780. Los Anexos 2 y 3 mostraron que las cuatro arquitecturas aprendieron ese atajo: clasifican como *Ae. aegypti* entre el 60 % y el 70 % de los *Ae. albopictus* de iNaturalist, y la brecha de sensibilidad en *Ae. albopictus* entre Mosquito Alert y iNaturalist va de 0,41 a 0,45.

Si el atajo se debe a esa composición, un entrenamiento en el que cada plataforma aporte la misma cantidad de cada especie debería reducir la brecha.

**Disponibilidad.** El repositorio de Mosquito Alert usado en la Fase 3 contiene 73 fotografías de *Ae. aegypti*; tras la depuración y la regla del reporte verificable quedan 53, y todas están ya en el conjunto (37 en entrenamiento, 8 en validación y 8 en prueba). No hay más *Ae. aegypti* de Mosquito Alert disponibles. Por eso el equilibrio de Mosquito Alert se consigue reduciendo *Ae. albopictus* al número de *Ae. aegypti*, y el de iNaturalist añadiendo *Ae. albopictus* nuevos.

---

## 2. Datos

### 2.1 *Ae. albopictus* nuevos de iNaturalist (I-alM)

Mismos criterios que I-al (Anexo 2, A.2), con exclusiones adicionales para que las pruebas de los Anexos 2 y 3 sigan siendo independientes del nuevo entrenamiento:

| Criterio | Valor |
|---|---|
| Taxón | *Aedes albopictus*, con sus subespecies |
| Calidad | Grado de investigación |
| Licencia de la foto | CC0, CC BY o CC BY-NC |
| País | Fuera de Ecuador; se excluyen las observaciones sin ubicación |
| **Exclusiones previas al sorteo** | Toda observación de I-al (Anexo 2); toda observación de un observador presente en I-al o en I-ae2 (Anexo 3) |
| Fotos por observación | Una (la primera con licencia válida) |
| Máximo por observador | 10 dentro de I-alM |
| Tamaño | 1.100 observaciones en orden aleatorio (semilla 42) |
| Depuración | E1, E2, E5 y E6 con los umbrales de la Fase 3; duplicados MD5 con el conjunto depurado v2, I-al, I-ae2 o el propio I-alM |
| Estadio (E7) | Se excluyen las observaciones con anotación comunitaria de estadio no adulto; el investigador revisa las demás en hojas de miniaturas, con el mismo criterio que en I-al e I-ae2, **antes de entrenar** |

**Ampliación.** Si tras la revisión quedan menos de 904 imágenes, se añaden bloques de 200 observaciones siguiendo el mismo orden aleatorio, con la misma depuración y revisión, hasta alcanzar 904 o agotar las elegibles.

### 2.2 Partición balanceada

Se parte de la partición de la Fase 3 (`fase3/particion/particion.csv`, semilla 42):

| Componente | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| Laboratorio (Dryad y Ong y Ahmad), ambas especies | Sin cambios | Sin cambios | Sin cambios |
| iNaturalist, *Ae. aegypti* | Sin cambios (744) | Sin cambios (160) | Sin cambios (160) |
| Mosquito Alert, *Ae. aegypti* | Sin cambios (37) | Sin cambios (8) | Sin cambios (8) |
| Mosquito Alert, *Ae. albopictus* | **Submuestra de 37** | **Submuestra de 8** | Sin cambios (167) |
| iNaturalist, *Ae. albopictus* | **744 de I-alM** | **160 de I-alM** | — (ninguno) |

- **Submuestra de Mosquito Alert.** Reportes completos (columna `grupo`) en orden aleatorio (semilla 42), añadidos mientras el total no supere 37 (entrenamiento) u 8 (validación). Si el total queda por debajo por el tamaño de un reporte, se informa el número exacto.
- **I-alM.** Las imágenes aceptadas, en el orden aleatorio de la sección 2.1: las primeras 744 van a entrenamiento y las 160 siguientes a validación. Una imagen por observación, de modo que ninguna observación se reparte.
- **Prueba.** Las 589 imágenes de la Fase 3, sin cambios, para comparar con los modelos originales sobre las mismas imágenes.

Resultado esperado: entrenamiento con 1.368 *Ae. aegypti* y 1.370 *Ae. albopictus* (mismo tamaño que el original); en la parte de campo, cada plataforma con la misma cantidad de cada especie (iNaturalist 744/744, Mosquito Alert 37/37).

### 2.3 Entrenamiento

Idéntico a las corridas definitivas de la Fase 5 (`fase4/entrenar.py --modo definitiva`):

- Misma configuración por arquitectura (`fase5/busqueda/configuracion_seleccionada.json`), sin nueva búsqueda de hiperparámetros.
- Mismo ajuste fino parcial, aumento de datos, optimizador, máximo de 15 épocas y detención tras 5 sin mejora.
- Checkpoint de mayor macro F1 en la validación balanceada.
- Cuatro arquitecturas × cinco semillas (42 a 46). Corrida mediana: la de macro F1 de validación mediano, como en la Fase 5.

---

## 3. Medidas

Grupos de evaluación (los mismos que en los Anexos 2 y 3):

| Grupo | Imágenes | Origen |
|---|---|---|
| M-al | 167 | *Ae. albopictus* de Mosquito Alert de la prueba |
| M-ae | 8 | *Ae. aegypti* de Mosquito Alert de la prueba |
| I-ae | 160 | *Ae. aegypti* de iNaturalist de la prueba |
| Control | 254 | Laboratorio (Dryad y Ong y Ahmad) de la prueba |
| I-al | 286 | *Ae. albopictus* de iNaturalist fuera de Ecuador (Anexo 2) |
| I-ae2 | 238 | *Ae. aegypti* de iNaturalist fuera de Ecuador (Anexo 3) |

Para cada arquitectura se comparan el modelo balanceado (B) y el original (O) de la Fase 5, sobre las mismas imágenes:

1. **Brecha de plataforma:** Δ_plat = sens(M-al) − sens(I-al), la misma medida del Anexo 2.
2. **Reducción de la brecha:** R = Δ_plat(O) − Δ_plat(B).
3. **Cambio en iNaturalist:** ΔI = sens_B(I-al) − sens_O(I-al).
4. **Subconjunto iNaturalist independiente (I-ae2 + I-al):** macro F1, exactitud balanceada y tasa de predicción de *Ae. aegypti* en cada especie, en B y en O.
5. **Costo:** diferencia B − O en el macro F1 de la prueba completa (589) y del control (254).
6. **Métricas por plataforma** de B y de O: macro F1 del control; sensibilidad en M-al, M-ae, I-ae, I-al e I-ae2.

**Intervalos.** IC del 95 % por *bootstrap* de percentiles, 2.000 réplicas, semilla 42. Las comparaciones B − O son **pareadas**: en cada réplica se usan las mismas imágenes para ambos modelos. En la prueba se remuestrean los grupos de la partición, estratificados por especie y repositorio; en I-al e I-ae2, imágenes. Δ_plat combina una réplica de la prueba y una de I-al.

Se informan la corrida mediana (análisis principal) y la media ± DE de las cinco corridas (descriptivo).

---

## 4. Criterios de decisión (por arquitectura, corrida mediana)

| Resultado | Interpretación registrada de antemano |
|---|---|
| R ≥ 0,10 con IC que excluye 0, ΔI > 0 con IC que excluye 0, **y** el macro F1 del subconjunto iNaturalist independiente sube (B − O > 0 con IC que excluye 0) | **Mitigación efectiva:** la brecha baja porque mejora el reconocimiento de *Ae. albopictus* en iNaturalist sin trasladar el error a *Ae. aegypti* |
| R ≥ 0,10 con IC que excluye 0 y ΔI > 0 con IC que excluye 0, sin mejora del macro F1 del subconjunto iNaturalist independiente | **Sesgo desplazado:** la brecha en *Ae. albopictus* baja, pero el modelo no distingue mejor las especies en iNaturalist (el error pasa a *Ae. aegypti*) |
| R ≥ 0,10 con IC que excluye 0, sin ΔI positivo con IC que excluya 0 | **Brecha reducida sin mejora en iNaturalist:** la brecha baja sobre todo porque empeora Mosquito Alert |
| Cualquier otro caso | **Sin evidencia de mitigación** |

**Atajo residual.** Se mantiene el criterio del Anexo 3: el atajo persiste si la tasa de predicción de *Ae. aegypti* supera 0,50 tanto en I-ae2 como en I-al.

**Costo.** Se declara costo en rendimiento si el macro F1 de la prueba completa o del control baja 0,05 o más con un IC que excluye 0.

---

## 5. Límites declarados de antemano

- Mosquito Alert queda representado en el entrenamiento por solo 37 imágenes de cada especie; es una consecuencia de que no hay más *Ae. aegypti* disponibles en esa plataforma.
- I-alM procede de la misma población que I-al (iNaturalist fuera de Ecuador); las exclusiones de la sección 2.1 evitan compartir observaciones u observadores, pero no la época ni el estilo general de la plataforma.
- Se prueba un único esquema de balance.
- No se aplica la verificación morfológica de la Entrada 007 a I-alM, igual que en I-al e I-ae2.

---

## 6. Salidas

| Script | Salida |
|---|---|
| `fase3/preparar_inat_mitigacion.py` | `fase7/mitigacion/inat_albopictus/`: `procedencia.csv`, `exclusiones.csv`, `indice.csv`, `hojas/`, `no_adultos.txt`, `conjunto_I-alM.csv`, `resumen.json` |
| `fase7/construir_particion_balanceada.py` | `fase7/mitigacion/particion/` (`particion.csv` y archivos del piloto), `fase7/mitigacion/cache_512/` y `reporte_particion_balanceada.json` |
| `fase4/entrenar.py --modo definitiva` | `fase7/mitigacion/definitivas/` (20 corridas y `resumen_definitivas.json`) |
| `fase7/evaluar_mitigacion.py` | `fase7/mitigacion/`: `predicciones/`, `mitigacion.json`, `log_mitigacion.txt`, con la huella SHA-256 de este anexo |
