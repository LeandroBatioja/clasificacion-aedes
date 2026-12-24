# Protocolo de evaluación — Anexo 6: segundo revisor de etiquetas, cotas por etiqueta y capacidad discriminativa

**Proyecto:** Comparación de arquitecturas de aprendizaje profundo para la clasificación de mosquitos vectores del dengue
**Autor:** Leandro Steven Batioja Mena — PUCE Esmeraldas
**Versión:** 1.0 — 2026-12-22
**Ubicación:** `fase2/protocolo_evaluacion_anexo6.md`
**Complementa a:** `protocolo_evaluacion.md` v1.0 (SHA-256 `0a88a99c…cb31`), `protocolo_evaluacion_anexo_fase6.md` v1.0 (`e1695322…ebfe`), Anexos 2 a 4 (doi:10.5281/zenodo.24766141, 10.5281/zenodo.24991890 y 10.5281/zenodo.25078342) y Anexo 5 v1.0 con su Enmienda 1 (`94a32d4d…c360` y `1469bbf8…2903`; doi:10.5281/zenodo.25314189 y 10.5281/zenodo.25315946), que no se modifican

---

## 0. Estatus y registro

Este anexo responde a las observaciones del tutor del 22/12/2026. Se redacta **antes de que el segundo revisor reciba las imágenes y antes de calcular cualquiera de las medidas nuevas**. Se deposita en Zenodo antes de ejecutar; el identificador y la huella SHA-256 se anotan en la bitácora.

**Lo que se conoce al redactarlo** (Anexo 5, `fase7/anexo5/anexo5.json`, 17/12/2026):

- Revisión ciega del autor (R1), sin propuesta de IA, de 60 *Ae. albopictus* (I-al) y 60 *Ae. aegypti* (I-ae2) de iNaturalist: I-al 33 confirmadas, 21 discrepantes y 6 indeterminables; I-ae2 36 confirmadas, 17 discrepantes y 7 indeterminables. El criterio registrado (diferencia de sensibilidad entre solo confirmadas y las 60 menor de 0,05) no se cumple en 4 de las 16 comparaciones.
- Sensibilidades y predicciones de los modelos O y B en I-al, I-ae2, iBOL (F1) y fuentes ciudadanas (F2), y sus intervalos.

**Lo que no se conoce:** las decisiones del segundo revisor (R2), y la AUC ROC y las tasas de predicción por conjunto que define la sección 3. Las predicciones de los modelos O sobre I-al e I-ae2 se guardaron sin probabilidades, por lo que se vuelven a calcular (sección 3.1).

No se entrena ningún modelo. Se usan los 20 modelos originales de la Fase 5 (O) y los 20 balanceados del Anexo 4 (B). Ningún resultado ya registrado se modifica.

---

## 1. Motivo

Observaciones del tutor del 22/12/2026:

1. Las discrepancias de la revisión del autor (35 y 28 %) indican que esa revisión no es fiable con fotografías de campo o que las etiquetas de iNaturalist tienen mucho ruido; en el segundo caso, el ruido también estaría en los *Ae. aegypti* de iNaturalist del entrenamiento y sería una explicación alternativa del hallazgo. Se pide una segunda revisión a ciegas con un acuerdo medido por kappa y un análisis de sensibilidad del peor y el mejor caso de etiquetas.
2. En las fuentes ciudadanas (F2) solo hay *Ae. albopictus*: el aumento de su sensibilidad en el modelo B puede deberse solo a que B predice más *Ae. albopictus*. Se pide la AUC ROC y la tasa de predicción de *Ae. aegypti* en iBOL y en el subconjunto independiente de iNaturalist (524 imágenes), para O y B.

---

## 2. Segunda revisión de etiquetas (R2)

### 2.1 Revisor y material

- **Revisor:** el tutor de la investigación, coautor del artículo, que no es especialista en identificación de mosquitos. Se declara así en el artículo.
- **Material:** las mismas 120 imágenes del Anexo 5 (`fase7/anexo5/verificacion/imagenes/V001.jpg` a `V120.jpg`, 1.024 píxeles, sin metadatos), las hojas de miniaturas de esa carpeta, la guía del Apéndice A y una hoja vacía `revision_R2.csv` (columnas `codigo`, `decision`, `nota`). El paquete lo genera `fase7/preparar_revisor2.py`.
- **A ciegas:** el revisor no recibe la etiqueta de iNaturalist (`clave.csv`), ni las decisiones del autor (`revision.csv`), ni las predicciones de los modelos, ni el resultado del Anexo 5 por imagen. Autor y revisor no comentan imágenes concretas hasta que R2 entregue su hoja. Desde la entrega, `revision_R2.csv` no se modifica.
- **Categorías:** las del Anexo 5 — `aegypti`, `albopictus` e `indeterminable` —, con la guía del Apéndice A.

### 2.2 Medidas

Para cada imagen *i* se tienen la etiqueta de iNaturalist L, la decisión del autor R1 (Anexo 5) y la de R2.

1. **Acuerdo entre revisores.** Kappa de Cohen sobre las 120 imágenes con las tres categorías, y sobre las imágenes que ambos consideran determinables (dos categorías); porcentaje de acuerdo. IC del 95 % por *bootstrap* de imágenes (2.000 réplicas, semilla 42).
2. **Acuerdo de cada revisor con la etiqueta.** En cada grupo (I-al, I-ae2) y para R1 y R2: confirmadas, discrepantes e indeterminables, y la proporción de discrepantes sobre las determinables.
3. **Confirmadas por ambos.** Imágenes con R1 = R2 = L. Sensibilidad de los modelos O y B (corrida mediana) en I-al y en I-ae2 solo con ellas, con IC por *bootstrap* de observadores (2.000 réplicas, semilla 42), y diferencia con la sensibilidad en las 60. Se informa también con las confirmadas solo por R2.
4. **Cotas por etiqueta (peor y mejor caso).** En cada grupo de 60, las imágenes no confirmadas por ambos forman el conjunto incierto U. La sensibilidad verdadera del modelo en la especie de la etiqueta está entre dos cotas:
   - **cota inferior:** se suponen bien etiquetadas solo las imágenes de U en que el modelo falló (las de U que acertó se suponen de la otra especie);
   - **cota superior:** se suponen bien etiquetadas solo las imágenes de U en que el modelo acertó.
   
   Es decir, sens ∈ [aC / (nC + fU), (aC + aU) / (nC + aU)], donde nC y aC son las confirmadas por ambos y los aciertos entre ellas, y aU y fU los aciertos y fallos en U. Se calcula para O y B en I-al e I-ae2.

### 2.3 Criterios

- **Fiabilidad de la revisión.** κ (tres categorías) ≥ 0,61: acuerdo sustancial; 0,41–0,60: moderado; < 0,41: la revisión de etiquetas con fotografías de campo no se considera fiable, y las conclusiones sobre etiquetas se apoyan solo en las cotas. Las bandas son descriptivas (Landis y Koch); ninguna convierte la revisión en una validación entomológica.
- **Atajo frente a etiquetas, por arquitectura (modelos O, I-al).** Si la cota superior de la sensibilidad en *Ae. albopictus* es menor de 0,5, el atajo de esa arquitectura no se explica por errores de etiqueta de la muestra ni en el peor caso. Si la alcanza o la supera, los errores de etiqueta no se pueden descartar como explicación y así se informa.
- **Criterio del Anexo 5.** La diferencia entre la sensibilidad con las confirmadas por ambos y la de las 60 se compara con el umbral registrado de 0,05 y se informa si se cumple.

---

## 3. Capacidad discriminativa y corrimiento hacia *Ae. albopictus* (M)

### 3.1 Datos y predicciones

- **iBOL (F1):** 364 imágenes (119 *Ae. aegypti*, 245 *Ae. albopictus*), con las probabilidades ya guardadas para O y B (`fase7/anexo5/predicciones/`).
- **Subconjunto independiente de iNaturalist:** 524 imágenes (238 *Ae. aegypti* de I-ae2 y 286 *Ae. albopictus* de I-al). Para B se usan las probabilidades guardadas (`fase7/mitigacion/predicciones/`). Para O se vuelven a predecir los 20 modelos sobre las mismas imágenes de caché; la clase predicha debe coincidir con la guardada en las 524 imágenes de cada modelo, y cualquier diferencia se informa.
- **F2:** solo tiene *Ae. albopictus* (los 9 *Ae. aegypti* son descriptivos), por lo que en F2 no se calcula AUC; se informa solo su tasa de predicción de *Ae. aegypti*.

### 3.2 Medidas (O y B, corrida mediana; media ± DE de las cinco corridas)

1. **AUC ROC** con la probabilidad de *Ae. albopictus* como puntuación y *Ae. albopictus* como clase positiva (implementación de scikit-learn), y diferencia ΔAUC = AUC_B − AUC_O.
2. **Tasa de predicción de *Ae. aegypti*** en todo el conjunto y por especie, junto a la proporción real de *Ae. aegypti* del conjunto (iBOL 0,327; subconjunto independiente 0,454).
3. **IC del 95 %:** en iBOL, *bootstrap* de imágenes estratificado por especie; en el subconjunto independiente, *bootstrap* de observadores estratificado por especie; diferencias B − O pareadas (mismas réplicas). 2.000 réplicas, semilla 42.

### 3.3 Criterios

- **Mejora de la discriminación:** ΔAUC ≥ 0,05 con IC que excluye el cero.
- **Mejora por corrimiento:** si no se cumple lo anterior y la tasa de predicción de *Ae. aegypti* de B es menor que la de O con IC de la diferencia que excluye el cero, la mejora de la sensibilidad en *Ae. albopictus* se atribuye a un corrimiento hacia *Ae. albopictus* y no a una mejor discriminación.
- **Ambos:** si se cumplen las dos condiciones, se informa que B discrimina mejor y además predice más *Ae. albopictus*.
- En el artículo, la mejora en F2 se describe según este veredicto en iBOL y en el subconjunto independiente.

---

## 4. Ejecución y salidas

- `fase7/preparar_revisor2.py` → `fase7/anexo6/revisor2/` (`imagenes/`, `hojas/`, `guia_revisor2.pdf`, `revision_R2.csv` vacía) y `fase7/anexo6/paquete_revisor2.zip`. Verifica la huella de este anexo y que el paquete no contenga `clave.csv` ni `revision.csv`.
- `fase7/evaluar_anexo6.py` → `fase7/anexo6/` (`anexo6.json`, `log_anexo6.txt`, `predicciones_O_inat/`). La parte M puede ejecutarse antes de recibir R2 (`--solo-M`); la parte R2 exige `fase7/anexo6/revision_R2.csv` completa.
- Ambos scripts verifican la huella SHA-256 de este anexo.

---

## Apéndice A. Guía para el segundo revisor

**Tarea.** Para cada imagen, de V001 a V120, decidir si el mosquito es *Aedes aegypti*, *Aedes albopictus* o si no se puede determinar, mirando el **escudo** (la parte dorsal del tórax, entre la cabeza y las alas), según las claves de Rueda (2004).

**Categorías.**

- `aegypti`: el escudo muestra un dibujo en forma de **lira**: dos líneas plateadas curvas a los lados y, entre ellas, dos líneas finas paralelas en el centro.
- `albopictus`: el escudo muestra **una sola franja blanca recta** en la línea media, sin líneas curvas laterales.
- `indeterminable`: el escudo no se ve (foto de lado, desde abajo o de otra parte del cuerpo), está desenfocado o dañado, o las escamas se han caído, de modo que no se puede ver el dibujo; también si la imagen no muestra un mosquito adulto.

**Reglas.**

1. Decidir solo por el escudo. Las patas y el abdomen de ambas especies tienen anillos blancos, por lo que no sirven para separarlas.
2. Ante la duda entre dos categorías, elegir `indeterminable`.
3. No buscar las imágenes en internet ni consultar a otras personas; no hay límite de tiempo.
4. Anotar en `revision_R2.csv` una sola palabra en `decision` (`aegypti`, `albopictus` o `indeterminable`), en minúsculas y sin tildes; `nota` es opcional.
5. Al terminar, entregar el archivo sin volver a modificarlo.

**Referencia.** Rueda, L. M. (2004). Pictorial keys for the identification of mosquitoes (Diptera: Culicidae) associated with dengue virus transmission. *Zootaxa*, 589, 1–60.
