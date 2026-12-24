# Clasificación de *Aedes aegypti* y *Aedes albopictus* con aprendizaje profundo

Comparación de EfficientNet-B0, MobileNetV3-Large, ResNet50 y ViT-S/16 para clasificar los dos vectores del dengue a
partir de imágenes de repositorios públicos, con un conjunto construido para reducir que el tipo de fotografía delate
la especie y con pruebas registradas de antemano para comprobar si lo consiguió.

**Autor:** Leandro Steven Batioja Mena — Pontificia Universidad Católica del Ecuador, Sede Esmeraldas (2026–2027)

## Resultados principales

| Arquitectura | Macro F1 en prueba (corrida mediana) | Macro F1 en 5 corridas | ms por imagen (CPU) |
|---|---|---|---|
| EfficientNet-B0 | 0,825 | 0,824 ± 0,028 | 17,6 |
| MobileNetV3-Large | 0,808 | 0,813 ± 0,010 | 12,5 |
| ResNet50 | 0,815 | 0,819 ± 0,009 | 50,4 |
| ViT-S/16 | 0,854 | 0,855 ± 0,005 | 43,7 |

Evaluación sobre 589 imágenes de prueba, un subconjunto de control (Dryad y Ong y Ahmad, 254 imágenes) y un conjunto
de validación contextual de Ecuador. El detalle está en `bitacora_experimentos.md` (Entradas 012 a 015) y en `fase6/`.

## Pruebas adicionales (Anexo 2): atajo por plataforma

Tras la revisión del tutor se registraron en Zenodo (doi:10.5281/zenodo.24766141), antes de ejecutarlas, tres pruebas adicionales:
*albopictus* de iNaturalist de fuera de Ecuador (plataforma en la que el conjunto solo tenía *aegypti*), oclusión y
enmascarado con las cajas de Grad-CAM.

| Arquitectura | Sens. *albopictus* iNaturalist fuera de Ecuador | Δ plataforma (IC 95 %) | Macro F1 en iNaturalist | Picos de oclusión fuera del mosquito | Exactitud balanceada solo con el fondo (IC 95 %) |
|---|---|---|---|---|---|
| EfficientNet-B0 | 0,297 | 0,445 [0,343; 0,549] | 0,475 | 18,6 % | 0,582 [0,442; 0,723] |
| MobileNetV3-Large | 0,374 | 0,410 [0,312; 0,505] | 0,515 | 24,4 % | 0,747 [0,609; 0,883] |
| ResNet50 | 0,402 | 0,454 [0,360; 0,549] | 0,520 | 23,3 % | 0,727 [0,614; 0,841] |
| ViT-S/16 | 0,374 | 0,440 [0,338; 0,539] | 0,536 | 9,3 % | 0,634 [0,518; 0,750] |

**Resultado:** las cuatro arquitecturas presentan atajo por plataforma: clasifican como *aegypti* la mayoría de los
*albopictus* de iNaturalist, aunque reconocen bien a los *albopictus* de Mosquito Alert y a los *aegypti* de iNaturalist.
La oclusión muestra que los modelos sí miran al espécimen (ViT-S/16 es el que mejor lo localiza). La prueba de solo
fondo sugiere, de forma exploratoria, que MobileNetV3-Large, ResNet50 y ViT-S/16 usan también el fondo, pero debe leerse
con cautela: el rectángulo que reemplaza al mosquito conserva el tamaño de la caja, que puede servir de pista. Con ello se
retira la conclusión de la Fase 6 de que ninguna arquitectura depende del tipo de fotografía. Detalle en la Entrada 018
de la bitácora y en `fase6/tutor/`.

## Anexo 3: plataforma frente a país

Las imágenes de Ecuador proceden de iNaturalist, así que su resultado mezcla plataforma y país. Para separarlos se
registró en Zenodo (doi:10.5281/zenodo.24991890), antes de descargar y ejecutar, una prueba con 300 observaciones nuevas de *aegypti*
de iNaturalist tomadas fuera de Ecuador, excluyendo antes del sorteo las 1.100 observaciones ya incluidas en el conjunto;
tras la depuración y la revisión visual quedaron 238 (I-ae2), ajenas al entrenamiento.

| Arquitectura | Sens. *aegypti* nuevos (238) | Sens. *aegypti* Ecuador (71) | Δ país (IC 95 %) | Δ descarga (IC 95 %) | *albopictus* iNaturalist clasificados como *aegypti* | Macro F1 iNaturalist independiente (524) |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0,836 | 0,648 | +0,188 [-0,04; +0,35] | -0,030 [-0,10; +0,05] | 0,703 | 0,519 |
| MobileNetV3-Large | 0,849 | 0,775 | +0,074 [-0,07; +0,35] | -0,080 [-0,17; +0,00] | 0,626 | 0,576 |
| ResNet50 | 0,840 | 0,817 | +0,023 [-0,11; +0,32] | -0,109 [-0,19; -0,03] | 0,598 | 0,590 |
| ViT-S/16 | 0,824 | 0,803 | +0,021 [-0,12; +0,31] | +0,008 [-0,07; +0,08] | 0,626 | 0,566 |

**Resultado:** sin ventaja de la prueba por compartir descarga con el entrenamiento. En el subconjunto de iNaturalist
ajeno al entrenamiento (I-ae2 + *albopictus*), las cuatro arquitecturas clasifican como *aegypti* más de la mitad de las
fotografías de ambas especies: el atajo por plataforma se confirma con datos independientes. La comparación con Ecuador
(Δ país) no es concluyente: con solo 19 observaciones, los IC incluyen el cero pero llegan hasta +0,35, por lo que se
trata como limitación; validar con fotografías de campo propias tomadas en Esmeraldas queda como trabajo futuro.
Detalle en la Entrada 022 de la bitácora y en `fase6/anexo3/`.

## Anexo 4: mitigación con plataformas balanceadas

Para comprobar si el atajo depende de la composición del entrenamiento, se registró en Zenodo (doi:10.5281/zenodo.25078342), antes de
descargar y entrenar, un reentrenamiento con las plataformas balanceadas: se añadieron 904 *albopictus* nuevos de
iNaturalist (744 a entrenamiento y 160 a validación, sin observaciones ni observadores de las pruebas anteriores) y los
*albopictus* de Mosquito Alert se redujeron a 37 y 8, el número de *aegypti* de esa plataforma (no hay más). El
entrenamiento conserva su tamaño (1.368 / 1.370), la prueba no cambia y se repiten las cinco semillas.

| Arquitectura | Reducción de la brecha R (IC 95 %) | Sens. *albopictus* iNaturalist (286) | Macro F1 iNaturalist independiente (524) | Macro F1 prueba (589) | Macro F1 control (254) | Criterio |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0,455 [0,32; 0,59] | 0,297 → 0,549 | 0,519 → 0,648 | 0,825 → 0,733 | 0,902 → 0,842 | Mitigación efectiva |
| MobileNetV3-Large | 0,426 [0,31; 0,54] | 0,374 → 0,717 | 0,576 → 0,614 | 0,808 → 0,696 | 0,850 → 0,824 | Sesgo desplazado |
| ResNet50 | 0,588 [0,48; 0,70] | 0,402 → 0,678 | 0,590 → 0,696 | 0,815 → 0,715 | 0,842 → 0,861 | Mitigación efectiva |
| ViT-S/16 | 0,519 [0,41; 0,63] | 0,374 → 0,696 | 0,566 → 0,697 | 0,854 → 0,762 | 0,898 → 0,901 | Mitigación efectiva |

**Resultado:** la brecha de plataforma desaparece en las cuatro arquitecturas y ninguna cumple ya el criterio de atajo.
El macro F1 en las fotografías de iNaturalist ajenas al entrenamiento sube a 0,61–0,70 (mitigación efectiva en
EfficientNet-B0, ResNet50 y ViT-S/16; en MobileNetV3-Large el error se desplaza hacia *aegypti*). El costo es una caída
de 0,09 a 0,11 en el macro F1 de la prueba interna, concentrada en la parte de campo (Mosquito Alert queda con solo 37
fotografías por especie), sin cambio significativo en el control de laboratorio. Detalle en la Entrada 024 de la
bitácora y en `fase7/mitigacion/`.

## Anexo 5: etiquetas, fuente y fuentes no vistas

Para responder a la revisión del tutor del 16/12/2026 se registró en Zenodo (doi:10.5281/zenodo.25314189), antes de ejecutar, un
quinto anexo; su Enmienda 1 (doi:10.5281/zenodo.25315946), depositada antes de la revisión visual y de pasar ningún modelo por las
imágenes nuevas, admite cualquier licencia Creative Commons (las imágenes solo se evalúan) y excluye BugGuide, que en
GBIF solo publica miniaturas. No se entrena ningún modelo: se comparan los originales (O) y los balanceados (B).

- **Etiquetas:** revisión ciega del autor de 60 *albopictus* y 60 *aegypti* de iNaturalist mezclados.
- **Fuente frente a geografía:** *albopictus* de iNaturalist de Europa frente al resto.
- **Fuentes que ningún modelo vio (GBIF):** iBOL (ejemplares de colección identificados por ADN, ambas especies) y
  fuentes ciudadanas distintas de iNaturalist y Mosquito Alert (Observation.org y otras; *albopictus*).
- **Bootstrap por observador** de las medidas con fotografías de iNaturalist (análisis de sensibilidad).

| Arquitectura | Sens. *albopictus* iNaturalist, solo etiquetas confirmadas (33), O | Sens. *albopictus* iNaturalist Europa / resto, O | Macro F1 iBOL (119 + 245), O → B | Sens. *albopictus* fuentes ciudadanas no vistas (359), O → B |
|---|---|---|---|---|
| EfficientNet-B0 | 0,42 | 0,39 / 0,26 | 0,36 → 0,51 | 0,41 → 0,62 (Δ 0,20 [0,13; 0,28]) |
| MobileNetV3-Large | 0,39 | 0,36 / 0,38 | 0,36 → 0,69 | 0,48 → 0,75 (Δ 0,28 [0,21; 0,34]) |
| ResNet50 | 0,45 | 0,42 / 0,40 | 0,28 → 0,45 | 0,46 → 0,70 (Δ 0,24 [0,16; 0,32]) |
| ViT-S/16 | 0,36 | 0,40 / 0,36 | 0,39 → 0,51 | 0,47 → 0,76 (Δ 0,30 [0,23; 0,35]) |

**Resultado:** con solo las etiquetas confirmadas, los modelos originales siguen clasificando como *aegypti* la mayoría
de los *albopictus* de iNaturalist, también los de Europa: el atajo es por fuente, no por geografía. En las fuentes
ciudadanas no vistas, casi todas europeas, los modelos originales también llaman *aegypti* a más de la mitad de los
*albopictus*, y el modelo balanceado mejora en las cuatro arquitecturas (ΔF2 ≥ 0,20 con IC que excluye 0); en iBOL el
macro F1 también sube, pero sigue siendo bajo y parte de la mejora es un desplazamiento hacia *albopictus*. Con IC por
observador no cambia ningún veredicto de los Anexos 2, 3 y 4. Las discrepancias de la revisión de etiquetas (35 % y
28 %) se declaran como limitación. Detalle en la Entrada 026 de la bitácora y en `fase7/anexo5/`.

## Anexo 6: segundo revisor de etiquetas y capacidad discriminativa

Para responder a la revisión del tutor del 22/12/2026 se registró en Zenodo (doi:10.5281/zenodo.25551445), antes de entregar las
imágenes al segundo revisor y de calcular ninguna medida nueva, un sexto anexo sin entrenamiento:

- **R2, segundo revisor:** revisión ciega e independiente de las mismas 120 imágenes del Anexo 5 (códigos V001–V120,
  con la guía del Apéndice A), kappa de Cohen entre revisores y análisis de peor y mejor caso de la sensibilidad.
  El segundo revisor es coautor y no es entomólogo.
- **M, capacidad discriminativa:** AUC ROC y tasa de predicción de *aegypti* de los modelos originales (O) y
  balanceados (B) en los conjuntos independientes con ambas especies (iBOL y las 524 fotografías de iNaturalist).

| Arquitectura | AUC ROC iBOL (364), O → B | AUC ROC iNaturalist independiente (524), O → B | Tasa de predicción de *aegypti* en iNaturalist independiente, O → B | Sens. *albopictus* iNaturalist, confirmadas por ambos revisores (26), O | Cotas de peor y mejor caso, O |
|---|---|---|---|---|---|
| EfficientNet-B0 | 0,491 → 0,568 | 0,679 → 0,746 | 0,763 → 0,595 | 0,346 | 0,19–0,56 |
| MobileNetV3-Large | 0,623 → 0,713 | 0,663 → 0,695 | 0,727 → 0,387 | 0,385 | 0,20–0,57 |
| ResNet50 | 0,641 → 0,492 | 0,667 → 0,761 | 0,708 → 0,502 | 0,423 | 0,26–0,66 |
| ViT-S/16 | 0,585 → 0,724 | 0,717 → 0,771 | 0,716 → 0,485 | 0,269 | 0,16–0,54 |

**Resultado:** el acuerdo entre los dos revisores fue bajo (kappa 0,29 en tres categorías), así que la revisión de
etiquetas con fotografías de campo no se considera fiable y, por el criterio registrado, los errores de etiqueta no se
pueden descartar como explicación del bajo reconocimiento (la cota superior supera 0,5 en las cuatro arquitecturas).
El segundo revisor encontró pocas discrepancias con iNaturalist (5 y 10 %). El reentrenamiento balanceado bajó la tasa
de predicción de *aegypti* en ambos conjuntos independientes y la AUC ROC mejoró en tres de las cuatro arquitecturas en
cada uno, pero siguió siendo modesta. Detalle en las Entradas 029 y 030 de la bitácora y en `fase7/anexo6/`.

## Contenido

| Carpeta | Contenido |
|---|---|
| `fase2/` | Entorno (`requirements.txt`), ficha técnica, criterios de depuración y protocolos de evaluación |
| `fase3/` | Construcción del conjunto: consolidación, depuración, agrupación por espécimen, verificación de etiquetas, partición y cajas de Grad-CAM. Incluye la procedencia de cada imagen y la partición (`fase3/particion/particion.csv`) |
| `fase4/` | `entrenar.py` (piloto, curva de aprendizaje, búsqueda y corridas definitivas) y resultados del piloto |
| `fase5/` | Búsqueda de hiperparámetros y resumen de las 20 corridas definitivas |
| `fase6/` | `evaluar.py` y resultados de la evaluación: métricas, pruebas estadísticas, Grad-CAM, conjunto ecuatoriano, eficiencia y figuras |
| `fase6/tutor/` | `evaluar_tutor.py` y resultados del Anexo 2: prueba de plataforma, oclusión y enmascarado; lista de *albopictus* de iNaturalist (`inat_albopictus/conjunto_I-al.csv`) con autor y licencia |
| `fase6/anexo3/` | `evaluar_anexo3.py` y resultados del Anexo 3: plataforma frente a país; lista de *aegypti* nuevos de iNaturalist (`inat_aegypti/conjunto_I-ae2.csv`) con autor y licencia |
| `fase7/` | `construir_particion_balanceada.py`, `evaluar_mitigacion.py` y resultados del Anexo 4 (`mitigacion/`): partición balanceada, resumen de las 20 corridas, predicciones y `mitigacion.json`; lista de *albopictus* nuevos de iNaturalist (`mitigacion/inat_albopictus/conjunto_I-alM.csv`) con autor y licencia; scripts y resultados del Anexo 5 (`anexo5/`): revisión ciega de etiquetas (`verificacion/`), listas de GBIF con autor, licencia y exclusiones (`gbif/`), predicciones de los 40 modelos y `anexo5.json` |
| `fase7/anexo6/` | `preparar_revisor2.py`, `evaluar_anexo6.py` y resultados del Anexo 6: revisión ciega del segundo revisor (`revision_R2.csv`), predicciones con probabilidades de los modelos originales sobre las 524 fotografías de iNaturalist (`predicciones_O_inat/`), `anexo6.json` y logs |
| `bitacora_experimentos.md` | Registro cronológico de todas las decisiones, incidencias y resultados |

## Protocolos registrados antes de evaluar

| Documento | SHA-256 |
|---|---|
| `fase2/protocolo_evaluacion.md` (v1.0, antes de la partición) | `0a88a99c6235d9f68432fd908e25f3cb3c7ee927954e7cfda98f98618376cb31` |
| `fase2/protocolo_evaluacion_anexo_fase6.md` (v1.0, antes de evaluar) | `e1695322fcc6b7868fb6f00145b4eb2d19fb8c2f48d443151569ac394709ebfe` |
| `fase2/protocolo_evaluacion_anexo2.md` (v1.0, depositado en Zenodo, doi:10.5281/zenodo.24766141, antes de las pruebas adicionales) | `c1c81e9496b7b6659161845525001abd9e10fa82480e13a2037fd5471bac1ed5` |
| `fase2/protocolo_evaluacion_anexo3.md` (v1.0, depositado en Zenodo, doi:10.5281/zenodo.24991890, antes de descargar y ejecutar) | `47c8720161284dfe322e8b84e98d1202ba4b41f05899f71c1e43a0de1299644d` |
| `fase2/protocolo_evaluacion_anexo4.md` (v1.0, depositado en Zenodo, doi:10.5281/zenodo.25078342, antes de descargar y entrenar) | `e067d56966182a9a703b02d46909da7aae7525870d36f158bf01418bb5f7123c` |
| `fase2/protocolo_evaluacion_anexo5.md` (v1.0, depositado en Zenodo, doi:10.5281/zenodo.25314189, antes de ejecutar) | `94a32d4dc1c1288ac188faf2874679526bc3a0fb81de7d6b562dc66090c5c360` |
| `fase2/protocolo_evaluacion_anexo5_enmienda1.md` (v1.0, doi:10.5281/zenodo.25315946, antes de la revisión visual y de evaluar) | `1469bbf8805510d7ae058e0b6059183288e7b495450bc3670eae437b2bfb2903` |
| `fase2/protocolo_evaluacion_anexo6.md` (v1.0, depositado en Zenodo, doi:10.5281/zenodo.25551445, antes de la segunda revisión y de evaluar) | `02b88f03cc94f3185ed4730cd5be635591709e0e7d623df6258a94968c58ea0e` |

Comprobación: `sha256sum fase2/protocolo_evaluacion*.md`

Los Anexos 2 a 6 y la Enmienda 1 tienen fecha verificable en Zenodo. Los dos documentos anteriores no se depositaron en un registro público:
la huella SHA-256 prueba que no cambiaron, pero no la fecha en que se escribieron (limitación declarada en la bitácora).

## Qué no incluye este repositorio

- **Imágenes.** No se redistribuyen. `fase3/particion/particion.csv` y los archivos de procedencia identifican cada
  imagen por su repositorio de origen, su identificador y su licencia, de modo que pueden obtenerse de las fuentes:
  Dryad (Nolte et al., doi:10.5061/dryad.b8gtht7mx), Ong y Ahmad (doi:10.1038/s41597-022-01541-w), Mosquito Alert
  (EMBL-EBI BioImage Archive, S-BIAD249) e iNaturalist.
- **Modelos entrenados.** Los *checkpoints* de las corridas medianas de los modelos originales y de los balanceados
  (ocho archivos, con `SHA256SUMS.txt`) se adjuntan a la versión v1.0.0 en *Releases*.
- **Bibliografía en PDF**, por derechos de autor.
- **Relación foto–reporte de Mosquito Alert** (`fase3/agrupacion/mosquito_alert_photos_clean.csv`), usada para agrupar
  las fotografías por reporte. Es un archivo público del servidor de Mosquito Alert, descargado el 23/10/2026; el
  resultado de la agrupación sí se incluye (`fase3/agrupacion/especimenes.csv`).

## Reproducción

Entorno: Python 3.11.13, PyTorch 2.4.1 (CPU), timm 1.0.9, scikit-learn 1.5.2, grad-cam 1.5.4.

```bash
python3.11 -m venv fase2/.venv && source fase2/.venv/bin/activate
pip install -r fase2/requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Orden de ejecución (detalle y parámetros en la bitácora):

1. `fase3/consolidar_conjunto.py` → `fase3/analizar_nitidez.py` → `fase3/depurar_conjunto.py`
2. `fase3/descargar_inaturalist.py` y `fase3/agrupar_especimenes.py`
3. `fase3/verificacion_morfologica.py` → `fase3/corregir_verificacion.py` → `fase3/revisar_estadio_inat.py`
4. `fase3/particion_conjunto.py` y `fase3/anotar_cajas.py`
5. `fase4/entrenar.py --modo piloto`, `--modo curva`, `--modo busqueda` y `--modo definitiva`
6. `fase6/evaluar.py`
7. `fase3/preparar_inat_albopictus.py` (descarga y depuración de los *albopictus* de iNaturalist) → `fase6/evaluar_tutor.py`
8. `fase3/preparar_inat_aegypti.py` (descarga y depuración de los *aegypti* nuevos de iNaturalist; `--aplicar` tras la
   revisión visual) → `fase6/evaluar_anexo3.py`
9. `fase3/preparar_inat_mitigacion.py` (y `--aplicar`) → `fase7/construir_particion_balanceada.py` →
   `fase4/entrenar.py --modo definitiva --particion fase7/mitigacion/particion --cache fase7/mitigacion/cache_512
   --salida fase7/mitigacion/definitivas` → `fase7/evaluar_mitigacion.py`
10. `fase7/consultar_gbif.py` (solo conteos) → `fase7/preparar_verificacion.py` → `fase7/preparar_gbif.py`
   (y `--aplicar` tras la revisión visual) → `fase7/evaluar_anexo5.py`
11. `fase7/evaluar_anexo6.py --solo-M` → `fase7/preparar_revisor2.py` (paquete para el segundo revisor) →
   `fase7/evaluar_anexo6.py` (con `fase7/anexo6/revision_R2.csv`)

Todas las selecciones aleatorias usan la semilla 42; las corridas definitivas, las semillas 42 a 46.

## Cómo citar

Cada versión del repositorio se archiva en Zenodo, que le asigna un DOI; los metadatos de la cita están en
`CITATION.cff` (en GitHub, botón *Cite this repository*).

## Licencia

Código bajo licencia MIT (`LICENSE`). Las imágenes conservan la licencia de su repositorio de origen.
