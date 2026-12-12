"""
============================================================
 ANEXO 4 - PARTICION CON PLATAFORMAS BALANCEADAS
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Construye la particion del entrenamiento balanceado, segun
 fase2/protocolo_evaluacion_anexo4.md (2.2), a partir de la
 particion de la Fase 3, sin modificarla:

   - Laboratorio, iNaturalist aegypti y Mosquito Alert aegypti:
     sin cambios
   - Mosquito Alert albopictus: submuestra por reportes completos
     (semilla 42) hasta 37 en entrenamiento y 8 en validacion
     (el numero de Mosquito Alert aegypti de cada subconjunto)
   - iNaturalist albopictus: las primeras 744 de I-alM (en su orden
     aleatorio) a entrenamiento y las 160 siguientes a validacion
   - Prueba: las 589 imagenes de la Fase 3, sin cambios

 Prepara tambien la cache de 512 px que usa entrenar.py: enlaces
 duros a fase4/cache_512 para las imagenes que ya estaban y
 miniaturas nuevas para I-alM (mismo procedimiento).

 USO (desde ~/Imagenes/tesis)
   python fase7/construir_particion_balanceada.py
 Despues:
   python -u fase4/entrenar.py --modo definitiva --particion fase7/mitigacion/particion \
       --cache fase7/mitigacion/cache_512 --salida fase7/mitigacion/definitivas \
       | tee -a fase7/mitigacion/log_entrenamiento.txt
============================================================
"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ANEXO_SHA = "e067d56966182a9a703b02d46909da7aae7525870d36f158bf01418bb5f7123c"
SEMILLA = 42
N_ENT, N_VAL = 744, 160
CAMPOS = ["especie", "nombre_destino", "origen", "grupo", "subconjunto", "parte"]
PILOTO = ["piloto_entrenamiento.csv", "piloto_gradcam.csv", "piloto_cajas.csv"]
CACHE_LADO = 512


def leer_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def escribir_csv(p, filas, campos):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def ruta_cache(cache, fila):          # igual que fase4/entrenar.py
    return cache / fila["especie"] / (Path(fila["nombre_destino"]).stem + ".jpg")


def submuestra_reportes(filas, objetivo, rnd):
    """Reportes completos en orden aleatorio mientras el total no supere el objetivo."""
    grupos = {}
    for f in filas:
        grupos.setdefault(f["grupo"], []).append(f)
    orden = sorted(grupos)
    rnd.shuffle(orden)
    elegidas = []
    for g in orden:
        if len(elegidas) + len(grupos[g]) <= objetivo:
            elegidas += grupos[g]
        if len(elegidas) == objetivo:
            break
    return elegidas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo4.md")
    ap.add_argument("--particion", default="fase3/particion")
    ap.add_argument("--ialm", default="fase7/mitigacion/inat_albopictus/conjunto_I-alM.csv")
    ap.add_argument("--cache-original", default="fase4/cache_512")
    ap.add_argument("--salida", default="fase7/mitigacion")
    args = ap.parse_args()

    sha = hashlib.sha256(Path(args.anexo).read_bytes()).hexdigest() if Path(args.anexo).exists() else None
    print("=" * 66)
    print("  ANEXO 4: PARTICION CON PLATAFORMAS BALANCEADAS")
    print("=" * 66)
    print(f"  Anexo 4: {'coincide' if sha == ANEXO_SHA else 'NO COINCIDE'}")
    if sha != ANEXO_SHA:
        sys.exit(1)
    part, sal = Path(args.particion), Path(args.salida)
    orig = leer_csv(part / "particion.csv")
    if not Path(args.ialm).exists():
        sys.exit(f"ERROR: falta {args.ialm}: ejecute antes preparar_inat_mitigacion.py con --aplicar")
    ialm = leer_csv(args.ialm)
    ialm.sort(key=lambda r: int(r["orden"]))
    if len(ialm) < N_ENT + N_VAL:
        sys.exit(f"ERROR: I-alM tiene {len(ialm)} imagenes; hacen falta {N_ENT + N_VAL} (anexo 4, 2.1: ampliar)")
    print(f"  Particion original: {len(orig)}   I-alM disponibles: {len(ialm)}")

    rnd = random.Random(SEMILLA)
    nueva, quitadas = [], []
    for sub in ("entrenamiento", "validacion", "prueba"):
        filas = [f for f in orig if f["subconjunto"] == sub]
        if sub == "prueba":
            nueva += filas
            continue
        m_al = [f for f in filas if f["origen"] == "mosquito_alert" and f["especie"] == "aedes_albopictus"]
        m_ae = [f for f in filas if f["origen"] == "mosquito_alert" and f["especie"] == "aedes_aegypti"]
        resto = [f for f in filas if f not in m_al]
        elegidas = submuestra_reportes(m_al, len(m_ae), rnd)
        ids = {id(f) for f in elegidas}
        quitadas += [{**f, "motivo": "submuestra de Mosquito Alert"} for f in m_al if id(f) not in ids]
        nueva += resto + elegidas
        print(f"  {sub}: Mosquito Alert albopictus {len(m_al)} -> {len(elegidas)} "
              f"(objetivo {len(m_ae)}, {len({f['grupo'] for f in elegidas})} reportes)")
    for k, r in enumerate(ialm[:N_ENT + N_VAL]):
        nueva.append({"especie": "aedes_albopictus", "nombre_destino": "mit_" + r["archivo"],
                      "origen": "inaturalist", "grupo": f"inat_mit_{r['observacion']}",
                      "subconjunto": "entrenamiento" if k < N_ENT else "validacion", "parte": "campo",
                      "_ruta": r["ruta"]})

    # comprobaciones
    nombres = Counter((f["especie"], f["nombre_destino"]) for f in nueva)
    if any(c > 1 for c in nombres.values()):
        sys.exit("ERROR: nombres repetidos en la particion balanceada")
    por_grupo = {}
    for f in nueva:
        por_grupo.setdefault((f["especie"], f["grupo"]), set()).add(f["subconjunto"])
    if any(len(v) > 1 for v in por_grupo.values()):
        sys.exit("ERROR: algun grupo quedo repartido entre subconjuntos")
    prueba_o = sorted((f["especie"], f["nombre_destino"]) for f in orig if f["subconjunto"] == "prueba")
    prueba_n = sorted((f["especie"], f["nombre_destino"]) for f in nueva if f["subconjunto"] == "prueba")
    assert prueba_o == prueba_n, "la prueba cambio"

    tabla = Counter((f["subconjunto"], f["especie"], f["origen"]) for f in nueva)
    print(f"\n  {'Subconjunto':<14}{'Especie':<18}{'Dryad':>7}{'Ong':>6}{'iNat':>7}{'MAlert':>8}{'Total':>7}")
    for sub in ("entrenamiento", "validacion", "prueba"):
        for esp in ("aedes_aegypti", "aedes_albopictus"):
            v = [tabla[sub, esp, o] for o in ("dryad", "ong", "inaturalist", "mosquito_alert")]
            print(f"  {sub:<14}{esp:<18}{v[0]:>7}{v[1]:>6}{v[2]:>7}{v[3]:>8}{sum(v):>7}")

    # salida: particion
    dp = sal / "particion"
    dp.mkdir(parents=True, exist_ok=True)
    escribir_csv(dp / "particion.csv", nueva, CAMPOS)
    for p in PILOTO:                                      # entrenar.py los lee al iniciar
        if (part / p).exists():
            shutil.copy2(part / p, dp / p)
    escribir_csv(sal / "albopictus_mosquito_alert_retirados.csv", quitadas, CAMPOS + ["motivo"])

    # cache
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = None
    c_orig, c_new = Path(args.cache_original), sal / "cache_512"
    enlaces, copias, nuevas, faltan = 0, 0, 0, []
    for f in nueva:
        dst = ruta_cache(c_new, f)
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if "_ruta" in f:
            with Image.open(f["_ruta"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((CACHE_LADO, CACHE_LADO), Image.LANCZOS)
                im.save(dst, quality=95)
            nuevas += 1
            continue
        src = ruta_cache(c_orig, f)
        if not src.exists():
            faltan.append(f["nombre_destino"])
            continue
        try:
            os.link(src, dst)
            enlaces += 1
        except OSError:
            shutil.copy2(src, dst)
            copias += 1
    print(f"\n  Cache {c_new}: {enlaces} enlaces, {copias} copias, {nuevas} miniaturas nuevas")
    if faltan:
        print(f"  AVISO: {len(faltan)} imagenes sin cache original (entrenar.py las generara desde --depurado): "
              f"{faltan[:5]}")

    rep = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo4_sha256": sha, "semilla": SEMILLA,
           "totales": dict(Counter(f["subconjunto"] for f in nueva)),
           "tabla": {f"{s}|{e}|{o}": n for (s, e, o), n in sorted(tabla.items())},
           "mosquito_alert_albopictus_retirados": len(quitadas),
           "ialm_usadas": N_ENT + N_VAL, "ialm_disponibles": len(ialm)}
    json.dump(rep, open(sal / "reporte_particion_balanceada.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\n  Particion: {dp / 'particion.csv'}")
    print("  Siguiente paso: python -u fase4/entrenar.py --modo definitiva --particion fase7/mitigacion/particion "
          "--cache fase7/mitigacion/cache_512 --salida fase7/mitigacion/definitivas "
          "| tee -a fase7/mitigacion/log_entrenamiento.txt")


if __name__ == "__main__":
    main()
