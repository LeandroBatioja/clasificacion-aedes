"""
============================================================
 CONSULTA DE DISPONIBILIDAD EN GBIF (previa al Anexo 5)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Solo CUENTA, sin descargar fotos ni correr modelos, cuantas
 ocurrencias con fotografia de Ae. aegypti y Ae. albopictus hay en
 GBIF en conjuntos de datos que NO sean iNaturalist ni Mosquito
 Alert (las dos plataformas que los modelos ya vieron). Sirve para
 decidir si la prueba con una fuente no vista (observacion 3 del
 tutor, 16/12/2026) entra en el Anexo 5.

 USO (desde ~/Imagenes/tesis)
   python -u fase7/consultar_gbif.py | tee fase7/consulta_gbif.txt
============================================================
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.gbif.org/v1"
ESPECIES = ["Aedes aegypti", "Aedes albopictus"]
LICENCIAS = ["CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0"]
EXCLUIR = {"50c9509d-22c7-4a22-a47d-8c48425ef4a7": "iNaturalist Research-grade Observations",
           "1fef1ead-3d02-495e-8ff1-6aeb01123408": "Mosquito Alert"}


def get(ruta, **params):
    url = f"{API}/{ruta}" + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
    req = urllib.request.Request(url, headers={"User-Agent": "tesis-aedes-PUCE (consulta de disponibilidad)"})
    for intento in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"      (GBIF no respondio: {type(e).__name__}; reintento {intento + 1}/3)", flush=True)
            time.sleep(5)
    return None


def main():
    sys.stdout.reconfigure(line_buffering=True)
    print("=" * 66)
    print("  GBIF: FOTOGRAFIAS DE AEDES FUERA DE INATURALIST Y MOSQUITO ALERT")
    print("=" * 66)
    titulos, salida = dict(EXCLUIR), {}
    for nombre in ESPECIES:
        m = get("species/match", name=nombre, strict="true")
        clave = m.get("usageKey")
        print(f"\n  {nombre}: taxonKey {clave}")
        base = dict(taxonKey=clave, mediaType="StillImage", limit=0)
        total = get("occurrence/search", **base)["count"]
        lic = get("occurrence/search", **base, license=LICENCIAS, facet="datasetKey", facetLimit=40)
        filas = [(f["name"], f["count"]) for f in lic["facets"][0]["counts"]] if lic.get("facets") else []
        print(f"  Con foto (todas las licencias): {total}   con licencia CC0/BY/BY-NC: {lic['count']}")
        otros = []
        for clave_d, n in filas:
            if clave_d not in titulos:
                d = get(f"dataset/{clave_d}")
                titulos[clave_d] = (d or {}).get("title", "?")
                time.sleep(0.3)
            t = titulos[clave_d]
            excluido = clave_d in EXCLUIR or "inaturalist" in t.lower() or "mosquito alert" in t.lower()
            if not excluido:
                otros.append({"datasetKey": clave_d, "titulo": t, "n": n})
            print(f"    {'(ya vista) ' if excluido else '           '}{n:>7}  {t[:70]}  [{clave_d}]")
        # paises de los conjuntos no vistos
        paises = {}
        for o in otros[:5]:
            p = get("occurrence/search", **base, license=LICENCIAS, datasetKey=o["datasetKey"], facet="country", facetLimit=8)
            paises[o["titulo"]] = [(f["name"], f["count"]) for f in p["facets"][0]["counts"]] if p and p.get("facets") else []
            time.sleep(0.3)
        n_otros = sum(o["n"] for o in otros)
        print(f"  Total en fuentes NO vistas (licencia CC): {n_otros}")
        for t, ps in paises.items():
            print(f"    paises en {t[:45]}: " + ", ".join(f"{c} {n}" for c, n in ps))
        salida[nombre] = {"taxonKey": clave, "con_foto": total, "con_licencia_cc": lic["count"],
                          "fuentes_no_vistas": otros, "total_no_vistas": n_otros, "paises": paises}
    Path("fase7").mkdir(exist_ok=True)
    json.dump(salida, open("fase7/consulta_gbif.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n  Resumen: fase7/consulta_gbif.json")


if __name__ == "__main__":
    main()
