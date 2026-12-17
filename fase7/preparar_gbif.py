"""
============================================================
 ANEXO 5 - FUENTES NO VISTAS DE GBIF (F1: iBOL, F2: ciudadanas)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 fase2/protocolo_evaluacion_anexo5.md (seccion 4.1):
   - ocurrencias de GBIF con fotografia, cualquier licencia Creative
     Commons (Enmienda 1), una fotografia por ocurrencia (la primera)
   - F1: International Barcode of Life (iBOL), ambas especies,
     todas las disponibles
   - F2: observaciones humanas de fuentes ciudadanas distintas de
     iNaturalist, Mosquito Alert y de los sitios de la red
     iNaturalist (p. ej., Biodiversity4all); maximo 10 por
     observador (orden aleatorio, semilla 42); sin BugGuide, que en
     GBIF solo publica miniaturas (Enmienda 1)
   - depuracion E1, E2, E5, E6; duplicados MD5 con el conjunto
     depurado v2, I-al, I-ae2, I-alM y entre si
   - revision visual del investigador: numeros de las miniaturas
     que NO muestran un mosquito adulto en no_adultos.txt

 USO (desde ~/Imagenes/tesis)
   1) python -u fase7/preparar_gbif.py --repos ~/Imagenes/TESIS/DATASETS
   2) escribir en fase7/anexo5/gbif/no_adultos.txt los numeros a excluir
   3) python -u fase7/preparar_gbif.py --repos ~/Imagenes/TESIS/DATASETS --aplicar
 El paso 1 se puede repetir: reutiliza los metadatos y las fotos ya bajadas.
============================================================
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fase3"))
from preparar_inat_mitigacion import (medir, leer_csv, escribir_csv, fuente,  # noqa: E402
                                      RES_MIN, RANGO_MIN, LAPLACIANO_MIN)

ANEXO5_SHA = "94a32d4dc1c1288ac188faf2874679526bc3a0fb81de7d6b562dc66090c5c360"
ENMIENDA1_SHA = "1469bbf8805510d7ae058e0b6059183288e7b495450bc3670eae437b2bfb2903"
BUGGUIDE = re.compile(r"bugguide", re.I)      # Enmienda 1, E2: GBIF solo publica miniaturas
API = "https://api.gbif.org/v1"
UA = "PUCE-Esmeraldas-tesis-clasificacion-Aedes/1.0 (uso academico)"
SEMILLA = 42
LICENCIAS = ["CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0"]
IBOL = "040c5662-da76-4782-a48e-cdea1892d14c"
EXCLUIR = {"50c9509d-22c7-4a22-a47d-8c48425ef4a7": "iNaturalist", "1fef1ead-3d02-495e-8ff1-6aeb01123408": "Mosquito Alert"}
RED_INAT = re.compile(r"inaturalist|research-grade observations|biodiversity4all|naturalista", re.I)
ESPECIES = {"Aedes aegypti": "aedes_aegypti", "Aedes albopictus": "aedes_albopictus"}
MAX_POR_OBSERVADOR = 10
PAUSA = 0.5
COLS, FILAS, CELDA = 8, 6, 220
CACHE_LADO = 512


def get(ruta, **params):
    url = f"{API}/{ruta}" + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
    for intento in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"      (GBIF no respondio: {type(e).__name__}; reintento {intento + 1}/4)", flush=True)
            time.sleep(5 * (intento + 1))
    sys.exit("ERROR: GBIF no responde; vuelva a intentarlo mas tarde (lo descargado se conserva)")


def licencia_ok(lic):
    """Enmienda 1, E1: cualquier licencia Creative Commons (CC0, BY, BY-NC, BY-SA, BY-NC-SA, BY-ND, BY-NC-ND)."""
    l = (lic or "").lower()
    if not l:
        return False
    return ("creativecommons.org/licenses/by" in l or "creativecommons.org/publicdomain/zero" in l
            or l.startswith("cc0") or l.startswith("cc_by") or l.startswith("cc-by") or l.startswith("cc by"))


def ocurrencias(cache, taxon, **filtros):
    if cache.exists():
        return json.load(open(cache, encoding="utf-8"))
    res, off = [], 0
    while True:
        r = get("occurrence/search", taxonKey=taxon, mediaType="StillImage", license=LICENCIAS,
                limit=300, offset=off, **filtros)
        res += r["results"]
        off += len(r["results"])
        print(f"    {off} / {r['count']} ocurrencias", flush=True)
        if r.get("endOfRecords") or not r["results"]:
            break
        time.sleep(PAUSA)
    json.dump(res, open(cache, "w", encoding="utf-8"))
    return res


def foto(o):
    for m in o.get("media") or []:
        if m.get("type") == "StillImage" and m.get("identifier") and licencia_ok(m.get("license") or o.get("license")):
            return m
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", required=True)
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo5.md")
    ap.add_argument("--enmienda", default="fase2/protocolo_evaluacion_anexo5_enmienda1.md")
    ap.add_argument("--salida", default="fase7/anexo5/gbif")
    ap.add_argument("--aplicar", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    sha = hashlib.sha256(Path(args.anexo).read_bytes()).hexdigest() if Path(args.anexo).exists() else None
    print("=" * 66)
    print("  ANEXO 5: FUENTES NO VISTAS DE GBIF" + ("  (APLICAR REVISION)" if args.aplicar else ""))
    print("=" * 66)
    print(f"  Anexo 5: {'coincide' if sha == ANEXO5_SHA else 'NO COINCIDE'}")
    sha_e = hashlib.sha256(Path(args.enmienda).read_bytes()).hexdigest() if Path(args.enmienda).exists() else None
    print(f"  Enmienda 1: {'coincide' if sha_e == ENMIENDA1_SHA else 'NO COINCIDE o falta ' + args.enmienda}")
    if sha != ANEXO5_SHA or sha_e != ENMIENDA1_SHA:
        sys.exit(1)
    base = Path(args.repos).expanduser() / "10-GBIF-ANEXO5"
    sal = Path(args.salida)
    sal.mkdir(parents=True, exist_ok=True)

    if args.aplicar:
        from PIL import Image, ImageOps
        Image.MAX_IMAGE_PIXELS = None
        idx = leer_csv(sal / "indice.csv")
        txt = (sal / "no_adultos.txt").read_text(encoding="utf-8") if (sal / "no_adultos.txt").exists() else ""
        malos = {int(x) for x in re.findall(r"\d+", txt)}
        fuera = sorted(n for n in malos if not 1 <= n <= len(idx))
        if fuera:
            sys.exit(f"ERROR: numeros fuera de rango en no_adultos.txt: {fuera}")
        cache = sal / "cache_512"
        final = {"F1": [], "F2": []}
        for r in idx:
            if int(r["n"]) in malos:
                continue
            ruta = base / r["prueba"] / r["especie"] / r["archivo"]
            dst = cache / (Path(r["archivo"]).stem + ".jpg")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(ruta) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((CACHE_LADO, CACHE_LADO), Image.LANCZOS)
                    im.save(dst, quality=95)
            final[r["prueba"]].append({**r, "ruta": str(ruta.resolve())})
        campos = ["n", "prueba", "especie", "archivo", "ocurrencia", "conjunto", "autor", "pais", "lat", "lon",
                  "licencia", "titular", "fecha", "url", "ruta"]
        for p, filas in final.items():
            escribir_csv(sal / f"conjunto_{p}.csv", filas, campos)
            c = Counter(f["especie"] for f in filas)
            print(f"  {p}: {len(filas)} imagenes  (aegypti {c['aedes_aegypti']}, albopictus {c['aedes_albopictus']})")
        print(f"  Revision visual: {len(malos)} excluidas.  Listas: {sal / 'conjunto_F1.csv'}, {sal / 'conjunto_F2.csv'}")
        return

    # ---------- 1. metadatos ----------
    titulos = {}
    def titulo(k):
        if k not in titulos:
            titulos[k] = (get(f"dataset/{k}") or {}).get("title", "?")
            time.sleep(0.2)
        return titulos[k]
    base.mkdir(parents=True, exist_ok=True)
    proc, excl_sel = [], Counter()
    for nombre, esp in ESPECIES.items():
        taxon = get("species/match", name=nombre, strict="true")["usageKey"]
        print(f"\n  {nombre} (taxonKey {taxon})")
        print("   F1 (iBOL):")
        f1 = ocurrencias(base / f"metadatos_F1_{esp}.json", taxon, datasetKey=IBOL)
        print("   F2 (observaciones humanas, por conjunto de datos):")
        cache2 = base / f"metadatos_F2_{esp}.json"
        if cache2.exists():
            f2 = json.load(open(cache2, encoding="utf-8"))
        else:
            fac = get("occurrence/search", taxonKey=taxon, mediaType="StillImage", license=LICENCIAS,
                      basisOfRecord="HUMAN_OBSERVATION", limit=0, facet="datasetKey", facetLimit=200)
            f2 = []
            for c in fac["facets"][0]["counts"] if fac.get("facets") else []:
                dk = c["name"]
                if dk in EXCLUIR:
                    excl_sel[f"F2 {EXCLUIR[dk]}"] += c["count"]
                    continue
                if dk == IBOL or RED_INAT.search(titulo(dk)):
                    excl_sel["F2 iBOL o red iNaturalist"] += c["count"]
                    continue
                print(f"    {titulo(dk)[:60]}: {c['count']}")
                f2 += ocurrencias(base / f"_tmp_{esp}_{dk}.json", taxon, basisOfRecord="HUMAN_OBSERVATION",
                                  datasetKey=dk)
            json.dump(f2, open(cache2, "w", encoding="utf-8"))
        for prueba, lista in (("F1", f1), ("F2", f2)):
            ok = []
            for o in lista:
                dk = o.get("datasetKey", "")
                if prueba == "F2" and dk in EXCLUIR:
                    excl_sel[f"F2 {EXCLUIR[dk]}"] += 1
                    continue
                if prueba == "F2" and (dk == IBOL or RED_INAT.search(titulo(dk))):
                    excl_sel["F2 iBOL o red iNaturalist"] += 1
                    continue
                if prueba == "F2" and BUGGUIDE.search(titulo(dk)):
                    excl_sel["F2 BugGuide (solo miniaturas; Enmienda 1)"] += 1
                    continue
                m = foto(o)
                if not m:
                    excl_sel["sin foto con licencia valida"] += 1
                    continue
                ok.append((o, m))
            if prueba == "F2":                      # maximo 10 por observador, en orden aleatorio
                ok.sort(key=lambda x: x[0]["key"])
                random.Random(SEMILLA).shuffle(ok)
                cuenta, tmp = Counter(), []
                for o, m in ok:
                    a = (o.get("recordedBy") or "").strip().lower() or f"anon_{o['key']}"
                    if cuenta[a] >= MAX_POR_OBSERVADOR:
                        excl_sel["F2 tope por observador"] += 1
                        continue
                    cuenta[a] += 1
                    tmp.append((o, m))
                ok = tmp
            for o, m in ok:
                proc.append({"prueba": prueba, "especie": esp, "archivo": f"gbif_{o['key']}.jpg",
                             "ocurrencia": o["key"], "conjunto": titulo(o.get("datasetKey", "")),
                             "autor": (o.get("recordedBy") or "").strip(), "pais": o.get("countryCode", ""),
                             "lat": o.get("decimalLatitude", ""), "lon": o.get("decimalLongitude", ""),
                             "licencia": m.get("license") or o.get("license", ""), "titular": m.get("rightsHolder", ""),
                             "fecha": (o.get("eventDate") or "")[:10], "url": m["identifier"]})
    print(f"\n  Seleccionadas: " + ", ".join(f"{k}: {v}" for k, v in
          sorted(Counter(f"{p['prueba']} {p['especie'][6:]}" for p in proc).items())))
    for k, v in excl_sel.items():
        print(f"    no elegibles - {k}: {v}")

    # ---------- 2. descarga ----------
    nuevas, fallos = 0, []
    for k, p in enumerate(proc, 1):
        dst = base / p["prueba"] / p["especie"] / p["archivo"]
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(p["url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                dst.write_bytes(r.read())
            nuevas += 1
        except Exception as e:
            fallos.append((p["archivo"], type(e).__name__))
        if k % 50 == 0:
            print(f"    {k}/{len(proc)} fotos", flush=True)
        time.sleep(PAUSA)
    escribir_csv(sal / "procedencia.csv", proc, list(proc[0]))
    print(f"  Descargadas ahora: {nuevas}   fallos: {len(fallos)}")

    # ---------- 3. depuracion ----------
    md5_prev = {}
    p_v2 = Path("fase3/depuracion_v2/metricas_depuracion.csv")
    if p_v2.exists():
        md5_prev.update({r["md5"]: "conjunto depurado v2" for r in leer_csv(p_v2) if r.get("md5")})
    else:
        print(f"  AVISO: no se encontro {p_v2}")
    for etiqueta, lista in (("I-al", "fase6/tutor/inat_albopictus/conjunto_I-al.csv"),
                            ("I-ae2", "fase6/anexo3/inat_aegypti/conjunto_I-ae2.csv"),
                            ("I-alM", "fase7/mitigacion/inat_albopictus/conjunto_I-alM.csv")):
        if Path(lista).exists():
            for r in leer_csv(lista):
                if Path(r["ruta"]).exists():
                    md5_prev[hashlib.md5(Path(r["ruta"]).read_bytes()).hexdigest()] = etiqueta
        else:
            print(f"  AVISO: no se encontro {lista}")
    excl, acept, vistos = [], [], {}
    for p in proc:
        ruta = base / p["prueba"] / p["especie"] / p["archivo"]
        b = {"prueba": p["prueba"], "especie": p["especie"], "archivo": p["archivo"]}
        if not ruta.exists():
            excl.append({**b, "motivo": "descarga fallida", "detalle": ""})
            continue
        m = medir(ruta)
        if m["error"]:
            mot, det = "E1", m["error"]
        elif m["ancho"] < RES_MIN or m["alto"] < RES_MIN:
            mot, det = "E2", f"{m['ancho']}x{m['alto']}"
        elif m["md5"] in md5_prev:
            mot, det = f"duplicado MD5 con {md5_prev[m['md5']]}", m["md5"]
        elif m["md5"] in vistos:
            mot, det = "duplicado MD5 dentro de GBIF", f"conservada: {vistos[m['md5']]}"
        elif m["rango"] < RANGO_MIN:
            mot, det = "E5", f"rango {m['rango']}"
        elif m["varianza"] < LAPLACIANO_MIN:
            mot, det = "E6", f"varianza {m['varianza']}"
        else:
            vistos[m["md5"]] = p["archivo"]
            acept.append(p)
            continue
        if m.get("md5"):
            vistos.setdefault(m["md5"], p["archivo"])
        excl.append({**b, "motivo": mot, "detalle": det})
    escribir_csv(sal / "exclusiones.csv", excl, ["prueba", "especie", "archivo", "motivo", "detalle"])
    print(f"  Depuracion: {len(acept)} aceptadas, {len(excl)} excluidas {dict(Counter(e['motivo'] for e in excl))}")

    # ---------- 4. hojas ----------
    from PIL import Image, ImageDraw, ImageOps
    Image.MAX_IMAGE_PIXELS = None
    acept.sort(key=lambda p: (p["prueba"], p["especie"], int(p["ocurrencia"])))
    idx = [{"n": str(k), **p} for k, p in enumerate(acept, 1)]
    escribir_csv(sal / "indice.csv", idx, ["n"] + list(proc[0]))
    (sal / "hojas").mkdir(exist_ok=True)
    for viejo in (sal / "hojas").glob("hoja_*.jpg"):     # la numeracion se genera de nuevo
        viejo.unlink()
    por, f_ = COLS * FILAS, fuente(20)
    for h in range(math.ceil(len(idx) / por)):
        sub = idx[h * por:(h + 1) * por]
        hoja = Image.new("RGB", (COLS * CELDA, math.ceil(len(sub) / COLS) * CELDA), "white")
        d = ImageDraw.Draw(hoja)
        for j, f in enumerate(sub):
            with Image.open(base / f["prueba"] / f["especie"] / f["archivo"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((CELDA - 6, CELDA - 28))
            x, y = (j % COLS) * CELDA, (j // COLS) * CELDA
            hoja.paste(im, (x + 3, y + 26))
            d.rectangle([x + 2, y + 2, x + 64, y + 24], fill=(255, 255, 0))
            d.text((x + 5, y + 2), f["n"], fill=(0, 0, 0), font=f_)
        hoja.save(sal / "hojas" / f"hoja_{h + 1:02d}.jpg", quality=88)
    c = Counter(f"{p['prueba']} {p['especie'][6:]}" for p in acept)
    json.dump({"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo5_sha256": sha,
               "seleccionadas": len(proc), "aceptadas": dict(c), "no_elegibles": dict(excl_sel),
               "exclusiones": dict(Counter(e["motivo"] for e in excl))},
              open(sal / "resumen.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"  Aceptadas por prueba: {dict(sorted(c.items()))}")
    print(f"\n  Hojas para revisar: {sal / 'hojas'} ({math.ceil(len(idx) / por)} hojas, {len(idx)} imagenes)")
    print(f"  Escriba en {sal / 'no_adultos.txt'} los numeros que NO muestren un mosquito adulto")
    print("  y ejecute de nuevo con --aplicar.")


if __name__ == "__main__":
    main()
