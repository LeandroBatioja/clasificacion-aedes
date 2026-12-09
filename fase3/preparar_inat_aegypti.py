"""
============================================================
 ANEXO 3 - AEDES AEGYPTI DE INATURALIST FUERA DE ECUADOR (I-ae2)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Prepara el conjunto I-ae2 (plataforma frente a pais), con los
 criterios fijados en fase2/protocolo_evaluacion_anexo3.md (2),
 depositado en Zenodo antes de descargar:

   - Taxon Aedes aegypti (con subespecies), grado de
     investigacion, licencia CC0 / CC BY / CC BY-NC
   - Fuera de Ecuador; sin ubicacion = excluida
   - Se excluye toda observacion de la procedencia de iNaturalist
     de la Fase 3 (las 1.100 descargadas: entrenamiento,
     validacion y prueba) ANTES de sortear
   - Una foto por observacion; maximo 10 por observador
   - 300 observaciones al azar entre las elegibles (semilla 42)
   - Depuracion E1, E2, E5 y E6 con los umbrales de la Fase 3
   - E7: anotacion comunitaria de estadio no adulto, y revision
     visual del investigador en hojas de miniaturas
   - Duplicados: MD5 igual a una imagen del conjunto depurado v2,
     de I-al (Anexo 2) o de este mismo conjunto
   - Se registra si el observador ya aparece en la Fase 3

 USO (desde ~/Imagenes/tesis)
   1) python fase3/preparar_inat_aegypti.py --repos ~/Imagenes/TESIS/DATASETS
        descarga, depura y genera las hojas de miniaturas
   2) escribir en fase6/anexo3/inat_aegypti/no_adultos.txt los numeros
      de las miniaturas que NO muestran un mosquito adulto (vacio si no hay)
   3) python fase3/preparar_inat_aegypti.py --repos ~/Imagenes/TESIS/DATASETS --aplicar
        escribe la lista final: fase6/anexo3/inat_aegypti/conjunto_I-ae2.csv

 El paso 1 se puede interrumpir y repetir: reutiliza los metadatos
 y no vuelve a descargar las fotos que ya existen.
============================================================
"""

import argparse
import csv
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

ANEXO_SHA = "47c8720161284dfe322e8b84e98d1202ba4b41f05899f71c1e43a0de1299644d"
API = "https://api.inaturalist.org/v1"
UA = "PUCE-Esmeraldas-tesis-clasificacion-Aedes/1.0 (uso academico)"
LICENCIAS = ("cc0", "cc-by", "cc-by-nc")
PAUSA = 1.1
SEMILLA = 42
N_OBS = 300
MAX_POR_USUARIO = 10
# umbrales de la Fase 3 (depurar_conjunto.py, protocolo de criterios v3)
RES_MIN = 100
RANGO_MIN = 40.0
LAPLACIANO_MIN = 10.0
LADO_NORMALIZACION = 512
NO_ADULTO = {4, 5, 6, 7, 8}       # valores del atributo 1 (estadio) que no son adulto
COLS, FILAS, CELDA = 8, 6, 260


# ------------------------------------------------------------
def get_json(ruta, params=None, reintentos=4):
    url = f"{API}/{ruta}" + ("?" + urllib.parse.urlencode(params) if params else "")
    for k in range(reintentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:
            espera = 5 * (k + 1)
            print(f"    aviso: {type(e).__name__} en {ruta}; reintento en {espera} s")
            time.sleep(espera)
    sys.exit(f"ERROR: no se pudo consultar {url}")


def id_taxon(nombre):
    for t in get_json("taxa", {"q": nombre, "rank": "species", "per_page": 10})["results"]:
        if t.get("name", "").lower() == nombre.lower():
            return t["id"]
    sys.exit(f"ERROR: no se encontro el taxon {nombre}")


def id_pais(nombre):
    for p in get_json("places/autocomplete", {"q": nombre, "per_page": 20})["results"]:
        if p.get("name", "").lower() == nombre.lower() and p.get("admin_level") == 0:
            return p["id"]
    sys.exit(f"ERROR: no se encontro el pais {nombre}")


def metadatos(taxon, cache):
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        print(f"  Metadatos en cache: {len(d)} observaciones")
        return d
    datos, ultimo = [], 0
    params = {"taxon_id": taxon, "quality_grade": "research", "photos": "true",
              "photo_license": ",".join(LICENCIAS), "per_page": 200, "order_by": "id", "order": "asc"}
    while True:
        params["id_above"] = ultimo
        res = get_json("observations", params)
        lote = res.get("results", [])
        if not lote:
            break
        datos.extend(lote)
        ultimo = lote[-1]["id"]
        print(f"    {len(datos)} / {res.get('total_results', '?')} observaciones")
        time.sleep(PAUSA)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(datos), encoding="utf-8")
    return datos


def foto_valida(o):
    for f in o.get("photos") or []:
        if (f.get("license_code") or "").lower() in LICENCIAS and f.get("url"):
            return f
    return None


def estadio_no_adulto(o):
    vals = [a.get("controlled_value_id") for a in (o.get("annotations") or [])
            if a.get("controlled_attribute_id") == 1 and (a.get("vote_score") or 0) >= 0]
    return any(v in NO_ADULTO for v in vals)


def medir(ruta):
    """Mismo calculo que depurar_conjunto.py (E1, E2, E5, E6 y MD5)."""
    import cv2
    import numpy as np
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    r = {"ancho": "", "alto": "", "md5": "", "rango": "", "varianza": "", "error": ""}
    try:
        with Image.open(ruta) as im:
            im.load()
            rgb = im.convert("RGB")
    except Exception as e:
        r["error"] = f"E1: {str(e)[:100]}"
        return r
    r["ancho"], r["alto"] = rgb.size
    r["md5"] = hashlib.md5(Path(ruta).read_bytes()).hexdigest()
    img = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if img is None:
        img = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    p1, p99 = np.percentile(gris, [1, 99])
    r["rango"] = round(float(p99 - p1), 2)
    a, b = gris.shape[:2]
    if max(a, b) > LADO_NORMALIZACION:
        f = LADO_NORMALIZACION / max(a, b)
        gris = cv2.resize(gris, (int(b * f), int(a * f)), interpolation=cv2.INTER_AREA)
    r["varianza"] = round(float(cv2.Laplacian(gris, cv2.CV_64F).var()), 3)
    return r


def leer_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def escribir_csv(p, filas, campos):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def fuente(n):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def hojas(filas, fotos, salida):
    from PIL import Image, ImageDraw, ImageOps
    Image.MAX_IMAGE_PIXELS = None
    por = COLS * FILAS
    f_ = fuente(22)
    for h in range(math.ceil(len(filas) / por)):
        sub = filas[h * por:(h + 1) * por]
        hoja = Image.new("RGB", (COLS * CELDA, math.ceil(len(sub) / COLS) * CELDA), "white")
        d = ImageDraw.Draw(hoja)
        for k, f in enumerate(sub):
            with Image.open(fotos / f["archivo"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((CELDA - 6, CELDA - 30))
            x, y = (k % COLS) * CELDA, (k // COLS) * CELDA
            hoja.paste(im, (x + 3, y + 28))
            d.rectangle([x + 2, y + 2, x + 70, y + 26], fill=(255, 255, 0))
            d.text((x + 5, y + 3), f["n"], fill=(0, 0, 0), font=f_)
        hoja.save(salida / f"hoja_{h + 1:02d}.jpg", quality=88)


# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", required=True, help="carpeta de los repositorios (~/Imagenes/TESIS/DATASETS)")
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo3.md")
    ap.add_argument("--ial", default="fase6/tutor/inat_albopictus/conjunto_I-al.csv")
    ap.add_argument("--metricas-v2", default="fase3/depuracion_v2/metricas_depuracion.csv")
    ap.add_argument("--procedencia-fase3", default="fase3/inaturalist/procedencia_inaturalist.csv")
    ap.add_argument("--salida", default="fase6/anexo3/inat_aegypti")
    ap.add_argument("--aplicar", action="store_true")
    args = ap.parse_args()

    base = Path(args.repos).expanduser() / "8-INATURALIST-AEGYPTI-ANEXO3"
    fotos = base / "aedes_aegypti"
    sal = Path(args.salida)
    sal.mkdir(parents=True, exist_ok=True)

    sha = hashlib.sha256(Path(args.anexo).read_bytes()).hexdigest() if Path(args.anexo).exists() else None
    print("=" * 66)
    print("  ANEXO 3: AEDES AEGYPTI DE INATURALIST FUERA DE ECUADOR (I-ae2)" + ("  (APLICAR REVISION)" if args.aplicar else ""))
    print("=" * 66)
    print(f"  Anexo 3: {'coincide' if sha == ANEXO_SHA else 'NO COINCIDE (revise fase2/protocolo_evaluacion_anexo3.md)'}")
    if sha != ANEXO_SHA:
        sys.exit(1)

    if args.aplicar:
        idx = leer_csv(sal / "indice.csv")
        texto = (sal / "no_adultos.txt").read_text(encoding="utf-8") if (sal / "no_adultos.txt").exists() else ""
        marcados = {int(x) for x in re.findall(r"\d+", texto)}
        malos = [n for n in marcados if n < 1 or n > len(idx)]
        if malos:
            sys.exit(f"ERROR: numeros fuera de rango en no_adultos.txt: {sorted(malos)}")
        excl = leer_csv(sal / "exclusiones.csv")
        excl = [e for e in excl if e["motivo"] != "E7 revision visual"]
        final = []
        for f in idx:
            if int(f["n"]) in marcados:
                excl.append({"archivo": f["archivo"], "observacion": f["observacion"],
                             "motivo": "E7 revision visual", "detalle": "no muestra un mosquito adulto"})
            else:
                final.append({**f, "ruta": str(fotos / f["archivo"])})
        escribir_csv(sal / "exclusiones.csv", excl, ["archivo", "observacion", "motivo", "detalle"])
        escribir_csv(sal / "conjunto_I-ae2.csv", final, ["n", "archivo", "observacion", "foto", "autor",
                                                         "observador_en_fase3", "licencia", "lugar", "fecha", "ruta"])
        res = json.loads((sal / "resumen.json").read_text(encoding="utf-8"))
        res.update({"revision_visual_excluidas": len(marcados), "conjunto_final": len(final),
                    "fecha_aplicacion": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        (sal / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Revision visual: {len(marcados)} excluidas   Conjunto I-ae2 final: {len(final)} imagenes "
              f"({sum(f['observador_en_fase3'] == 'no' for f in final)} de observadores nuevos)")
        print(f"  Lista: {sal / 'conjunto_I-ae2.csv'}")
        return

    # ---------- 1. metadatos y seleccion ----------
    taxon = id_taxon("Aedes aegypti")
    time.sleep(PAUSA)
    pais = id_pais("Ecuador")
    print(f"  Taxon Aedes aegypti: {taxon}   Ecuador: place_id {pais}")
    if not Path(args.procedencia_fase3).exists():
        sys.exit(f"ERROR: no se encontro {args.procedencia_fase3}; sin ella no se puede excluir el entrenamiento")
    proc_f3 = leer_csv(args.procedencia_fase3)
    obs_f3 = {str(r["observacion"]) for r in proc_f3}
    autores_f3 = {r.get("autor", "") for r in proc_f3 if r.get("autor")}
    print(f"  Procedencia de la Fase 3: {len(obs_f3)} observaciones de {len(autores_f3)} observadores (se excluyen)")
    time.sleep(PAUSA)
    obs = metadatos(taxon, base / "metadatos_observaciones.json")

    excl_sel = Counter()
    elegibles = []
    for o in obs:
        nombre = ((o.get("taxon") or {}).get("name") or "")
        lugares = o.get("place_ids") or []
        f = foto_valida(o)
        if o.get("quality_grade") != "research":
            excl_sel["no es grado de investigacion"] += 1
        elif not nombre.startswith("Aedes aegypti"):
            excl_sel["taxon distinto"] += 1
        elif o.get("captive"):
            excl_sel["cautivo o cultivado"] += 1
        elif not lugares:
            excl_sel["sin ubicacion"] += 1
        elif pais in lugares:
            excl_sel["observada en Ecuador"] += 1
        elif str(o["id"]) in obs_f3:
            excl_sel["observacion de la Fase 3 (entrenamiento, validacion o prueba)"] += 1
        elif f is None:
            excl_sel["sin foto con licencia valida"] += 1
        else:
            elegibles.append((o, f))
    rnd = random.Random(SEMILLA)
    rnd.shuffle(elegibles)
    por_usuario, elegidas = Counter(), []
    for o, f in elegibles:
        u = (o.get("user") or {}).get("login", "?")
        if por_usuario[u] >= MAX_POR_USUARIO:
            excl_sel["supera el tope por observador"] += 1
            continue
        if len(elegidas) < N_OBS:
            por_usuario[u] += 1
            elegidas.append((o, f))
    elegidas.sort(key=lambda x: x[0]["id"])
    print(f"  Consultadas: {len(obs)}   elegibles: {len(elegibles)}   seleccionadas: {len(elegidas)} "
          f"de {len(por_usuario)} observadores")
    for m, n in excl_sel.most_common():
        print(f"    no elegibles - {m}: {n}")

    # ---------- 2. descarga ----------
    fotos.mkdir(parents=True, exist_ok=True)
    proc, fallos, nuevas = [], [], 0
    for k, (o, f) in enumerate(elegidas, 1):
        nombre = f"inat_{o['id']}_{f['id']}.jpg"
        url = f["url"].replace("/square.", "/large.")
        coords = (o.get("geojson") or {}).get("coordinates") or ["", ""]
        proc.append({"archivo": nombre, "observacion": o["id"], "foto": f["id"],
                     "uri": o.get("uri", f"https://www.inaturalist.org/observations/{o['id']}"),
                     "autor": (o.get("user") or {}).get("login", ""), "licencia": f.get("license_code", ""),
                     "atribucion": f.get("attribution", ""), "fecha": o.get("observed_on", ""),
                     "lugar": o.get("place_guess", ""), "lat": coords[1], "lon": coords[0], "url_foto": url,
                     "observador_en_fase3": "si" if (o.get("user") or {}).get("login", "") in autores_f3 else "no",
                     "_no_adulto": estadio_no_adulto(o)})
        if (fotos / nombre).exists():
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                (fotos / nombre).write_bytes(r.read())
            nuevas += 1
        except Exception as e:
            fallos.append((nombre, type(e).__name__))
        if k % 50 == 0:
            print(f"    {k}/{len(elegidas)} fotos")
        time.sleep(PAUSA)
    escribir_csv(sal / "procedencia.csv", proc, [c for c in proc[0] if not c.startswith("_")])
    print(f"  Descargadas ahora: {nuevas}   fallos: {len(fallos)}")

    # ---------- 3. depuracion ----------
    md5_v2 = set()
    if Path(args.metricas_v2).exists():
        md5_v2 = {r["md5"] for r in leer_csv(args.metricas_v2) if r.get("md5")}
    else:
        print(f"  AVISO: no se encontro {args.metricas_v2}; no se comprueban duplicados con el conjunto v2")
    md5_ial = set()
    if Path(args.ial).exists():
        for r in leer_csv(args.ial):
            if Path(r["ruta"]).exists():
                md5_ial.add(hashlib.md5(Path(r["ruta"]).read_bytes()).hexdigest())
    else:
        print(f"  AVISO: no se encontro {args.ial}; no se comprueban duplicados con I-al")
    excl, aceptadas, vistos = [], [], {}
    for p in proc:
        ruta = fotos / p["archivo"]
        base_e = {"archivo": p["archivo"], "observacion": p["observacion"]}
        if not ruta.exists():
            excl.append({**base_e, "motivo": "descarga fallida", "detalle": ""})
            continue
        m = medir(ruta)
        if m["error"]:
            motivo, det = "E1", m["error"]
        elif m["ancho"] < RES_MIN or m["alto"] < RES_MIN:
            motivo, det = "E2", f"{m['ancho']}x{m['alto']}"
        elif str(p["observacion"]) in obs_f3:
            motivo, det = "observacion en la Fase 3", ""
        elif m["md5"] in md5_v2:
            motivo, det = "duplicado MD5 con el conjunto depurado v2", m["md5"]
        elif m["md5"] in md5_ial:
            motivo, det = "duplicado MD5 con I-al (Anexo 2)", m["md5"]
        elif m["md5"] in vistos:
            motivo, det = "duplicado MD5 dentro del conjunto", f"conservada: {vistos[m['md5']]}"
        elif p["_no_adulto"]:
            motivo, det = "E7 anotacion", "estadio no adulto anotado por la comunidad"
        elif m["rango"] < RANGO_MIN:
            motivo, det = "E5", f"rango {m['rango']}"
        elif m["varianza"] < LAPLACIANO_MIN:
            motivo, det = "E6", f"varianza {m['varianza']}"
        else:
            vistos[m["md5"]] = p["archivo"]
            aceptadas.append(p)
            continue
        if m.get("md5"):
            vistos.setdefault(m["md5"], p["archivo"])
        excl.append({**base_e, "motivo": motivo, "detalle": det})
    escribir_csv(sal / "exclusiones.csv", excl, ["archivo", "observacion", "motivo", "detalle"])
    c = Counter(e["motivo"] for e in excl)
    print(f"  Depuracion: {len(aceptadas)} aceptadas, {len(excl)} excluidas {dict(c)}")

    # ---------- 4. hojas para la revision visual (E7) ----------
    campos_i = ["archivo", "observacion", "foto", "autor", "observador_en_fase3", "licencia", "lugar", "fecha"]
    idx = [{"n": str(k), **{c: p[c] for c in campos_i}} for k, p in enumerate(aceptadas, 1)]
    escribir_csv(sal / "indice.csv", idx, ["n"] + campos_i)
    (sal / "hojas").mkdir(exist_ok=True)
    hojas(idx, fotos, sal / "hojas")
    if not (sal / "no_adultos.txt").exists():
        (sal / "no_adultos.txt").write_text("", encoding="utf-8")
    (sal / "resumen.json").write_text(json.dumps({
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo3_sha256": sha, "taxon_id": taxon,
        "criterios": {"grado": "research", "licencias": LICENCIAS, "fotos_por_observacion": 1,
                      "max_por_usuario": MAX_POR_USUARIO, "n_observaciones": N_OBS, "semilla": SEMILLA,
                      "pais_excluido": "Ecuador", "excluye_procedencia_fase3": True},
        "consultadas": len(obs), "no_elegibles": dict(excl_sel), "elegibles": len(elegibles),
        "seleccionadas": len(elegidas), "observadores": len(por_usuario), "fallos_descarga": fallos,
        "exclusiones_depuracion": dict(c), "aceptadas_antes_de_revision": len(aceptadas),
        "aceptadas_de_observadores_nuevos": sum(p["observador_en_fase3"] == "no" for p in aceptadas)},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Hojas para revisar: {sal / 'hojas'}/ ({math.ceil(len(idx) / (COLS * FILAS))} hojas, {len(idx)} imagenes)")
    print(f"  Escriba en {sal / 'no_adultos.txt'} los numeros que NO muestren un mosquito adulto")
    print("  y ejecute de nuevo con --aplicar.")


if __name__ == "__main__":
    main()
