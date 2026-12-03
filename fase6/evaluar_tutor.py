"""
============================================================
 ANEXO 2 - ANALISIS SOLICITADOS POR EL TUTOR (02/12/2026)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Aplica fase2/protocolo_evaluacion_anexo2.md v1.0 (SHA-256 c1c81e94...,
 Zenodo doi:10.5281/zenodo.24766141), sin cambios:

   A. Prueba de plataforma con Ae. albopictus de iNaturalist (I-al)
   B. Atribucion por oclusion, comun a las cuatro arquitecturas
   C. Prueba de solo mosquito y solo fondo

 Modelos: corrida mediana de cada arquitectura (Fase 5), sin
 reentrenar; en A tambien las cinco corridas (estabilidad).
 Reutiliza el preprocesamiento de fase4/entrenar.py y las metricas
 y el bootstrap de fase6/evaluar.py.

 REQUISITO: haber preparado I-al con fase3/preparar_inat_albopictus.py
 (incluido el paso --aplicar).

 USO (desde ~/Imagenes/tesis)
   python fase6/evaluar_tutor.py --solo-verificar
   nohup python -u fase6/evaluar_tutor.py > fase6/tutor/log_tutor.txt 2>&1 &
============================================================
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "fase4"))

from evaluar import (NOMBRE, SEMILLAS, CORTO, UMBRAL_EMPATE, UMBRAL_PICOS, MIN_INFORMATIVAS,  # noqa: E402
                     leer_csv, escribir_csv, guardar_json, r4, titulo, resumen_metricas,
                     macro_f1_rapido, ic, replicas_bootstrap, cargar_modelo, transformacion,
                     predecir, resumen_gradcam, laminas_gradcam, jerarquia)

ANEXO2_SHA = "c1c81e9496b7b6659161845525001abd9e10fa82480e13a2037fd5471bac1ed5"
DOI = "10.5281/zenodo.24766141"
UMBRAL_DELTA_PLAT = 0.05
UMBRAL_ATAJO = 0.50
PARCHE, PASO = 32, 16


def sha256(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def sens(y, p, clase):
    m = y == clase
    return float(np.mean(p[m] == clase)) if np.any(m) else float("nan")


def bal_acc(y, p):
    a, b = sens(y, p, 0), sens(y, p, 1)
    return (a + b) / 2 if not (math.isnan(a) or math.isnan(b)) else float("nan")


def reps_imagen_estratificado(y, n_rep, semilla):
    """Bootstrap de imagenes estratificado por especie (cada imagen es un grupo distinto)."""
    rnd = np.random.default_rng(semilla)
    idx = [np.where(y == c)[0] for c in (0, 1)]
    out = []
    for _ in range(n_rep):
        out.append(np.concatenate([g[rnd.integers(0, len(g), len(g))] for g in idx if len(g)]))
    return out


def caja_224(c, TAM):
    W, H = float(c["ancho"]), float(c["alto"])
    return (int(float(c["x0"]) * TAM / W), int(float(c["y0"]) * TAM / H),
            int(math.ceil(float(c["x1"]) * TAM / W)), int(math.ceil(float(c["y1"]) * TAM / H)))


def indicadores_mapa(mapa, caja):
    x0, y0, x1, y1 = caja
    dentro = np.zeros_like(mapa, dtype=bool)
    dentro[y0:y1, x0:x1] = True
    area = dentro.mean()
    if mapa.max() <= 0:
        return None, "", round(float(area), 3), (0, 0)
    py, px = np.unravel_index(np.argmax(mapa), mapa.shape)
    masa = mapa[dentro].sum() / mapa.sum()
    return int(dentro[py, px]), round(float(masa / area), 3) if area > 0 else "", round(float(area), 3), (px, py)


def mapa_oclusion(modelo, x, TAM, lote=64):
    """x: tensor 1x3xTAMxTAM normalizado. Devuelve (mapa de caida de probabilidad, clase predicha)."""
    import torch
    with torch.no_grad():
        p0 = torch.softmax(modelo(x), 1)[0]
        clase = int(p0.argmax())
        pos = [(i, j) for i in range(0, TAM - PARCHE + 1, PASO) for j in range(0, TAM - PARCHE + 1, PASO)]
        caidas = []
        for k in range(0, len(pos), lote):
            bloque = x.repeat(len(pos[k:k + lote]), 1, 1, 1).clone()
            for b, (i, j) in enumerate(pos[k:k + lote]):
                bloque[b, :, i:i + PARCHE, j:j + PARCHE] = 0.0      # valor 0 normalizado = color medio
            pr = torch.softmax(modelo(bloque), 1)[:, clase]
            caidas += (p0[clase] - pr).tolist()
    suma = np.zeros((TAM, TAM))
    cuenta = np.zeros((TAM, TAM))
    for (i, j), c in zip(pos, caidas):
        suma[i:i + PARCHE, j:j + PARCHE] += c
        cuenta[i:i + PARCHE, j:j + PARCHE] += 1
    mapa = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), 0.0)
    return np.clip(mapa, 0, None), clase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", default="fase3/particion")
    ap.add_argument("--depurado", default="fase3/conjunto_depurado_v2")
    ap.add_argument("--cache", default="fase4/cache_512")
    ap.add_argument("--definitivas", default="fase5/definitivas")
    ap.add_argument("--fase6", default="fase6")
    ap.add_argument("--ial", default="fase6/tutor/inat_albopictus/conjunto_I-al.csv")
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo2.md")
    ap.add_argument("--salida", default="fase6/tutor")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--sin-plataforma", action="store_true")
    ap.add_argument("--sin-oclusion", action="store_true")
    ap.add_argument("--sin-enmascarado", action="store_true")
    ap.add_argument("--solo-verificar", action="store_true")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.hilos)
    from PIL import Image, ImageOps
    from entrenar import ARQUITECTURAS, CLASES, CACHE_LADO, TAM, ruta_cache, preparar_cache

    t_ini = time.time()
    sal, f6, dfin, part = Path(args.salida), Path(args.fase6), Path(args.definitivas), Path(args.particion)
    sal.mkdir(parents=True, exist_ok=True)

    titulo("ANEXO 2 - ANALISIS SOLICITADOS POR EL TUTOR")
    sha = sha256(args.anexo)
    print(f"  Anexo 2: {sha} {'(coincide; Zenodo ' + DOI + ')' if sha == ANEXO2_SHA else '(NO COINCIDE)'}")
    particion = leer_csv(part / "particion.csv")
    prueba = [f for f in particion if f["subconjunto"] == "prueba"]
    for f in prueba:
        f["estrato"] = f"{CORTO[f['origen']]}-{CORTO[f['especie']]}"
    resumen = json.load(open(dfin / "resumen_definitivas.json", encoding="utf-8"))
    medianas = {a: int(resumen["estadisticos"][a]["semilla_corrida_mediana"]) for a in ARQUITECTURAS}
    muestra_gc = leer_csv(part / "gradcam_muestra.csv")
    cajas = {(r["especie"], r["nombre_destino"]): r for r in leer_csv(part / "gradcam_cajas.csv")}
    ial = leer_csv(args.ial) if Path(args.ial).exists() else []
    problemas = []
    if sha != ANEXO2_SHA:
        problemas.append("la huella del Anexo 2 no coincide")
    if len(prueba) != 589:
        problemas.append(f"la prueba tiene {len(prueba)} imagenes")
    faltan_pred = [f"{a}/{s}" for a in ARQUITECTURAS for s in SEMILLAS
                   if not (f6 / "predicciones" / a / f"semilla_{s}.csv").exists()]
    if faltan_pred:
        problemas.append(f"faltan predicciones de la Fase 6: {faltan_pred}")
    faltan_ck = [f"{a}/{s}" for a in ARQUITECTURAS for s in SEMILLAS
                 if not (dfin / a / f"semilla_{s}" / "modelo.pt").exists()]
    if faltan_ck:
        problemas.append(f"faltan checkpoints: {faltan_ck}")
    if not args.sin_plataforma:
        if not ial:
            problemas.append(f"no se encontro {args.ial}: ejecute antes preparar_inat_albopictus.py con --aplicar")
        else:
            sin_img = [f["archivo"] for f in ial if not Path(f["ruta"]).exists()]
            if sin_img:
                problemas.append(f"faltan {len(sin_img)} imagenes de I-al, p. ej. {sin_img[:2]}")
    sin_caja = [g["nombre_destino"] for g in muestra_gc if (g["especie"], g["nombre_destino"]) not in cajas]
    if sin_caja:
        problemas.append(f"{len(sin_caja)} imagenes de la muestra sin caja")
    print(f"  Prueba: {len(prueba)}   I-al: {len(ial)}   muestra con cajas: {len(muestra_gc)}")
    print("  Corridas medianas: " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in medianas.items()))
    if problemas:
        print("\n  PROBLEMAS:\n   - " + "\n   - ".join(problemas))
        sys.exit(1)
    if args.solo_verificar:
        print("\n  Verificacion correcta: se puede ejecutar.")
        return

    cache = Path(args.cache)
    preparar_cache(prueba, Path(args.depurado), cache)
    y = np.array([CLASES.index(f["especie"]) for f in prueba])
    est = np.array([f["estrato"] for f in prueba])
    P = {}
    for a in ARQUITECTURAS:
        for s in SEMILLAS:
            filas = {(r["especie"], r["id"]): r for r in leer_csv(f6 / "predicciones" / a / f"semilla_{s}.csv")
                     if r["conjunto"] == "prueba"}
            P[a, s] = np.array([CLASES.index(filas[f["especie"], f["nombre_destino"]]["prediccion"]) for f in prueba])
    efic = json.load(open(f6 / "eficiencia.json", encoding="utf-8")) if (f6 / "eficiencia.json").exists() else {}
    reporte = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo2_sha256": sha, "zenodo": DOI,
               "corrida_mediana": medianas, "replicas": args.replicas, "semilla": args.semilla}

    # =========================================================
    # A. PLATAFORMA
    # =========================================================
    if not args.sin_plataforma:
        titulo("A. PRUEBA DE PLATAFORMA: AE. ALBOPICTUS DE INATURALIST (anexo 2, A)")
        cache_ial = sal / "cache_inat_albopictus_512"
        rutas_ial = []
        for f in ial:
            dst = cache_ial / (Path(f["archivo"]).stem + ".jpg")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(f["ruta"]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((CACHE_LADO, CACHE_LADO), Image.LANCZOS)
                    im.save(dst, quality=95)
            rutas_ial.append(dst)
        PI, PROBI = {}, {}
        for a in ARQUITECTURAS:
            for s in SEMILLAS:
                dp = sal / "predicciones" / a / f"semilla_{s}.csv"
                if dp.exists():
                    fl = {r["archivo"]: r for r in leer_csv(dp)}
                    if all(f["archivo"] in fl for f in ial):
                        PI[a, s] = np.array([CLASES.index(fl[f["archivo"]]["prediccion"]) for f in ial])
                        PROBI[a, s] = [float(fl[f["archivo"]]["prob_albopictus"]) for f in ial]
                        continue
                t0 = time.time()
                modelo, mean, std = cargar_modelo(a, dfin / a / f"semilla_{s}" / "modelo.pt")
                pp, pr = predecir(modelo, rutas_ial, transformacion(mean, std))
                escribir_csv(dp, [{"archivo": f["archivo"], "observacion": f["observacion"], "prediccion": CLASES[k],
                                   "prob_albopictus": round(q, 5)} for f, k, q in zip(ial, pp, pr)])
                PI[a, s], PROBI[a, s] = np.array(pp), pr
                print(f"  {NOMBRE[a]:<18} semilla {s}: sens(I-al) {np.mean(PI[a, s] == 1):.3f} ({time.time() - t0:.0f} s)",
                      flush=True)
                del modelo
        y_ial = np.ones(len(ial), dtype=int)
        reps_t = replicas_bootstrap([(f["especie"], f["grupo"]) for f in prueba], list(est), args.replicas, args.semilla)
        rnd = np.random.default_rng(args.semilla)
        reps_i = [rnd.integers(0, len(ial), len(ial)) for _ in range(args.replicas)]
        mMal, mIae = est == "M-al", est == "I-ae"
        plat = {}
        print(f"\n  {'Arquitectura':<20}{'sens I-al (IC)':>24}{'sens M-al':>11}{'Δ_plataforma (IC)':>28}"
              f"{'sens I-ae':>11}{'F1 iNat (IC)':>24}  Resultado")
        for a in ARQUITECTURAS:
            s0 = medianas[a]
            pt, pi = P[a, s0], PI[a, s0]
            s_ial, s_mal, s_iae = float(np.mean(pi == 1)), sens(y[mMal], pt[mMal], 1), sens(y[mIae], pt[mIae], 0)
            y_in = np.concatenate([y[mIae], y_ial])
            p_in = np.concatenate([pt[mIae], pi])
            f1_in, ba_in = macro_f1_rapido(y_in, p_in), bal_acc(y_in, p_in)
            b_ial, b_d, b_f1 = [], [], []
            for rt, ri in zip(reps_t, reps_i):
                si = float(np.mean(pi[ri] == 1))
                mal = rt[mMal[rt]]
                iae = rt[mIae[rt]]
                b_ial.append(si)
                b_d.append(sens(y[mal], pt[mal], 1) - si)
                b_f1.append(macro_f1_rapido(np.concatenate([y[iae], y_ial[ri]]), np.concatenate([pt[iae], pi[ri]])))
            d = s_mal - s_ial
            lo_d, hi_d = ic(b_d)
            if s_ial < UMBRAL_ATAJO:
                res = "ATAJO POR PLATAFORMA"
            elif d >= UMBRAL_DELTA_PLAT and lo_d > 0:
                res = "SENAL DE DEPENDENCIA DE LA PLATAFORMA"
            else:
                res = "sin evidencia de atajo"
            sens5 = [float(np.mean(PI[a, s] == 1)) for s in SEMILLAS]
            f15 = [macro_f1_rapido(np.concatenate([y[mIae], y_ial]), np.concatenate([P[a, s][mIae], PI[a, s]]))
                   for s in SEMILLAS]
            plat[a] = {"n_ial": len(ial), "sens_ial": r4(s_ial), "ic95_sens_ial": [r4(x) for x in ic(b_ial)],
                       "sens_mal": r4(s_mal), "delta_plataforma": r4(d), "ic95_delta": [r4(lo_d), r4(hi_d)],
                       "sens_iae": r4(s_iae), "macro_f1_inat": r4(f1_in), "ic95_macro_f1_inat": [r4(x) for x in ic(b_f1)],
                       "exactitud_balanceada_inat": r4(ba_in), "resultado": res,
                       "cinco_corridas": {"sens_ial": {"valores": [r4(v) for v in sens5], "media": r4(np.mean(sens5)),
                                                       "de": r4(np.std(sens5, ddof=1))},
                                          "macro_f1_inat": {"valores": [r4(v) for v in f15], "media": r4(np.mean(f15)),
                                                            "de": r4(np.std(f15, ddof=1))}}}
            lo_i, hi_i = plat[a]["ic95_sens_ial"]
            lo_f, hi_f = plat[a]["ic95_macro_f1_inat"]
            print(f"  {NOMBRE[a]:<20}{s_ial:>8.3f} [{lo_i:.3f}-{hi_i:.3f}]{s_mal:>11.3f}"
                  f"{d:>+10.3f} [{lo_d:+.3f}, {hi_d:+.3f}]{s_iae:>11.3f}{f1_in:>9.3f} [{lo_f:.3f}-{hi_f:.3f}]  {res}")
        datos = {a: {"macro_f1": plat[a]["macro_f1_inat"], "sens_aegypti": plat[a]["sens_iae"],
                     "de_macro_f1": plat[a]["cinco_corridas"]["macro_f1_inat"]["de"],
                     "ms_inferencia": efic.get(a, {}).get("ms_por_imagen_lote1_mediana"),
                     "tamano_mb": efic.get(a, {}).get("tamano_checkpoint_mb")} for a in ARQUITECTURAS}
        jer = jerarquia(datos)
        print("\n  Jerarquia de seleccion sobre el subconjunto iNaturalist (I-ae + I-al):")
        for t in jer["traza"]:
            print(f"    {t}")
        print(f"    -> {NOMBRE.get(jer['seleccionada'], 'empate sin resolver')}")
        guardar_json(sal / "plataforma.json", {"criterio": {"atajo": f"sens(I-al) < {UMBRAL_ATAJO}",
                                                            "senal": f"Δ_plataforma ≥ {UMBRAL_DELTA_PLAT} e IC sin 0"},
                                               "por_arquitectura": plat, "jerarquia_inat": {"datos": datos, **jer}})
        escribir_csv(sal / "plataforma_casos.csv",
                     [{"archivo": f["archivo"], "observacion": f["observacion"], "lugar": f.get("lugar", ""),
                       **{NOMBRE[a]: CLASES[PI[a, medianas[a]][i]][6:] for a in ARQUITECTURAS},
                       **{f"prob_albopictus_{a}": round(PROBI[a, medianas[a]][i], 4) for a in ARQUITECTURAS}}
                      for i, f in enumerate(ial)])
        reporte["plataforma"] = {a: {k: v[k] for k in ("sens_ial", "ic95_sens_ial", "delta_plataforma", "ic95_delta",
                                                       "macro_f1_inat", "resultado")} for a, v in plat.items()}
        reporte["plataforma_jerarquia"] = jer["seleccionada"]

    # ---------- muestra de 64 imagenes (B y C) ----------
    idx_de = {(f["especie"], f["nombre_destino"]): f for f in prueba}
    muestra = []
    for g in muestra_gc:
        f = dict(idx_de[g["especie"], g["nombre_destino"]])
        f["estrato"] = g["estrato"]
        f["caja"] = caja_224(cajas[g["especie"], g["nombre_destino"]], TAM)
        f["informativa"] = cajas[g["especie"], g["nombre_destino"]]["informativa"]
        muestra.append(f)
    ruta_de = lambda f: ruta_cache(cache, f)

    # =========================================================
    # B. OCLUSION
    # =========================================================
    if not args.sin_oclusion:
        titulo(f"B. ATRIBUCION POR OCLUSION (parche {PARCHE} px, paso {PASO}; anexo 2, B)")
        gc_prev = json.load(open(f6 / "gradcam_resumen.json", encoding="utf-8")) if (f6 / "gradcam_resumen.json").exists() else {}
        filas_o, mapas, res_o = [], {}, {}
        for a in ARQUITECTURAS:
            t0 = time.time()
            modelo, mean, std = cargar_modelo(a, dfin / a / f"semilla_{medianas[a]}" / "modelo.pt")
            tf = transformacion(mean, std)
            filas_a, mapas[a] = [], []
            for f in muestra:
                x = tf(Image.open(ruta_de(f)).convert("RGB")).unsqueeze(0)
                mapa, clase = mapa_oclusion(modelo, x, TAM)
                pico, conc, area, (px, py) = indicadores_mapa(mapa, f["caja"])
                filas_a.append({"arquitectura": a, "estrato": f["estrato"], "nombre_destino": f["nombre_destino"],
                                "especie": f["especie"], "grupo": f["grupo"], "prediccion": CLASES[clase],
                                "acierto": int(CLASES[clase] == f["especie"]), "informativa": f["informativa"],
                                "sin_efecto": int(pico is None), "pico_dentro": "" if pico is None else pico,
                                "concentracion": conc, "fraccion_area": area})
                norm = mapa / mapa.max() if mapa.max() > 0 else mapa
                mapas[a].append((norm, f["caja"], (px, py), CLASES[clase] == f["especie"], CLASES[clase]))
            validas = [r for r in filas_a if not r["sin_efecto"]]
            res_o[a] = {"total": {**resumen_gradcam(validas),
                                  "sin_efecto": sum(r["sin_efecto"] for r in filas_a if r["informativa"] == "si")},
                        "por_estrato": {e: resumen_gradcam([r for r in validas if r["estrato"] == e])
                                        for e in sorted({r["estrato"] for r in filas_a})}}
            filas_o += filas_a
            t = res_o[a]["total"]
            alertas = [e for e, v in res_o[a]["por_estrato"].items() if v["alerta_fondo"]]
            g = (gc_prev.get(a) or {}).get("total", {})
            print(f"  {NOMBRE[a]:<20} picos fuera {t['picos_fuera']}/{t['informativas']} ({t['pct_picos_fuera']} %)  "
                  f"conc. mediana {t['mediana_concentracion']}  alertas: "
                  f"{'fondo ' if t['alerta_fondo'] else ''}{'no localizada' if t['alerta_no_localizada'] else ''}"
                  f"{'' if (t['alerta_fondo'] or t['alerta_no_localizada']) else 'ninguna'}  "
                  f"estratos: {alertas or '-'}  sin efecto: {t['sin_efecto']}   "
                  f"[Grad-CAM: {g.get('pct_picos_fuera')} %, {g.get('mediana_concentracion')}]  ({time.time() - t0:.0f} s)",
                  flush=True)
            del modelo
        escribir_csv(sal / "oclusion_indicadores.csv", filas_o)
        guardar_json(sal / "oclusion_resumen.json", {"parche": PARCHE, "paso": PASO, "por_arquitectura": res_o,
                                                     "gradcam_fase6": {a: (gc_prev.get(a) or {}).get("total") for a in ARQUITECTURAS}})
        laminas_gradcam(muestra, mapas, ruta_de, sal / "oclusion_laminas", ARQUITECTURAS)
        reporte["oclusion"] = {a: v["total"] for a, v in res_o.items()}

    # =========================================================
    # C. SOLO MOSQUITO / SOLO FONDO
    # =========================================================
    if not args.sin_enmascarado:
        titulo("C. SOLO MOSQUITO Y SOLO FONDO (anexo 2, C)")
        inf = np.array([f["informativa"] == "si" for f in muestra])
        ym = np.array([CLASES.index(f["especie"]) for f in muestra])
        estm = np.array([f["estrato"] for f in muestra])
        partes = {"informativas": inf, "Ong (informativas)": inf & np.isin(estm, ["O-ae", "O-al"]),
                  "campo (informativas)": inf & np.isin(estm, ["I-ae", "M-ae", "M-al"]),
                  "Dryad (informativas)": inf & np.isin(estm, ["D-ae", "D-al"]), "no informativas": ~inf}
        reps_c = reps_imagen_estratificado(ym[inf], args.replicas, args.semilla)
        casos, enm = [], {}
        print(f"  Informativas: {int(inf.sum())} ({int(np.sum(ym[inf] == 0))} aegypti, {int(np.sum(ym[inf] == 1))} albopictus)")
        print(f"\n  {'Arquitectura':<20}{'Original':>20}{'Solo mosquito':>22}{'Solo fondo':>22}  Resultado")
        for a in ARQUITECTURAS:
            modelo, mean, std = cargar_modelo(a, dfin / a / f"semilla_{medianas[a]}" / "modelo.pt")
            tf = transformacion(mean, std)
            pred = {c: [] for c in ("original", "solo_mosquito", "solo_fondo")}
            ptrue = {c: [] for c in pred}
            with torch.no_grad():
                for k, f in enumerate(muestra):
                    x = tf(Image.open(ruta_de(f)).convert("RGB")).unsqueeze(0)
                    x0, y0, x1, y1 = f["caja"]
                    xm = torch.zeros_like(x)
                    xm[:, :, y0:y1, x0:x1] = x[:, :, y0:y1, x0:x1]
                    xf = x.clone()
                    xf[:, :, y0:y1, x0:x1] = 0.0
                    pr = torch.softmax(modelo(torch.cat([x, xm, xf])), 1)
                    for c, fila in zip(pred, pr):
                        pred[c].append(int(fila.argmax()))
                        ptrue[c].append(float(fila[ym[k]]))
            del modelo
            enm[a] = {}
            for c in pred:
                pc = np.array(pred[c])
                d = {}
                for nombre_p, m in partes.items():
                    yy, pp = ym[m], pc[m]
                    d[nombre_p] = {"n": int(m.sum()), "exactitud": r4(np.mean(yy == pp)) if m.any() else None,
                                   "exactitud_balanceada": r4(bal_acc(yy, pp)) if m.any() else None,
                                   "prob_clase_verdadera": r4(np.mean(np.array(ptrue[c])[m])) if m.any() else None}
                yi, pi_ = ym[inf], pc[inf]
                d["informativas"]["ic95_exactitud_balanceada"] = [r4(x) for x in ic([bal_acc(yi[r], pi_[r]) for r in reps_c])]
                enm[a][c] = d
            for k, f in enumerate(muestra):
                fila = {"arquitectura": a, "estrato": f["estrato"], "nombre_destino": f["nombre_destino"],
                        "especie": f["especie"], "informativa": f["informativa"]}
                for c in pred:
                    fila[f"pred_{c}"] = CLASES[pred[c][k]][6:]
                    fila[f"prob_verdadera_{c}"] = round(ptrue[c][k], 4)
                casos.append(fila)
            lo = enm[a]["solo_fondo"]["informativas"]["ic95_exactitud_balanceada"][0]
            enm[a]["dependencia_del_fondo"] = bool(lo is not None and lo > 0.5)
            fm = lambda c: (f"{enm[a][c]['informativas']['exactitud_balanceada']:.3f} "
                            f"[{enm[a][c]['informativas']['ic95_exactitud_balanceada'][0]:.2f}-"
                            f"{enm[a][c]['informativas']['ic95_exactitud_balanceada'][1]:.2f}]")
            print(f"  {NOMBRE[a]:<20}{fm('original'):>20}{fm('solo_mosquito'):>22}{fm('solo_fondo'):>22}  "
                  f"{'DEPENDENCIA DEL FONDO' if enm[a]['dependencia_del_fondo'] else 'sin evidencia'}", flush=True)
        print("\n  Por parte (exactitud balanceada, solo fondo / solo mosquito):")
        for nombre_p in ("Ong (informativas)", "campo (informativas)"):
            print(f"    {nombre_p:<24}" + "  ".join(
                f"{NOMBRE[a]} {enm[a]['solo_fondo'][nombre_p]['exactitud_balanceada']} / "
                f"{enm[a]['solo_mosquito'][nombre_p]['exactitud_balanceada']}" for a in ARQUITECTURAS))
        escribir_csv(sal / "enmascarado_casos.csv", casos)
        guardar_json(sal / "enmascarado.json", {"relleno": "valor 0 normalizado (color medio del modelo)",
                                                "criterio": "IC 95 % de la exactitud balanceada en solo fondo con limite inferior > 0,50",
                                                "por_arquitectura": enm})
        reporte["enmascarado"] = {a: {"solo_fondo": v["solo_fondo"]["informativas"],
                                      "solo_mosquito": v["solo_mosquito"]["informativas"],
                                      "dependencia_del_fondo": v["dependencia_del_fondo"]} for a, v in enm.items()}

    reporte["duracion_min"] = round((time.time() - t_ini) / 60, 1)
    guardar_json(sal / "reporte_tutor.json", reporte)
    print(f"\n  Reporte: {sal / 'reporte_tutor.json'}   ({reporte['duracion_min']} min)")


if __name__ == "__main__":
    main()
