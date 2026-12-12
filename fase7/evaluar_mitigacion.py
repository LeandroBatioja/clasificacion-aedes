"""
============================================================
 ANEXO 4 - EVALUACION DE LA MITIGACION (plataformas balanceadas)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Aplica fase2/protocolo_evaluacion_anexo4.md v1.0, sin cambios.
 Compara, para cada arquitectura, el modelo balanceado (B) con el
 original de la Fase 5 (O) sobre las mismas imagenes:

   - Δ_plat = sens(M-al) - sens(I-al)        (brecha de plataforma)
   - R      = Δ_plat(O) - Δ_plat(B)          (reduccion de la brecha)
   - ΔI     = sens_B(I-al) - sens_O(I-al)    (cambio en iNaturalist)
   - subconjunto iNaturalist independiente (I-ae2 + I-al)
   - costo: macro F1 de la prueba y del control, B - O
   - metricas por plataforma de B y de O
 Bootstrap pareado (mismas replicas para B y O), 2.000 replicas,
 semilla 42.

 REQUISITOS: modelos balanceados en fase7/mitigacion/definitivas
 (fase4/entrenar.py --modo definitiva) y predicciones previas de la
 Fase 6, del Anexo 2 y del Anexo 3 para los modelos originales.

 USO (desde ~/Imagenes/tesis)
   python fase7/evaluar_mitigacion.py --solo-verificar
   python -u fase7/evaluar_mitigacion.py | tee fase7/mitigacion/log_mitigacion.txt
============================================================
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "fase6"))
sys.path.insert(0, str(AQUI.parent / "fase4"))

from evaluar import (NOMBRE, SEMILLAS, CORTO, leer_csv, escribir_csv, guardar_json, r4, titulo,  # noqa: E402
                     macro_f1_rapido, ic, replicas_bootstrap, cargar_modelo, transformacion, predecir)
from evaluar_tutor import sens, bal_acc, reps_imagen_estratificado, sha256  # noqa: E402

ANEXO4_SHA = "e067d56966182a9a703b02d46909da7aae7525870d36f158bf01418bb5f7123c"
UMBRAL_R = 0.10
UMBRAL_COSTO = 0.05
UMBRAL_ATAJO = 0.50
CONTROL = ("dryad", "ong")


def veredicto(R, lo_R, dI, lo_I, dF, lo_F):
    if R >= UMBRAL_R and lo_R is not None and lo_R > 0:
        if lo_I is not None and dI > 0 and lo_I > 0:
            if lo_F is not None and dF > 0 and lo_F > 0:
                return "MITIGACION EFECTIVA"
            return "SESGO DESPLAZADO (sin mejora del macro F1 en iNaturalist independiente)"
        return "BRECHA REDUCIDA SIN MEJORA EN INATURALIST"
    return "sin evidencia de mitigacion"


def f3(x):
    return "  —  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fic(lo, hi, signo=True):
    if lo is None:
        return "[—]"
    f = (lambda v: f"{v:+.3f}") if signo else (lambda v: f"{v:.3f}")
    return f"[{f(lo)}, {f(hi)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo4.md")
    ap.add_argument("--particion", default="fase3/particion")
    ap.add_argument("--cache", default="fase4/cache_512")
    ap.add_argument("--originales", default="fase5/definitivas")
    ap.add_argument("--balanceados", default="fase7/mitigacion/definitivas")
    ap.add_argument("--fase6", default="fase6")
    ap.add_argument("--tutor", default="fase6/tutor")
    ap.add_argument("--anexo3", default="fase6/anexo3")
    ap.add_argument("--salida", default="fase7/mitigacion")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--solo-verificar", action="store_true")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.hilos)
    from entrenar import ARQUITECTURAS, CLASES, ruta_cache

    sal, f6, tut, a3 = Path(args.salida), Path(args.fase6), Path(args.tutor), Path(args.anexo3)
    dO, dB = Path(args.originales), Path(args.balanceados)
    sal.mkdir(parents=True, exist_ok=True)
    titulo("ANEXO 4 - MITIGACION DEL ATAJO POR PLATAFORMA")
    sha = sha256(args.anexo)
    print(f"  Anexo 4: {sha} {'(coincide)' if sha == ANEXO4_SHA else '(NO COINCIDE)'}")

    particion = leer_csv(Path(args.particion) / "particion.csv")
    prueba = [f for f in particion if f["subconjunto"] == "prueba"]
    for f in prueba:
        f["estrato"] = f"{CORTO[f['origen']]}-{CORTO[f['especie']]}"
    ial = leer_csv(tut / "inat_albopictus" / "conjunto_I-al.csv")
    iae2 = leer_csv(a3 / "inat_aegypti" / "conjunto_I-ae2.csv")
    cache, c_ial, c_iae2 = Path(args.cache), tut / "cache_inat_albopictus_512", a3 / "cache_inat_aegypti_512"
    rutas = {"prueba": [ruta_cache(cache, f) for f in prueba],
             "I-al": [c_ial / (Path(f["archivo"]).stem + ".jpg") for f in ial],
             "I-ae2": [c_iae2 / (Path(f["archivo"]).stem + ".jpg") for f in iae2]}
    claves = {"prueba": [f["nombre_destino"] for f in prueba], "I-al": [f["archivo"] for f in ial],
              "I-ae2": [f["archivo"] for f in iae2]}

    problemas = []
    if sha != ANEXO4_SHA:
        problemas.append("la huella del Anexo 4 no coincide")
    if len(prueba) != 589:
        problemas.append(f"la prueba tiene {len(prueba)} imagenes")
    for c, rs in rutas.items():
        n = sum(not r.exists() for r in rs)
        if n:
            problemas.append(f"{c}: faltan {n} imagenes en cache")
    for nombre_d, d in (("originales", dO), ("balanceados", dB)):
        if not (d / "resumen_definitivas.json").exists():
            problemas.append(f"falta {d / 'resumen_definitivas.json'} ({nombre_d})")
    falt = [f"{a}/{s}" for a in ARQUITECTURAS for s in SEMILLAS
            if not (dB / a / f"semilla_{s}" / "modelo.pt").exists()]
    if falt:
        problemas.append(f"faltan modelos balanceados: {falt}")
    falt = [f"{a}/{s}" for a in ARQUITECTURAS for s in SEMILLAS
            if not (f6 / "predicciones" / a / f"semilla_{s}.csv").exists()
            or not (tut / "predicciones" / a / f"semilla_{s}.csv").exists()
            or not (a3 / "predicciones" / a / f"semilla_{s}.csv").exists()]
    if falt:
        problemas.append(f"faltan predicciones de los modelos originales: {falt}")
    print(f"  Prueba: {len(prueba)}   I-al: {len(ial)}   I-ae2: {len(iae2)}")
    if problemas:
        print("\n  PROBLEMAS:\n   - " + "\n   - ".join(problemas))
        sys.exit(1)
    resO = json.load(open(dO / "resumen_definitivas.json", encoding="utf-8"))
    resB = json.load(open(dB / "resumen_definitivas.json", encoding="utf-8"))
    medO = {a: int(resO["estadisticos"][a]["semilla_corrida_mediana"]) for a in ARQUITECTURAS}
    medB = {a: int(resB["estadisticos"][a]["semilla_corrida_mediana"]) for a in ARQUITECTURAS}
    print("  Corridas medianas originales:   " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in medO.items()))
    print("  Corridas medianas balanceadas:  " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in medB.items()))
    if args.solo_verificar:
        print("\n  Verificacion correcta: se puede ejecutar.")
        return

    # ---------- predicciones de los modelos originales (guardadas) ----------
    P = {}
    for a in ARQUITECTURAS:
        for s in SEMILLAS:
            fp = {(r["especie"], r["id"]): r for r in leer_csv(f6 / "predicciones" / a / f"semilla_{s}.csv")
                  if r["conjunto"] == "prueba"}
            P["O", a, s, "prueba"] = np.array([CLASES.index(fp[f["especie"], f["nombre_destino"]]["prediccion"])
                                               for f in prueba])
            fi = {r["archivo"]: r for r in leer_csv(tut / "predicciones" / a / f"semilla_{s}.csv")}
            P["O", a, s, "I-al"] = np.array([CLASES.index(fi[k]["prediccion"]) for k in claves["I-al"]])
            fn = {r["archivo"]: r for r in leer_csv(a3 / "predicciones" / a / f"semilla_{s}.csv")}
            P["O", a, s, "I-ae2"] = np.array([CLASES.index(fn[k]["prediccion"]) for k in claves["I-ae2"]])

    # ---------- predicciones de los modelos balanceados ----------
    titulo("1. PREDICCIONES DE LOS MODELOS BALANCEADOS (20 modelos)")
    for a in ARQUITECTURAS:
        for s in SEMILLAS:
            dp = sal / "predicciones" / a / f"semilla_{s}.csv"
            if dp.exists():
                fl = leer_csv(dp)
                ok = all(sum(r["conjunto"] == c for r in fl) == len(claves[c]) for c in claves)
                if ok:
                    for c in claves:
                        d = {r["id"]: r for r in fl if r["conjunto"] == c}
                        P["B", a, s, c] = np.array([CLASES.index(d[k]["prediccion"]) for k in claves[c]])
                    continue
            t0 = time.time()
            modelo, mean, std = cargar_modelo(a, dB / a / f"semilla_{s}" / "modelo.pt")
            tf = transformacion(mean, std)
            filas = []
            for c in claves:
                pp, pr = predecir(modelo, rutas[c], tf)
                P["B", a, s, c] = np.array(pp)
                filas += [{"conjunto": c, "id": k, "prediccion": CLASES[q], "prob_albopictus": round(v, 5)}
                          for k, q, v in zip(claves[c], pp, pr)]
            escribir_csv(dp, filas)
            print(f"  {NOMBRE[a]:<18} semilla {s}: prueba {np.mean(P['B', a, s, 'prueba'] == np.array([CLASES.index(f['especie']) for f in prueba])):.3f}"
                  f"  sens I-al {np.mean(P['B', a, s, 'I-al'] == 1):.3f}  ({time.time() - t0:.0f} s)", flush=True)
            del modelo

    # ---------- bootstrap pareado ----------
    y = np.array([CLASES.index(f["especie"]) for f in prueba])
    est = np.array([f["estrato"] for f in prueba])
    mMal, mMae, mIae = est == "M-al", est == "M-ae", est == "I-ae"
    mCtl = np.array([f["origen"] in CONTROL for f in prueba])
    reps_t = replicas_bootstrap([(f["especie"], f["grupo"]) for f in prueba], list(est), args.replicas, args.semilla)
    rnd = np.random.default_rng(args.semilla)
    reps_i = [rnd.integers(0, len(ial), len(ial)) for _ in range(args.replicas)]
    y_ind = np.concatenate([np.zeros(len(iae2), int), np.ones(len(ial), int)])
    reps_ind = reps_imagen_estratificado(y_ind, args.replicas, args.semilla + 2)

    def medidas(pt, pi, pn):
        """Medidas de un modelo sobre prueba (pt), I-al (pi) e I-ae2 (pn)."""
        p_ind = np.concatenate([pn, pi])
        return {"sens_Mal": sens(y[mMal], pt[mMal], 1), "sens_Mae": sens(y[mMae], pt[mMae], 0),
                "sens_Iae": sens(y[mIae], pt[mIae], 0), "sens_Ial": float(np.mean(pi == 1)),
                "sens_Iae2": float(np.mean(pn == 0)),
                "f1_control": macro_f1_rapido(y[mCtl], pt[mCtl]), "f1_prueba": macro_f1_rapido(y, pt),
                "f1_indep": macro_f1_rapido(y_ind, p_ind), "bal_indep": bal_acc(y_ind, p_ind),
                "tasa_ae_Ial": float(np.mean(pi == 0)), "tasa_ae_Iae2": float(np.mean(pn == 0))}

    titulo("2. BRECHA DE PLATAFORMA: ORIGINAL (O) FRENTE A BALANCEADO (B)")
    print(f"  {'Arquitectura':<20}{'Δ_plat O':>10}{'Δ_plat B':>10}{'R (IC 95 %)':>28}"
          f"{'sens I-al O':>13}{'sens I-al B':>13}{'ΔI (IC 95 %)':>28}")
    res, lineas_crit = {}, []
    for a in ARQUITECTURAS:
        sO, sB = medO[a], medB[a]
        O = [P["O", a, sO, c] for c in ("prueba", "I-al", "I-ae2")]
        B = [P["B", a, sB, c] for c in ("prueba", "I-al", "I-ae2")]
        mO, mB = medidas(*O), medidas(*B)
        dO_, dB_ = mO["sens_Mal"] - mO["sens_Ial"], mB["sens_Mal"] - mB["sens_Ial"]
        R, dI = dO_ - dB_, mB["sens_Ial"] - mO["sens_Ial"]
        bR, bI, bP, bC, bF, bN = [], [], [], [], [], []
        for rt, ri, rn in zip(reps_t, reps_i, reps_ind):
            yt, mm, mc = y[rt], mMal[rt], mCtl[rt]
            def s_mal(p):
                return float(np.mean(p[rt][mm] == 1)) if mm.any() else np.nan
            so_i, sb_i = float(np.mean(O[1][ri] == 1)), float(np.mean(B[1][ri] == 1))
            bR.append((s_mal(O[0]) - so_i) - (s_mal(B[0]) - sb_i))
            bI.append(sb_i - so_i)
            bP.append(macro_f1_rapido(yt, B[0][rt]) - macro_f1_rapido(yt, O[0][rt]))
            bC.append(macro_f1_rapido(yt[mc], B[0][rt][mc]) - macro_f1_rapido(yt[mc], O[0][rt][mc]))
            pO, pB = np.concatenate([O[2], O[1]])[rn], np.concatenate([B[2], B[1]])[rn]
            bF.append(macro_f1_rapido(y_ind[rn], pB) - macro_f1_rapido(y_ind[rn], pO))
        lo_R, hi_R = ic(bR)
        lo_I, hi_I = ic(bI)
        lo_P, hi_P = ic(bP)
        lo_C, hi_C = ic(bC)
        lo_F, hi_F = ic(bF)
        ver = veredicto(R, lo_R, dI, lo_I, mB["f1_indep"] - mO["f1_indep"], lo_F)
        atajo = mB["tasa_ae_Ial"] > UMBRAL_ATAJO and mB["tasa_ae_Iae2"] > UMBRAL_ATAJO
        dP, dC = mB["f1_prueba"] - mO["f1_prueba"], mB["f1_control"] - mO["f1_control"]
        costo = any(d <= -UMBRAL_COSTO and hi is not None and hi < 0 for d, hi in ((dP, hi_P), (dC, hi_C)))
        print(f"  {NOMBRE[a]:<20}{dO_:>10.3f}{dB_:>10.3f}{R:>+10.3f} {fic(lo_R, hi_R):>17}"
              f"{mO['sens_Ial']:>13.3f}{mB['sens_Ial']:>13.3f}{dI:>+10.3f} {fic(lo_I, hi_I):>17}")
        lineas_crit.append(f"    {NOMBRE[a]:<20} {ver}; atajo residual: {'SI' if atajo else 'no'}; "
                           f"costo en rendimiento: {'SI' if costo else 'no'}")
        res[a] = {"semilla_O": sO, "semilla_B": sB, "original": {k: r4(v) for k, v in mO.items()},
                  "balanceado": {k: r4(v) for k, v in mB.items()},
                  "delta_plat_O": r4(dO_), "delta_plat_B": r4(dB_), "R": r4(R), "ic95_R": [r4(lo_R), r4(hi_R)],
                  "delta_I": r4(dI), "ic95_delta_I": [r4(lo_I), r4(hi_I)], "veredicto": ver,
                  "atajo_residual": atajo, "dif_f1_prueba": r4(dP), "ic95_dif_f1_prueba": [r4(lo_P), r4(hi_P)],
                  "dif_f1_control": r4(dC), "ic95_dif_f1_control": [r4(lo_C), r4(hi_C)],
                  "dif_f1_indep": r4(mB["f1_indep"] - mO["f1_indep"]), "ic95_dif_f1_indep": [r4(lo_F), r4(hi_F)],
                  "costo": costo}
    print("\n  Criterios (anexo 4, 4):")
    print("\n".join(lineas_crit))

    titulo("3. METRICAS POR PLATAFORMA (corrida mediana)")
    print(f"  {'Arquitectura':<20}{'':>3}{'F1 lab':>8}{'M-al':>8}{'M-ae':>8}{'I-ae':>8}{'I-al':>8}{'I-ae2':>8}"
          f"{'F1 prueba':>11}{'F1 iNat ind.':>14}")
    for a in ARQUITECTURAS:
        for t in ("original", "balanceado"):
            m = res[a][t]
            print(f"  {NOMBRE[a] if t == 'original' else '':<20}{t[0].upper():>3}{f3(m['f1_control']):>8}"
                  f"{f3(m['sens_Mal']):>8}{f3(m['sens_Mae']):>8}{f3(m['sens_Iae']):>8}{f3(m['sens_Ial']):>8}"
                  f"{f3(m['sens_Iae2']):>8}{f3(m['f1_prueba']):>11}{f3(m['f1_indep']):>14}")
    print("\n  Diferencias B - O (IC 95 %): macro F1 prueba / control / iNaturalist independiente")
    for a in ARQUITECTURAS:
        r = res[a]
        print(f"  {NOMBRE[a]:<20}{r['dif_f1_prueba']:+.3f} {fic(*r['ic95_dif_f1_prueba'])}   "
              f"{r['dif_f1_control']:+.3f} {fic(*r['ic95_dif_f1_control'])}   "
              f"{r['dif_f1_indep']:+.3f} {fic(*r['ic95_dif_f1_indep'])}")

    titulo("4. CINCO CORRIDAS (media ± DE, descriptivo)")
    for a in ARQUITECTURAS:
        cinco = {}
        for t in ("O", "B"):
            ms = [medidas(*[P[t, a, s, c] for c in ("prueba", "I-al", "I-ae2")]) for s in SEMILLAS]
            v = {"delta_plat": [m["sens_Mal"] - m["sens_Ial"] for m in ms], "sens_Ial": [m["sens_Ial"] for m in ms],
                 "f1_prueba": [m["f1_prueba"] for m in ms], "f1_indep": [m["f1_indep"] for m in ms]}
            cinco[t] = {k: {"media": r4(np.mean(x)), "de": r4(np.std(x, ddof=1))} for k, x in v.items()}
        res[a]["cinco_corridas"] = cinco
        print(f"  {NOMBRE[a]:<20}" + "   ".join(
            f"{k}: O {cinco['O'][k]['media']:.3f} ± {cinco['O'][k]['de']:.3f} / B {cinco['B'][k]['media']:.3f} ± "
            f"{cinco['B'][k]['de']:.3f}" for k in ("delta_plat", "sens_Ial", "f1_indep")))

    guardar_json(sal / "mitigacion.json", {
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo4_sha256": sha,
        "criterios": {"mitigacion": f"R >= {UMBRAL_R} con IC sin 0, ΔI > 0 con IC sin 0 y macro F1 iNat. "
                                    "independiente B - O > 0 con IC sin 0",
                      "atajo": f"tasa aegypti > {UMBRAL_ATAJO} en I-al e I-ae2",
                      "costo": f"macro F1 prueba o control baja >= {UMBRAL_COSTO} con IC sin 0"},
        "replicas": args.replicas, "semilla": args.semilla, "n": {"prueba": len(prueba), "M-al": int(mMal.sum()),
        "M-ae": int(mMae.sum()), "I-ae": int(mIae.sum()), "control": int(mCtl.sum()), "I-al": len(ial),
        "I-ae2": len(iae2)}, "por_arquitectura": res})
    print(f"\n  Resultados: {sal / 'mitigacion.json'}")


if __name__ == "__main__":
    main()
