"""
============================================================
 ANEXO 3 - PLATAFORMA FRENTE A PAIS (observacion del tutor, 08/12/2026)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Aplica fase2/protocolo_evaluacion_anexo3.md v1.0, sin cambios:

   - sens(I-ae2): Ae. aegypti de iNaturalist fuera de Ecuador, nuevos
   - Δ_pais     = sens(I-ae2) - sens(EC-ae)      (71 aegypti de Ecuador)
   - Δ_descarga = sens(I-ae)  - sens(I-ae2)      (160 de la prueba)
   - Subconjunto iNaturalist independiente: I-ae2 + I-al
     (macro F1, exactitud balanceada, tasa de prediccion aegypti,
      confirmacion del atajo y jerarquia de seleccion)

 Modelos: corrida mediana de cada arquitectura (Fase 5), sin
 reentrenar, y las cinco corridas para la estabilidad. Reutiliza
 las predicciones ya guardadas de la Fase 6 (prueba y Ecuador) y
 del Anexo 2 (I-al); solo predice I-ae2.

 REQUISITO: fase3/preparar_inat_aegypti.py ejecutado con --aplicar.

 USO (desde ~/Imagenes/tesis)
   python fase6/evaluar_anexo3.py --solo-verificar
   python -u fase6/evaluar_anexo3.py | tee fase6/anexo3/log_anexo3.txt
============================================================
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "fase4"))

from evaluar import (NOMBRE, SEMILLAS, CORTO, CLASE_ECU, OBS_PARCIAL, leer_csv, escribir_csv,  # noqa: E402
                     guardar_json, r4, titulo, macro_f1_rapido, ic, replicas_bootstrap, cargar_modelo,
                     transformacion, predecir, jerarquia)
from evaluar_tutor import sens, bal_acc, reps_imagen_estratificado, sha256  # noqa: E402

ANEXO3_SHA = "47c8720161284dfe322e8b84e98d1202ba4b41f05899f71c1e43a0de1299644d"
UMBRAL = 0.05


def veredicto_pais(d, lo, hi):
    if d >= UMBRAL and lo is not None and lo > 0:
        return "EFECTO DE PAIS"
    if d <= -UMBRAL and hi is not None and hi < 0:
        return "EFECTO DE PAIS INVERSO"
    return "sin evidencia de efecto de pais"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", default="fase3/particion")
    ap.add_argument("--definitivas", default="fase5/definitivas")
    ap.add_argument("--fase6", default="fase6")
    ap.add_argument("--ecuador", default="fase6/Dataset_Dengue_Aedes_Ecuador")
    ap.add_argument("--tutor", default="fase6/tutor")
    ap.add_argument("--iae2", default="fase6/anexo3/inat_aegypti/conjunto_I-ae2.csv")
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo3.md")
    ap.add_argument("--salida", default="fase6/anexo3")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--solo-verificar", action="store_true")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.hilos)
    from PIL import Image, ImageOps
    from entrenar import ARQUITECTURAS, CLASES, CACHE_LADO

    t_ini = time.time()
    sal, f6, dfin, tut = Path(args.salida), Path(args.fase6), Path(args.definitivas), Path(args.tutor)
    sal.mkdir(parents=True, exist_ok=True)
    titulo("ANEXO 3 - PLATAFORMA FRENTE A PAIS")
    sha = sha256(args.anexo)
    print(f"  Anexo 3: {sha} {'(coincide)' if sha == ANEXO3_SHA else '(NO COINCIDE)'}")

    particion = leer_csv(Path(args.particion) / "particion.csv")
    prueba = [f for f in particion if f["subconjunto"] == "prueba"]
    for f in prueba:
        f["estrato"] = f"{CORTO[f['origen']]}-{CORTO[f['especie']]}"
    resumen = json.load(open(dfin / "resumen_definitivas.json", encoding="utf-8"))
    medianas = {a: int(resumen["estadisticos"][a]["semilla_corrida_mediana"]) for a in ARQUITECTURAS}
    iae2 = leer_csv(args.iae2) if Path(args.iae2).exists() else []
    ial = leer_csv(tut / "inat_albopictus" / "conjunto_I-al.csv")
    meta_ec = leer_csv(Path(args.ecuador) / "metadata.csv")
    fuga = set(json.load(open(f6 / "ecuador.json", encoding="utf-8")).get("fuga_excluidas", []))
    ec_ae = [f for f in meta_ec if f["filename"] not in fuga and f["quality_grade"] == "research"
             and CLASE_ECU[f["clase"]] == "aedes_aegypti"]

    problemas = []
    if sha != ANEXO3_SHA:
        problemas.append("la huella del Anexo 3 no coincide")
    if len(prueba) != 589:
        problemas.append(f"la prueba tiene {len(prueba)} imagenes")
    if not iae2:
        problemas.append(f"no se encontro {args.iae2}: ejecute antes preparar_inat_aegypti.py con --aplicar")
    elif [f for f in iae2 if not Path(f["ruta"]).exists()]:
        problemas.append("faltan imagenes de I-ae2")
    if len(ec_ae) != 71:
        problemas.append(f"EC-ae tiene {len(ec_ae)} imagenes (se esperaban 71)")
    falt = [f"{a}/{s}" for a in ARQUITECTURAS for s in SEMILLAS
            if not (dfin / a / f"semilla_{s}" / "modelo.pt").exists()
            or not (f6 / "predicciones" / a / f"semilla_{s}.csv").exists()
            or not (tut / "predicciones" / a / f"semilla_{s}.csv").exists()]
    if falt:
        problemas.append(f"faltan checkpoints o predicciones previas: {falt}")
    print(f"  I-ae2: {len(iae2)}   I-al: {len(ial)}   EC-ae: {len(ec_ae)} "
          f"({len({f['observation_id'] for f in ec_ae})} obs.)   prueba: {len(prueba)}")
    print("  Corridas medianas: " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in medianas.items()))
    if problemas:
        print("\n  PROBLEMAS:\n   - " + "\n   - ".join(problemas))
        sys.exit(1)
    if args.solo_verificar:
        print("\n  Verificacion correcta: se puede ejecutar.")
        return

    # ---------- predicciones guardadas (prueba, Ecuador, I-al) ----------
    PT, PE, PI = {}, {}, {}
    for a in ARQUITECTURAS:
        for s in SEMILLAS:
            filas = leer_csv(f6 / "predicciones" / a / f"semilla_{s}.csv")
            fp = {(r["especie"], r["id"]): r for r in filas if r["conjunto"] == "prueba"}
            fe = {r["id"]: r for r in filas if r["conjunto"] == "ecuador"}
            PT[a, s] = np.array([CLASES.index(fp[f["especie"], f["nombre_destino"]]["prediccion"]) for f in prueba])
            PE[a, s] = np.array([CLASES.index(fe[f["filename"]]["prediccion"]) for f in ec_ae])
            fi = {r["archivo"]: r for r in leer_csv(tut / "predicciones" / a / f"semilla_{s}.csv")}
            PI[a, s] = np.array([CLASES.index(fi[f["archivo"]]["prediccion"]) for f in ial])

    # ---------- predicciones de I-ae2 ----------
    titulo("1. PREDICCIONES SOBRE I-ae2 (20 modelos)")
    cache = sal / "cache_inat_aegypti_512"
    rutas = []
    for f in iae2:
        dst = cache / (Path(f["archivo"]).stem + ".jpg")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(f["ruta"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((CACHE_LADO, CACHE_LADO), Image.LANCZOS)
                im.save(dst, quality=95)
        rutas.append(dst)
    PN, PROBN = {}, {}
    for a in ARQUITECTURAS:
        for s in SEMILLAS:
            dp = sal / "predicciones" / a / f"semilla_{s}.csv"
            if dp.exists():
                fl = {r["archivo"]: r for r in leer_csv(dp)}
                if all(f["archivo"] in fl for f in iae2):
                    PN[a, s] = np.array([CLASES.index(fl[f["archivo"]]["prediccion"]) for f in iae2])
                    PROBN[a, s] = [float(fl[f["archivo"]]["prob_albopictus"]) for f in iae2]
                    continue
            t0 = time.time()
            modelo, mean, std = cargar_modelo(a, dfin / a / f"semilla_{s}" / "modelo.pt")
            pp, pr = predecir(modelo, rutas, transformacion(mean, std))
            escribir_csv(dp, [{"archivo": f["archivo"], "observacion": f["observacion"], "prediccion": CLASES[k],
                               "prob_albopictus": round(q, 5)} for f, k, q in zip(iae2, pp, pr)])
            PN[a, s], PROBN[a, s] = np.array(pp), pr
            print(f"  {NOMBRE[a]:<18} semilla {s}: sens(I-ae2) {np.mean(PN[a, s] == 0):.3f} ({time.time() - t0:.0f} s)",
                  flush=True)
            del modelo

    # ---------- bootstrap ----------
    y = np.array([CLASES.index(f["especie"]) for f in prueba])
    est = np.array([f["estrato"] for f in prueba])
    mIae = est == "I-ae"
    reps_t = replicas_bootstrap([(f["especie"], f["grupo"]) for f in prueba], list(est), args.replicas, args.semilla)
    obs_ec = [f["observation_id"] for f in ec_ae]
    reps_e = replicas_bootstrap(obs_ec, ["EC-ae"] * len(ec_ae), args.replicas, args.semilla + 1)
    sin_p = np.array([o != OBS_PARCIAL for o in obs_ec])
    idx_sp = np.where(sin_p)[0]
    reps_esp = [idx_sp[r] for r in replicas_bootstrap([obs_ec[i] for i in idx_sp], ["EC-ae"] * len(idx_sp),
                                                     args.replicas, args.semilla + 1)]
    rnd = np.random.default_rng(args.semilla)
    reps_n = [rnd.integers(0, len(iae2), len(iae2)) for _ in range(args.replicas)]
    y_ind = np.concatenate([np.zeros(len(iae2), int), np.ones(len(ial), int)])
    reps_ind = reps_imagen_estratificado(y_ind, args.replicas, args.semilla + 2)
    nuevo_obs = np.array([f.get("observador_en_fase3", "") == "no" for f in iae2])

    # ---------- medidas ----------
    titulo("2. PLATAFORMA FRENTE A PAIS (anexo 3, 3 y 4)")
    print(f"  {'Arquitectura':<20}{'sens I-ae2 (IC)':>22}{'sens EC-ae':>12}{'Δ_pais (IC)':>26}"
          f"{'sens I-ae':>11}{'Δ_descarga (IC)':>26}")
    res, casos = {}, []
    for a in ARQUITECTURAS:
        s0 = medianas[a]
        pn, pe, pt, pi = PN[a, s0], PE[a, s0], PT[a, s0], PI[a, s0]
        s_n, s_e, s_t = float(np.mean(pn == 0)), float(np.mean(pe == 0)), sens(y[mIae], pt[mIae], 0)
        s_esp = float(np.mean(pe[sin_p] == 0))
        b_n = [float(np.mean(pn[r] == 0)) for r in reps_n]
        b_e = [float(np.mean(pe[r] == 0)) for r in reps_e]
        b_esp = [float(np.mean(pe[r] == 0)) for r in reps_esp]
        b_t = []
        for r in reps_t:
            m = r[mIae[r]]
            b_t.append(float(np.mean(pt[m] == 0)))
        b_dp = [x - z for x, z in zip(b_n, b_e)]
        b_dpsp = [x - z for x, z in zip(b_n, b_esp)]
        b_dd = [x - z for x, z in zip(b_t, b_n)]
        d_p, d_psp, d_d = s_n - s_e, s_n - s_esp, s_t - s_n
        lo_p, hi_p = ic(b_dp)
        lo_d, hi_d = ic(b_dd)
        v_pais = veredicto_pais(d_p, lo_p, hi_p)
        v_desc = "VENTAJA DE LA PRUEBA" if d_d >= UMBRAL and lo_d is not None and lo_d > 0 else "sin evidencia de ventaja"
        # subconjunto iNaturalist independiente
        p_ind = np.concatenate([pn, pi])
        f1_ind, ba_ind = macro_f1_rapido(y_ind, p_ind), bal_acc(y_ind, p_ind)
        tasa_ae_n, tasa_ae_i = float(np.mean(pn == 0)), float(np.mean(pi == 0))
        b_f1 = [macro_f1_rapido(y_ind[r], p_ind[r]) for r in reps_ind]
        b_ba = [bal_acc(y_ind[r], p_ind[r]) for r in reps_ind]
        atajo = bool(tasa_ae_n > 0.5 and tasa_ae_i > 0.5)
        # cinco corridas
        c5 = defaultdict(list)
        for s in SEMILLAS:
            c5["sens_iae2"].append(float(np.mean(PN[a, s] == 0)))
            c5["delta_pais"].append(float(np.mean(PN[a, s] == 0)) - float(np.mean(PE[a, s] == 0)))
            c5["delta_descarga"].append(sens(y[mIae], PT[a, s][mIae], 0) - float(np.mean(PN[a, s] == 0)))
            c5["macro_f1_inat_indep"].append(macro_f1_rapido(y_ind, np.concatenate([PN[a, s], PI[a, s]])))
        res[a] = {
            "n_iae2": len(iae2), "sens_iae2": r4(s_n), "ic95_sens_iae2": [r4(x) for x in ic(b_n)],
            "sens_ec_ae": r4(s_e), "ic95_sens_ec_ae": [r4(x) for x in ic(b_e)],
            "delta_pais": r4(d_p), "ic95_delta_pais": [r4(lo_p), r4(hi_p)], "resultado_pais": v_pais,
            "sens_iae_prueba": r4(s_t), "ic95_sens_iae_prueba": [r4(x) for x in ic(b_t)],
            "delta_descarga": r4(d_d), "ic95_delta_descarga": [r4(lo_d), r4(hi_d)], "resultado_descarga": v_desc,
            "inat_independiente": {"n": int(len(y_ind)), "macro_f1": r4(f1_ind), "ic95_macro_f1": [r4(x) for x in ic(b_f1)],
                                   "exactitud_balanceada": r4(ba_ind), "ic95_exactitud_balanceada": [r4(x) for x in ic(b_ba)],
                                   "tasa_pred_aegypti_iae2": r4(tasa_ae_n), "tasa_pred_aegypti_ial": r4(tasa_ae_i),
                                   "atajo_confirmado": atajo},
            "sensibilidad": {"delta_pais_sin_obs_parcial": r4(d_psp),
                             "ic95_delta_pais_sin_obs_parcial": [r4(x) for x in ic(b_dpsp)],
                             "sens_ec_ae_sin_obs_parcial": r4(s_esp), "n_ec_ae_sin_obs_parcial": int(sin_p.sum()),
                             "sens_iae2_observadores_nuevos": r4(np.mean(pn[nuevo_obs] == 0)) if nuevo_obs.any() else None,
                             "n_observadores_nuevos": int(nuevo_obs.sum()),
                             "sens_iae2_observadores_fase3": r4(np.mean(pn[~nuevo_obs] == 0)) if (~nuevo_obs).any() else None},
            "cinco_corridas": {k: {"valores": [r4(v) for v in vs], "media": r4(np.mean(vs)), "de": r4(np.std(vs, ddof=1))}
                               for k, vs in c5.items()}}
        lo_n, hi_n = res[a]["ic95_sens_iae2"]
        print(f"  {NOMBRE[a]:<20}{s_n:>8.3f} [{lo_n:.3f}-{hi_n:.3f}]{s_e:>12.3f}{d_p:>+10.3f} [{lo_p:+.3f}, {hi_p:+.3f}]"
              f"{s_t:>11.3f}{d_d:>+10.3f} [{lo_d:+.3f}, {hi_d:+.3f}]", flush=True)
    print("\n  Criterios:")
    for a in ARQUITECTURAS:
        r = res[a]
        print(f"    {NOMBRE[a]:<20} pais: {r['resultado_pais']:<32} descarga: {r['resultado_descarga']}")

    titulo("3. SUBCONJUNTO INATURALIST INDEPENDIENTE (I-ae2 + I-al)")
    print(f"  {'Arquitectura':<20}{'Macro F1 (IC)':>22}{'Exact. bal. (IC)':>24}{'pred. aegypti I-ae2':>21}"
          f"{'pred. aegypti I-al':>20}  Atajo confirmado")
    for a in ARQUITECTURAS:
        r = res[a]["inat_independiente"]
        print(f"  {NOMBRE[a]:<20}{r['macro_f1']:>8.3f} [{r['ic95_macro_f1'][0]:.3f}-{r['ic95_macro_f1'][1]:.3f}]"
              f"{r['exactitud_balanceada']:>10.3f} [{r['ic95_exactitud_balanceada'][0]:.3f}-"
              f"{r['ic95_exactitud_balanceada'][1]:.3f}]{r['tasa_pred_aegypti_iae2']:>21.3f}"
              f"{r['tasa_pred_aegypti_ial']:>20.3f}  {'SI' if r['atajo_confirmado'] else 'no'}")
    efic = json.load(open(f6 / "eficiencia.json", encoding="utf-8")) if (f6 / "eficiencia.json").exists() else {}
    datos = {a: {"macro_f1": res[a]["inat_independiente"]["macro_f1"], "sens_aegypti": res[a]["sens_iae2"],
                 "de_macro_f1": res[a]["cinco_corridas"]["macro_f1_inat_indep"]["de"],
                 "ms_inferencia": efic.get(a, {}).get("ms_por_imagen_lote1_mediana"),
                 "tamano_mb": efic.get(a, {}).get("tamano_checkpoint_mb")} for a in ARQUITECTURAS}
    jer = jerarquia(datos)
    print("\n  Jerarquia de seleccion sobre el subconjunto independiente:")
    for t in jer["traza"]:
        print(f"    {t}")
    print(f"    -> {NOMBRE.get(jer['seleccionada'], 'empate sin resolver')}")

    titulo("4. ANALISIS DE SENSIBILIDAD (descriptivos)")
    for a in ARQUITECTURAS:
        r = res[a]["sensibilidad"]
        lo, hi = r["ic95_delta_pais_sin_obs_parcial"]
        print(f"  {NOMBRE[a]:<20} Δ_pais sin {OBS_PARCIAL}: {r['delta_pais_sin_obs_parcial']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
              f" (EC-ae {r['sens_ec_ae_sin_obs_parcial']:.3f}, n={r['n_ec_ae_sin_obs_parcial']})   "
              f"sens I-ae2 observadores nuevos: {r['sens_iae2_observadores_nuevos']} (n={r['n_observadores_nuevos']}) "
              f"/ de la Fase 3: {r['sens_iae2_observadores_fase3']}")
    print("\n  Cinco corridas (media ± DE): " + "; ".join(
        f"{NOMBRE[a]} sens I-ae2 {res[a]['cinco_corridas']['sens_iae2']['media']:.3f} ± "
        f"{res[a]['cinco_corridas']['sens_iae2']['de']:.3f}, Δ_pais {res[a]['cinco_corridas']['delta_pais']['media']:+.3f}"
        for a in ARQUITECTURAS))

    for i, f in enumerate(iae2):
        casos.append({"archivo": f["archivo"], "observacion": f["observacion"], "autor": f.get("autor", ""),
                      "observador_en_fase3": f.get("observador_en_fase3", ""), "lugar": f.get("lugar", ""),
                      **{NOMBRE[a]: CLASES[PN[a, medianas[a]][i]][6:] for a in ARQUITECTURAS},
                      **{f"prob_albopictus_{a}": round(PROBN[a, medianas[a]][i], 4) for a in ARQUITECTURAS}})
    escribir_csv(sal / "anexo3_casos.csv", casos)
    guardar_json(sal / "anexo3.json", {"anexo3_sha256": sha, "criterios": {
        "pais": f"Δ_pais ≥ {UMBRAL} (o ≤ -{UMBRAL}) con IC sin 0", "descarga": f"Δ_descarga ≥ {UMBRAL} con IC sin 0",
        "atajo": "tasa de prediccion aegypti > 0,5 en I-ae2 y en I-al"},
        "por_arquitectura": res, "jerarquia_inat_independiente": {"datos": datos, **jer}})
    reporte = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo3_sha256": sha, "corrida_mediana": medianas,
               "replicas": args.replicas, "semilla": args.semilla,
               "resultados": {a: {"sens_iae2": res[a]["sens_iae2"], "delta_pais": res[a]["delta_pais"],
                                  "ic95_delta_pais": res[a]["ic95_delta_pais"], "resultado_pais": res[a]["resultado_pais"],
                                  "delta_descarga": res[a]["delta_descarga"],
                                  "resultado_descarga": res[a]["resultado_descarga"],
                                  "macro_f1_inat_indep": res[a]["inat_independiente"]["macro_f1"],
                                  "atajo_confirmado": res[a]["inat_independiente"]["atajo_confirmado"]}
                              for a in ARQUITECTURAS},
               "jerarquia_inat_independiente": jer["seleccionada"],
               "duracion_min": round((time.time() - t_ini) / 60, 1)}
    guardar_json(sal / "reporte_anexo3.json", reporte)
    print(f"\n  Reporte: {sal / 'reporte_anexo3.json'}   ({reporte['duracion_min']} min)")


if __name__ == "__main__":
    main()
