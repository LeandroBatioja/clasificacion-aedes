"""
============================================================
 ANEXO 5 - EVALUACION: ETIQUETAS (V), FUENTE (G), FUENTES NO
 VISTAS (F1, F2) Y BOOTSTRAP POR OBSERVADOR (O)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Aplica fase2/protocolo_evaluacion_anexo5.md v1.0 con su Enmienda 1
 (fase2/protocolo_evaluacion_anexo5_enmienda1.md).
 No entrena: usa los 20 modelos originales (O, Fase 5) y los 20
 balanceados (B, Anexo 4) y sus predicciones guardadas; solo
 predice las imagenes nuevas de GBIF (F1 y F2).

 REQUISITOS
   - fase7/anexo5/verificacion/revision.csv con la columna
     "decision" completa (aegypti / albopictus / indeterminable)
   - fase7/anexo5/gbif/conjunto_F1.csv y conjunto_F2.csv (--aplicar)
   - pip install reverse_geocoder   (pais de cada observacion de I-al)

 USO (desde ~/Imagenes/tesis)
   python fase7/evaluar_anexo5.py --solo-verificar
   python -u fase7/evaluar_anexo5.py | tee fase7/anexo5/log_anexo5.txt
============================================================
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "fase6"))
sys.path.insert(0, str(AQUI.parent / "fase4"))

from evaluar import (NOMBRE, SEMILLAS, CORTO, leer_csv, escribir_csv, guardar_json, r4, titulo,  # noqa: E402
                     macro_f1_rapido, ic, replicas_bootstrap, cargar_modelo, transformacion, predecir)
from evaluar_tutor import sens, bal_acc, sha256  # noqa: E402

ANEXO5_SHA = "94a32d4dc1c1288ac188faf2874679526bc3a0fb81de7d6b562dc66090c5c360"
ENMIENDA1_SHA = "1469bbf8805510d7ae058e0b6059183288e7b495450bc3670eae437b2bfb2903"
EUROPA = set("AL AD AT BY BE BA BG HR CZ DK EE FI FR DE GR HU IS IE IT XK LV LI LT LU MT MD MC ME NL MK NO PL "
             "PT RO SM RS SK SI ES SE CH UA GB VA FO GI IM JE GG AX SJ".split())
NO_EUROPA = {"TR", "CY", "GE", "AM", "AZ", "KZ"}
DEC = {"aegypti": "aedes_aegypti", "ae": "aedes_aegypti", "aedes_aegypti": "aedes_aegypti",
       "albopictus": "aedes_albopictus", "al": "aedes_albopictus", "aedes_albopictus": "aedes_albopictus",
       "indeterminable": "ind", "ind": "ind", "i": "ind"}


def europeo(cc, lon):
    if cc in NO_EUROPA:
        return False
    if cc == "RU":
        try:
            return float(lon) < 60
        except (TypeError, ValueError):
            return False
    return cc in EUROPA


def reps_obs(autores, R, semilla, estratos=None):
    """Replicas de bootstrap por observador (estratificadas si se indica)."""
    autores = np.asarray(autores)
    estratos = np.zeros(len(autores), int) if estratos is None else np.asarray(estratos)
    rnd = np.random.default_rng(semilla)
    grupos = []
    for e in np.unique(estratos):
        idx_e = np.where(estratos == e)[0]
        por = {}
        for i in idx_e:
            por.setdefault(autores[i], []).append(i)
        grupos.append([np.array(v) for v in por.values()])
    out = []
    for _ in range(R):
        partes = []
        for g in grupos:
            sel = rnd.integers(0, len(g), len(g))
            partes += [g[j] for j in sel]
        out.append(np.concatenate(partes) if partes else np.array([], int))
    return out


def sens_r(y, p, c, idx):
    m = y[idx] == c
    return float(np.mean(p[idx][m] == c)) if m.any() else np.nan


def f3(x):
    return "  —  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fic(lo, hi, signo=False):
    if lo is None or (isinstance(lo, float) and np.isnan(lo)):
        return "[—]"
    f = (lambda v: f"{v:+.3f}") if signo else (lambda v: f"{v:.3f}")
    return f"[{f(lo)}, {f(hi)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo5.md")
    ap.add_argument("--enmienda", default="fase2/protocolo_evaluacion_anexo5_enmienda1.md")
    ap.add_argument("--particion", default="fase3/particion")
    ap.add_argument("--salida", default="fase7/anexo5")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--solo-verificar", action="store_true")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.hilos)
    from entrenar import ARQUITECTURAS, CLASES

    sal = Path(args.salida)
    titulo("ANEXO 5 - ETIQUETAS, FUENTE Y FUENTES NO VISTAS")
    sha = sha256(args.anexo)
    print(f"  Anexo 5: {sha} {'(coincide)' if sha == ANEXO5_SHA else '(NO COINCIDE)'}")
    R, S = args.replicas, args.semilla
    D = {"O": Path("fase5/definitivas"), "B": Path("fase7/mitigacion/definitivas")}
    problemas = []
    if sha != ANEXO5_SHA:
        problemas.append("la huella del Anexo 5 no coincide")
    sha_e = sha256(args.enmienda) if Path(args.enmienda).exists() else None
    print(f"  Enmienda 1: {sha_e} {'(coincide)' if sha_e == ENMIENDA1_SHA else '(NO COINCIDE o falta)'}")
    if sha_e != ENMIENDA1_SHA:
        problemas.append("la huella de la Enmienda 1 no coincide (o falta el archivo en fase2/)")

    # ---------- datos ----------
    prueba = [f for f in leer_csv(Path(args.particion) / "particion.csv") if f["subconjunto"] == "prueba"]
    for f in prueba:
        f["estrato"] = f"{CORTO[f['origen']]}-{CORTO[f['especie']]}"
    ial = leer_csv("fase6/tutor/inat_albopictus/conjunto_I-al.csv")
    iae2 = leer_csv("fase6/anexo3/inat_aegypti/conjunto_I-ae2.csv")
    proc_ial = {r["archivo"]: r for r in leer_csv("fase6/tutor/inat_albopictus/procedencia.csv")}
    rev_p, clave_p = sal / "verificacion" / "revision.csv", sal / "verificacion" / "clave.csv"
    gb = sal / "gbif"
    F = {p: leer_csv(gb / f"conjunto_{p}.csv") if (gb / f"conjunto_{p}.csv").exists() else None for p in ("F1", "F2")}
    if not rev_p.exists() or not clave_p.exists():
        problemas.append("falta la verificacion (preparar_verificacion.py)")
    else:
        rev = leer_csv(rev_p)
        sin = [r["codigo"] for r in rev if r["decision"].strip().lower() not in DEC]
        if sin:
            problemas.append(f"revision.csv: {len(sin)} codigos sin decision valida (p. ej. {sin[:5]})")
    for p, v in F.items():
        if v is None:
            problemas.append(f"falta {gb / f'conjunto_{p}.csv'} (preparar_gbif.py --aplicar)")
    try:
        import reverse_geocoder  # noqa: F401
    except ImportError:
        problemas.append("falta el paquete reverse_geocoder: pip install reverse_geocoder")
    med = {}
    for t, d in D.items():
        if not (d / "resumen_definitivas.json").exists():
            problemas.append(f"falta {d / 'resumen_definitivas.json'}")
        else:
            res = json.load(open(d / "resumen_definitivas.json", encoding="utf-8"))
            med[t] = {a: int(res["estadisticos"][a]["semilla_corrida_mediana"]) for a in ARQUITECTURAS}
        falt = [f"{a}/{s}" for a in ARQUITECTURAS for s in SEMILLAS if not (d / a / f"semilla_{s}" / "modelo.pt").exists()]
        if falt:
            problemas.append(f"faltan modelos {t}: {falt[:4]}...")
    print(f"  Prueba: {len(prueba)}   I-al: {len(ial)}   I-ae2: {len(iae2)}   "
          f"F1: {len(F['F1'] or [])}   F2: {len(F['F2'] or [])}")
    if problemas:
        print("\n  PROBLEMAS:\n   - " + "\n   - ".join(problemas))
        sys.exit(1)
    print("  Corridas medianas O: " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in med["O"].items()))
    print("  Corridas medianas B: " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in med["B"].items()))
    if args.solo_verificar:
        print("\n  Verificacion correcta: se puede ejecutar.")
        return

    # ---------- predicciones guardadas (prueba, I-al, I-ae2) ----------
    P = {}
    k_ial, k_iae2 = [f["archivo"] for f in ial], [f["archivo"] for f in iae2]
    for a in ARQUITECTURAS:
        for s in SEMILLAS:
            fp = {(r["especie"], r["id"]): r for r in leer_csv(f"fase6/predicciones/{a}/semilla_{s}.csv")
                  if r["conjunto"] == "prueba"}
            P["O", a, s, "prueba"] = np.array([CLASES.index(fp[f["especie"], f["nombre_destino"]]["prediccion"]) for f in prueba])
            fi = {r["archivo"]: r for r in leer_csv(f"fase6/tutor/predicciones/{a}/semilla_{s}.csv")}
            P["O", a, s, "I-al"] = np.array([CLASES.index(fi[k]["prediccion"]) for k in k_ial])
            fn = {r["archivo"]: r for r in leer_csv(f"fase6/anexo3/predicciones/{a}/semilla_{s}.csv")}
            P["O", a, s, "I-ae2"] = np.array([CLASES.index(fn[k]["prediccion"]) for k in k_iae2])
            fb = leer_csv(f"fase7/mitigacion/predicciones/{a}/semilla_{s}.csv")
            for c, claves in (("prueba", [f["nombre_destino"] for f in prueba]), ("I-al", k_ial), ("I-ae2", k_iae2)):
                d = {r["id"]: r for r in fb if r["conjunto"] == c}
                P["B", a, s, c] = np.array([CLASES.index(d[k]["prediccion"]) for k in claves])

    # ---------- predicciones nuevas: F1 y F2 (40 modelos) ----------
    titulo("1. PREDICCIONES SOBRE F1 Y F2 (40 modelos)")
    cache = gb / "cache_512"
    rutas = {p: [cache / (Path(f["archivo"]).stem + ".jpg") for f in F[p]] for p in F}
    claves = {p: [f["archivo"] for f in F[p]] for p in F}
    for t in ("O", "B"):
        for a in ARQUITECTURAS:
            for s in SEMILLAS:
                dp = sal / "predicciones" / t / a / f"semilla_{s}.csv"
                if dp.exists():
                    fl = leer_csv(dp)
                    if all(sum(r["conjunto"] == p for r in fl) == len(claves[p]) for p in F):
                        for p in F:
                            d = {r["id"]: r for r in fl if r["conjunto"] == p}
                            P[t, a, s, p] = np.array([CLASES.index(d[k]["prediccion"]) for k in claves[p]])
                        continue
                t0 = time.time()
                modelo, mean, std = cargar_modelo(a, D[t] / a / f"semilla_{s}" / "modelo.pt")
                tf = transformacion(mean, std)
                filas = []
                for p in F:
                    pp, pr = predecir(modelo, rutas[p], tf)
                    P[t, a, s, p] = np.array(pp)
                    filas += [{"conjunto": p, "id": k, "prediccion": CLASES[q], "prob_albopictus": round(v, 5)}
                              for k, q, v in zip(claves[p], pp, pr)]
                escribir_csv(dp, filas)
                print(f"  {t} {NOMBRE[a]:<18} semilla {s} ({time.time() - t0:.0f} s)", flush=True)
                del modelo

    y_t = np.array([CLASES.index(f["especie"]) for f in prueba])
    est = np.array([f["estrato"] for f in prueba])
    reps_t = replicas_bootstrap([(f["especie"], f["grupo"]) for f in prueba], list(est), R, S)
    aut_ial = [f.get("autor") or f"obs_{f['observacion']}" for f in ial]
    aut_iae2 = [f.get("autor") or f"obs_{f['observacion']}" for f in iae2]
    resultado = {}

    # ================= V: verificacion de etiquetas =================
    titulo("2. VERIFICACION CIEGA DE ETIQUETAS (V)")
    clave = {r["codigo"]: r for r in leer_csv(clave_p)}
    revis = {r["codigo"]: DEC[r["decision"].strip().lower()] for r in leer_csv(rev_p)}
    pos = {"I-al": {k: i for i, k in enumerate(k_ial)}, "I-ae2": {k: i for i, k in enumerate(k_iae2)}}
    resV = {}
    for g, esp, aut in (("I-al", "aedes_albopictus", aut_ial), ("I-ae2", "aedes_aegypti", aut_iae2)):
        filas = [c for c in clave.values() if c["grupo"] == g]
        cat = Counter("confirmada" if revis[c["codigo"]] == esp else "indeterminable" if revis[c["codigo"]] == "ind"
                      else "discrepante" for c in filas)
        idx60 = np.array([pos[g][c["archivo"]] for c in filas])
        conf = np.array([pos[g][c["archivo"]] for c in filas if revis[c["codigo"]] == esp])
        cls = CLASES.index(esp)
        aut = np.asarray(aut)
        print(f"\n  {g} ({len(filas)} imagenes): confirmadas {cat['confirmada']}, discrepantes {cat['discrepante']} "
              f"({cat['discrepante'] / len(filas):.0%}), indeterminables {cat['indeterminable']}")
        print(f"  {'Arquitectura':<20}{'':>3}{'sens 60':>9}{'sens conf.':>12}{'IC 95 % (obs.)':>20}{'dif.':>8}"
              f"{'sens total':>12}")
        resV[g] = {"n": len(filas), **cat, "por_arquitectura": {}}
        for a in ARQUITECTURAS:
            for t in ("O", "B"):
                pr = P[t, a, med[t][a], g]
                s60 = float(np.mean(pr[idx60] == cls))
                sc = float(np.mean(pr[conf] == cls)) if len(conf) else np.nan
                stot = float(np.mean(pr == cls))
                rp = reps_obs(aut[conf], R, S) if len(conf) else []
                lo, hi = ic([float(np.mean(pr[conf][r] == cls)) for r in rp]) if len(conf) else (None, None)
                print(f"  {NOMBRE[a] if t == 'O' else '':<20}{t:>3}{s60:>9.3f}{f3(sc):>12}{fic(lo, hi):>20}"
                      f"{sc - s60:>+8.3f}{stot:>12.3f}")
                resV[g]["por_arquitectura"][f"{a}|{t}"] = {"sens_60": r4(s60), "sens_confirmadas": r4(sc),
                                                          "ic95": [r4(lo), r4(hi)], "dif": r4(sc - s60),
                                                          "sens_grupo_completo": r4(stot)}
        disc = cat["discrepante"] / len(filas)
        difmax = max(abs(v["dif"]) for v in resV[g]["por_arquitectura"].values())
        resV[g]["criterio"] = {"etiquetas_explican": difmax >= 0.05, "limitacion_discrepantes": disc > 0.10}
        print(f"  Criterio: {'las etiquetas NO explican el resultado' if difmax < 0.05 else 'diferencia >= 0,05 en alguna arquitectura'}"
              f" (max |dif| {difmax:.3f}); discrepantes {'> 10 %: LIMITACION' if disc > 0.10 else '<= 10 %'}")
    resultado["V"] = resV

    # ================= G: fuente y geografia =================
    titulo("3. FUENTE Y GEOGRAFIA (G): EUROPA FRENTE AL RESTO")
    import reverse_geocoder as rg
    coords = []
    for f in ial:
        p = proc_ial.get(f["archivo"], {})
        try:
            coords.append((float(p.get("lat")), float(p.get("lon"))))
        except (TypeError, ValueError):
            coords.append(None)
    validos = [c for c in coords if c]
    cc = iter([r["cc"] for r in rg.search(validos, mode=1)]) if validos else iter([])
    pais = [next(cc) if c else "" for c in coords]
    eu_ial = np.array([europeo(p, c[1] if c else None) for p, c in zip(pais, coords)])
    resG = {"I-al": {"n_europa": int(eu_ial.sum()), "n_resto": int((~eu_ial).sum()),
                     "paises_europa": dict(Counter(p for p, e in zip(pais, eu_ial) if e).most_common()),
                     "paises_resto": dict(Counter(p for p, e in zip(pais, eu_ial) if not e).most_common(15))}}
    print(f"  I-al: Europa {eu_ial.sum()}  resto {(~eu_ial).sum()}  (paises europeos: "
          + ", ".join(f"{k} {v}" for k, v in list(resG['I-al']['paises_europa'].items())[:10]) + ")")
    f2 = F["F2"]
    al2 = np.array([f["especie"] == "aedes_albopictus" for f in f2])
    eu_f2 = np.array([europeo(f["pais"], f["lon"]) for f in f2])
    aut_f2 = np.array([f["autor"].strip().lower() or f"occ_{f['ocurrencia']}" for f in f2])
    resG["F2"] = {"n_europa": int((eu_f2 & al2).sum()), "n_resto": int((~eu_f2 & al2).sum())}
    print(f"  F2 (albopictus): Europa {(eu_f2 & al2).sum()}  resto {(~eu_f2 & al2).sum()}")
    print(f"\n  {'Grupo':<8}{'Arquitectura':<20}{'':>3}{'sens Europa':>13}{'sens resto':>12}{'Δ_geo (IC 95 %, obs.)':>30}")
    for g, eu, aut, mask, cls in (("I-al", eu_ial, np.asarray(aut_ial), np.ones(len(ial), bool), 1),
                                  ("F2", eu_f2, aut_f2, al2, 1)):
        idx = np.where(mask)[0]
        rp = reps_obs(aut[idx], R, S + 3, estratos=eu[idx].astype(int))
        resG[g]["por_arquitectura"] = {}
        for a in ARQUITECTURAS:
            for t in ("O", "B"):
                pr = P[t, a, med[t][a], g][idx]
                e = eu[idx]
                se = float(np.mean(pr[e] == cls)) if e.any() else np.nan
                sr = float(np.mean(pr[~e] == cls)) if (~e).any() else np.nan
                b = []
                for r in rp:
                    ee = e[r]
                    if ee.any() and (~ee).any():
                        b.append(float(np.mean(pr[r][ee] == cls)) - float(np.mean(pr[r][~ee] == cls)))
                lo, hi = ic(b) if b else (None, None)
                dg = se - sr
                print(f"  {g:<8}{NOMBRE[a] if t == 'O' else '':<20}{t:>3}{f3(se):>13}{f3(sr):>12}"
                      f"{dg:>+12.3f} {fic(lo, hi, True):>17}")
                resG[g]["por_arquitectura"][f"{a}|{t}"] = {"sens_europa": r4(se), "sens_resto": r4(sr),
                                                          "delta_geo": r4(dg), "ic95": [r4(lo), r4(hi)]}
        desc = resG[g]["n_europa"] < 20 or resG[g]["n_resto"] < 20
        resG[g]["solo_descriptivo"] = desc
    crit = []
    for a in ARQUITECTURAS:
        v = resG["I-al"]["por_arquitectura"][f"{a}|O"]
        geo = v["delta_geo"] >= 0.10 and v["ic95"][0] is not None and v["ic95"][0] > 0
        crit.append(f"    {NOMBRE[a]:<20} sens(I-al Europa) O {v['sens_europa']:.3f}: "
                    f"{'atajo NO explicado solo por geografia' if v['sens_europa'] < 0.5 else 'Europa >= 0,5'}; "
                    f"region {'CONTRIBUYE' if geo else 'sin evidencia de contribucion'}"
                    + (" (descriptivo: grupo < 20)" if resG['I-al']['solo_descriptivo'] else ""))
        resG["I-al"]["por_arquitectura"][f"{a}|O"]["region_contribuye"] = geo
    print("\n  Criterios (anexo 5, 3):\n" + "\n".join(crit))
    resultado["G"] = resG

    # ================= F1 y F2 =================
    titulo("4. FUENTES QUE NINGUN MODELO VIO")
    resF = {}
    f1 = F["F1"]
    y1 = np.array([CLASES.index(f["especie"]) for f in f1])
    n1 = Counter(f["especie"] for f in f1)
    rep1 = []
    rnd = np.random.default_rng(S + 5)
    for _ in range(R):
        rep1.append(np.concatenate([rnd.choice(np.where(y1 == c)[0], (y1 == c).sum()) for c in (0, 1) if (y1 == c).any()]))
    desc1 = min(n1.get("aedes_aegypti", 0), n1.get("aedes_albopictus", 0)) < 30
    print(f"  F1 iBOL: aegypti {n1['aedes_aegypti']}, albopictus {n1['aedes_albopictus']}"
          + ("  (DESCRIPTIVO: menos de 30 de una especie)" if desc1 else ""))
    print(f"  {'Arquitectura':<20}{'':>3}{'Macro F1':>10}{'sens ae':>9}{'sens al':>9}{'ae como ae':>12}{'al como ae':>12}"
          f"{'dif. macro F1 B-O (IC)':>30}")
    resF["F1"] = {"n": dict(n1), "solo_descriptivo": desc1, "por_arquitectura": {}}
    for a in ARQUITECTURAS:
        pO, pB = P["O", a, med["O"][a], "F1"], P["B", a, med["B"][a], "F1"]
        dif = macro_f1_rapido(y1, pB) - macro_f1_rapido(y1, pO)
        lo, hi = ic([macro_f1_rapido(y1[r], pB[r]) - macro_f1_rapido(y1[r], pO[r]) for r in rep1])
        for t, pr in (("O", pO), ("B", pB)):
            m = {"macro_f1": macro_f1_rapido(y1, pr), "sens_ae": sens(y1, pr, 0), "sens_al": sens(y1, pr, 1),
                 "bal_acc": bal_acc(y1, pr), "tasa_ae_en_ae": float(np.mean(pr[y1 == 0] == 0)) if (y1 == 0).any() else np.nan,
                 "tasa_ae_en_al": float(np.mean(pr[y1 == 1] == 0)) if (y1 == 1).any() else np.nan}
            resF["F1"]["por_arquitectura"][f"{a}|{t}"] = {k: r4(v) for k, v in m.items()}
            extra = f"{dif:>+12.3f} {fic(lo, hi, True):>17}" if t == "B" else ""
            print(f"  {NOMBRE[a] if t == 'O' else '':<20}{t:>3}{m['macro_f1']:>10.3f}{f3(m['sens_ae']):>9}"
                  f"{f3(m['sens_al']):>9}{f3(m['tasa_ae_en_ae']):>12}{f3(m['tasa_ae_en_al']):>12}{extra}")
        resF["F1"]["por_arquitectura"][f"{a}|dif"] = {"dif_macro_f1": r4(dif), "ic95": [r4(lo), r4(hi)],
            "veredicto": ("mejora" if dif >= 0.05 and lo > 0 else "perdida" if dif <= -0.05 and hi < 0 else "sin cambio")}
    # F2
    idx2 = np.where(al2)[0]
    rp2 = reps_obs(aut_f2[idx2], R, S + 7)
    n_ae2 = int((~al2).sum())
    print(f"\n  F2 ciudadanas: albopictus {len(idx2)} ({len(set(aut_f2[idx2]))} observadores), aegypti {n_ae2} (descriptivo)")
    print(f"  {'Arquitectura':<20}{'sens al O':>11}{'sens al B':>11}{'ΔF2 (IC 95 %, obs.)':>30}{'al como ae O/B':>18}{'sens ae O/B':>15}")
    resF["F2"] = {"n_albopictus": len(idx2), "n_aegypti": n_ae2, "por_arquitectura": {}}
    for a in ARQUITECTURAS:
        pO, pB = P["O", a, med["O"][a], "F2"], P["B", a, med["B"][a], "F2"]
        sO, sB = float(np.mean(pO[idx2] == 1)), float(np.mean(pB[idx2] == 1))
        lo, hi = ic([float(np.mean(pB[idx2][r] == 1)) - float(np.mean(pO[idx2][r] == 1)) for r in rp2])
        d = sB - sO
        aeO = float(np.mean(pO[~al2] == 0)) if n_ae2 else np.nan
        aeB = float(np.mean(pB[~al2] == 0)) if n_ae2 else np.nan
        ver = "MEJORA FUERA DE INATURALIST" if d >= 0.10 and lo > 0 else "mejora no demostrada fuera de iNaturalist"
        print(f"  {NOMBRE[a]:<20}{sO:>11.3f}{sB:>11.3f}{d:>+13.3f} {fic(lo, hi, True):>17}"
              f"{1 - sO:>9.3f}/{1 - sB:.3f}{f3(aeO):>9}/{f3(aeB)}")
        resF["F2"]["por_arquitectura"][a] = {"sens_al_O": r4(sO), "sens_al_B": r4(sB), "delta_F2": r4(d),
                                             "ic95": [r4(lo), r4(hi)], "veredicto": ver,
                                             "atajo_O": 1 - sO > 0.5, "atajo_B": 1 - sB > 0.5,
                                             "sens_ae_O": r4(aeO), "sens_ae_B": r4(aeB)}
    print("\n  Criterios (anexo 5, 4.3):")
    for a in ARQUITECTURAS:
        v, w = resF["F2"]["por_arquitectura"][a], resF["F1"]["por_arquitectura"][f"{a}|dif"]
        print(f"    {NOMBRE[a]:<20} F2: {v['veredicto']}; atajo en F2: O {'SI' if v['atajo_O'] else 'no'} / "
              f"B {'SI' if v['atajo_B'] else 'no'};  F1 (B-O): {w['veredicto']}"
              + (" (descriptivo)" if desc1 else ""))
    # cinco corridas
    for a in ARQUITECTURAS:
        for t in ("O", "B"):
            f1s = [macro_f1_rapido(y1, P[t, a, s, "F1"]) for s in SEMILLAS]
            f2s = [float(np.mean(P[t, a, s, "F2"][idx2] == 1)) for s in SEMILLAS]
            resF.setdefault("cinco_corridas", {})[f"{a}|{t}"] = {
                "F1_macro_f1": [r4(np.mean(f1s)), r4(np.std(f1s, ddof=1))],
                "F2_sens_al": [r4(np.mean(f2s)), r4(np.std(f2s, ddof=1))]}
    print("\n  Cinco corridas (media ± DE): " + "; ".join(
        f"{NOMBRE[a]} F1 {resF['cinco_corridas'][f'{a}|O']['F1_macro_f1'][0]:.3f}/{resF['cinco_corridas'][f'{a}|B']['F1_macro_f1'][0]:.3f}, "
        f"F2 {resF['cinco_corridas'][f'{a}|O']['F2_sens_al'][0]:.3f}/{resF['cinco_corridas'][f'{a}|B']['F2_sens_al'][0]:.3f}"
        for a in ARQUITECTURAS) + "  (O/B)")
    resultado["F"] = resF

    # ================= O: bootstrap por observador =================
    titulo("5. BOOTSTRAP POR OBSERVADOR (analisis de sensibilidad)")
    ro_al = reps_obs(aut_ial, R, S + 11)
    ro_ae = reps_obs(aut_iae2, R, S + 13)
    y_ind = np.concatenate([np.zeros(len(iae2), int), np.ones(len(ial), int)])
    mMal, mIae = est == "M-al", est == "I-ae"
    def sm(p, mask, c, rt):
        mm = mask[rt]
        return float(np.mean(p[rt][mm] == c)) if mm.any() else np.nan
    resO = {}
    print(f"  {'Arquitectura':<20}{'medida':<26}{'valor':>8}{'IC por observador':>24}{'criterio':>14}")
    for a in ARQUITECTURAS:
        O = {c: P["O", a, med["O"][a], c] for c in ("prueba", "I-al", "I-ae2")}
        B = {c: P["B", a, med["B"][a], c] for c in ("prueba", "I-al", "I-ae2")}
        def f1ind(X, ra, re_):
            return macro_f1_rapido(np.concatenate([y_ind[:len(iae2)][re_], y_ind[len(iae2):][ra]]),
                                   np.concatenate([X["I-ae2"][re_], X["I-al"][ra]]))
        todo_al, todo_ae = np.arange(len(ial)), np.arange(len(iae2))
        med_ = {
            "sens(I-al)": (float(np.mean(O["I-al"] == 1)), [float(np.mean(O["I-al"][r] == 1)) for r in ro_al], None),
            "Δ_plataforma": (float(np.mean(O["prueba"][mMal] == 1)) - float(np.mean(O["I-al"] == 1)),
                             [sm(O["prueba"], mMal, 1, rt) - float(np.mean(O["I-al"][ra] == 1)) for rt, ra in zip(reps_t, ro_al)],
                             ("ge", 0.05)),
            "sens(I-ae2)": (float(np.mean(O["I-ae2"] == 0)), [float(np.mean(O["I-ae2"][r] == 0)) for r in ro_ae], None),
            "Δ_descarga": (float(np.mean(O["prueba"][mIae] == 0)) - float(np.mean(O["I-ae2"] == 0)),
                           [sm(O["prueba"], mIae, 0, rt) - float(np.mean(O["I-ae2"][re_] == 0)) for rt, re_ in zip(reps_t, ro_ae)],
                           ("ge", 0.05)),
            "macro F1 iNat indep. (O)": (f1ind(O, todo_al, todo_ae), [f1ind(O, ra, re_) for ra, re_ in zip(ro_al, ro_ae)], None),
            "R (Anexo 4)": ((float(np.mean(O["prueba"][mMal] == 1)) - float(np.mean(O["I-al"] == 1)))
                            - (float(np.mean(B["prueba"][mMal] == 1)) - float(np.mean(B["I-al"] == 1))),
                            [(sm(O["prueba"], mMal, 1, rt) - float(np.mean(O["I-al"][ra] == 1)))
                             - (sm(B["prueba"], mMal, 1, rt) - float(np.mean(B["I-al"][ra] == 1))) for rt, ra in zip(reps_t, ro_al)],
                            ("ge", 0.10)),
            "ΔI (Anexo 4)": (float(np.mean(B["I-al"] == 1)) - float(np.mean(O["I-al"] == 1)),
                             [float(np.mean(B["I-al"][r] == 1)) - float(np.mean(O["I-al"][r] == 1)) for r in ro_al], ("gt", 0.0)),
            "dif. macro F1 indep. (A4)": (f1ind(B, todo_al, todo_ae) - f1ind(O, todo_al, todo_ae),
                                          [f1ind(B, ra, re_) - f1ind(O, ra, re_) for ra, re_ in zip(ro_al, ro_ae)], ("gt", 0.0)),
        }
        resO[a] = {}
        for k, (v, b, cr) in med_.items():
            lo, hi = ic(b)
            ok = None
            if cr:
                ok = (v >= cr[1] if cr[0] == "ge" else v > cr[1]) and lo is not None and lo > 0
            resO[a][k] = {"valor": r4(v), "ic95_observador": [r4(lo), r4(hi)], "cumple_con_ic_observador": ok}
            print(f"  {NOMBRE[a] if k == 'sens(I-al)' else '':<20}{k:<26}{v:>+8.3f}{fic(lo, hi, True):>24}"
                  f"{('' if ok is None else ('cumple' if ok else 'NO cumple')):>14}")
    print("\n  Veredictos con IC por observador (compare con los registrados en los Anexos 2, 3 y 4;\n"
          "  si alguno difiere, se informa):")
    for a in ARQUITECTURAS:
        v = resO[a]
        a2 = ("atajo por plataforma" if v["sens(I-al)"]["valor"] < 0.5 else
              "senal de dependencia" if v["Δ_plataforma"]["cumple_con_ic_observador"] else "sin evidencia")
        a3 = "ventaja de la prueba" if v["Δ_descarga"]["cumple_con_ic_observador"] else "sin evidencia de ventaja"
        r_, i_, f_ = (v[k]["cumple_con_ic_observador"] for k in ("R (Anexo 4)", "ΔI (Anexo 4)", "dif. macro F1 indep. (A4)"))
        a4 = ("mitigacion efectiva" if r_ and i_ and f_ else "sesgo desplazado" if r_ and i_ else
              "brecha reducida sin mejora en iNaturalist" if r_ else "sin evidencia de mitigacion")
        resO[a]["veredictos"] = {"anexo2": a2, "anexo3_descarga": a3, "anexo4": a4}
        print(f"    {NOMBRE[a]:<20} Anexo 2: {a2};  Anexo 3: {a3};  Anexo 4: {a4}")
    resultado["O"] = resO

    guardar_json(sal / "anexo5.json", {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo5_sha256": sha,
                                       "enmienda1_sha256": sha_e, "replicas": R, "semilla": S, "medianas": med, **resultado})
    print(f"\n  Resultados: {sal / 'anexo5.json'}")


if __name__ == "__main__":
    main()
