"""
============================================================
 ANEXO 6 - SEGUNDO REVISOR, COTAS POR ETIQUETA Y AUC
============================================================
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Aplica fase2/protocolo_evaluacion_anexo6.md v1.0, sin cambios.
   R2: kappa entre revisores, acuerdo con la etiqueta, sensibilidad
       con las confirmadas por ambos y cotas de peor/mejor caso.
   M : AUC ROC y tasa de prediccion de Ae. aegypti en iBOL (364)
       y en el subconjunto independiente de iNaturalist (524), O y B.
 No entrena. Vuelve a predecir los 20 modelos O sobre las 524
 imagenes (las predicciones guardadas no tenian probabilidades).

 USO (desde ~/Imagenes/tesis)
   python -u fase7/evaluar_anexo6.py --solo-M | tee fase7/anexo6/log_anexo6_M.txt
   python -u fase7/evaluar_anexo6.py | tee fase7/anexo6/log_anexo6.txt   (con revision_R2.csv)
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
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "fase6"))
sys.path.insert(0, str(AQUI.parent / "fase4"))
from evaluar import (NOMBRE, SEMILLAS, leer_csv, escribir_csv, guardar_json, r4, titulo, ic,  # noqa: E402
                     cargar_modelo, transformacion, predecir)
from evaluar_tutor import sha256, reps_imagen_estratificado  # noqa: E402
from evaluar_anexo5 import reps_obs, DEC  # noqa: E402

ANEXO6_SHA = "02b88f03cc94f3185ed4730cd5be635591709e0e7d623df6258a94968c58ea0e"
CAT = ["aedes_aegypti", "aedes_albopictus", "ind"]


def kappa(a, b, cats):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return np.nan
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def f3(x):
    return "  —  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fic(t, signo=False):
    lo, hi = t
    if lo is None or (isinstance(lo, float) and np.isnan(lo)):
        return "[—]"
    f = (lambda v: f"{v:+.3f}") if signo else (lambda v: f"{v:.3f}")
    return f"[{f(lo)}, {f(hi)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo6.md")
    ap.add_argument("--salida", default="fase7/anexo6")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--solo-M", action="store_true", help="solo la parte M (sin el segundo revisor)")
    ap.add_argument("--solo-verificar", action="store_true")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.hilos)
    from entrenar import ARQUITECTURAS, CLASES

    R, S, sal = args.replicas, args.semilla, Path(args.salida)
    titulo("ANEXO 6 - SEGUNDO REVISOR, COTAS POR ETIQUETA Y AUC")
    sha = sha256(args.anexo)
    print(f"  Anexo 6: {sha} {'(coincide)' if sha == ANEXO6_SHA else '(NO COINCIDE)'}")
    problemas = [] if sha == ANEXO6_SHA else ["la huella del Anexo 6 no coincide"]
    D = {"O": Path("fase5/definitivas"), "B": Path("fase7/mitigacion/definitivas")}
    med = {}
    for t, d in D.items():
        try:
            res = json.load(open(d / "resumen_definitivas.json", encoding="utf-8"))
            med[t] = {a: int(res["estadisticos"][a]["semilla_corrida_mediana"]) for a in ARQUITECTURAS}
        except OSError:
            problemas.append(f"falta {d / 'resumen_definitivas.json'}")
    ver = Path("fase7/anexo5/verificacion")
    r2p = sal / "revision_R2.csv"
    if not args.solo_M:
        if not r2p.exists():
            problemas.append(f"falta {r2p} (o use --solo-M)")
        else:
            sin = [r["codigo"] for r in leer_csv(r2p) if r["decision"].strip().lower() not in DEC]
            if len(leer_csv(r2p)) != 120 or sin:
                problemas.append(f"revision_R2.csv incompleta: {len(sin)} sin decision valida (p. ej. {sin[:5]})")
    tut, a3 = Path("fase6/tutor"), Path("fase6/anexo3")
    ial = leer_csv(tut / "inat_albopictus" / "conjunto_I-al.csv")
    iae2 = leer_csv(a3 / "inat_aegypti" / "conjunto_I-ae2.csv")
    f1 = leer_csv("fase7/anexo5/gbif/conjunto_F1.csv")
    f2 = leer_csv("fase7/anexo5/gbif/conjunto_F2.csv")
    rut = {"I-al": [tut / "cache_inat_albopictus_512" / (Path(f["archivo"]).stem + ".jpg") for f in ial],
           "I-ae2": [a3 / "cache_inat_aegypti_512" / (Path(f["archivo"]).stem + ".jpg") for f in iae2]}
    falt = [str(p) for v in rut.values() for p in v if not p.exists()][:3]
    if falt:
        problemas.append(f"faltan imagenes de cache: {falt}")
    print(f"  I-al: {len(ial)}   I-ae2: {len(iae2)}   iBOL: {len(f1)}   F2: {len(f2)}   "
          f"segundo revisor: {'no (solo M)' if args.solo_M else ('si' if r2p.exists() else 'FALTA')}")
    if problemas:
        sys.exit("\n  PROBLEMAS:\n   - " + "\n   - ".join(problemas))
    print("  Corridas medianas O: " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in med["O"].items()))
    print("  Corridas medianas B: " + ", ".join(f"{NOMBRE[a]} {s}" for a, s in med["B"].items()))
    if args.solo_verificar:
        print("\n  Verificacion correcta: se puede ejecutar.")
        return

    # ---------- predicciones (clase y probabilidad de albopictus) ----------
    P, PR = {}, {}
    k_ial, k_iae2 = [f["archivo"] for f in ial], [f["archivo"] for f in iae2]
    titulo("1. PREDICCIONES CON PROBABILIDAD")
    discord = {}
    for a in ARQUITECTURAS:
        for s in SEMILLAS:
            # B: guardadas
            fb = leer_csv(f"fase7/mitigacion/predicciones/{a}/semilla_{s}.csv")
            for c, cl in (("I-al", k_ial), ("I-ae2", k_iae2)):
                d = {r["id"]: r for r in fb if r["conjunto"] == c}
                P["B", a, s, c] = np.array([CLASES.index(d[k]["prediccion"]) for k in cl])
                PR["B", a, s, c] = np.array([float(d[k]["prob_albopictus"]) for k in cl])
            # O: se vuelven a predecir
            dp = sal / "predicciones_O_inat" / a / f"semilla_{s}.csv"
            if dp.exists() and len(leer_csv(dp)) == len(k_ial) + len(k_iae2):
                fl = leer_csv(dp)
            else:
                t0 = time.time()
                modelo, mean, std = cargar_modelo(a, D["O"] / a / f"semilla_{s}" / "modelo.pt")
                tf = transformacion(mean, std)
                fl = []
                for c, cl in (("I-al", k_ial), ("I-ae2", k_iae2)):
                    pp, pr = predecir(modelo, rut[c], tf)
                    fl += [{"conjunto": c, "id": k, "prediccion": CLASES[q], "prob_albopictus": round(v, 6)}
                           for k, q, v in zip(cl, pp, pr)]
                escribir_csv(dp, fl)
                del modelo
                print(f"  O {NOMBRE[a]:<18} semilla {s}: {time.time() - t0:.0f} s", flush=True)
            for c, cl in (("I-al", k_ial), ("I-ae2", k_iae2)):
                d = {r["id"]: r for r in fl if r["conjunto"] == c}
                P["O", a, s, c] = np.array([CLASES.index(d[k]["prediccion"]) for k in cl])
                PR["O", a, s, c] = np.array([float(d[k]["prob_albopictus"]) for k in cl])
            # comprobacion con las predicciones O guardadas (Anexos 2 y 3)
            gi = {r["archivo"]: r["prediccion"] for r in leer_csv(f"fase6/tutor/predicciones/{a}/semilla_{s}.csv")}
            ge = {r["archivo"]: r["prediccion"] for r in leer_csv(f"fase6/anexo3/predicciones/{a}/semilla_{s}.csv")}
            n = sum(CLASES[q] != gi[k] for k, q in zip(k_ial, P["O", a, s, "I-al"])) +                 sum(CLASES[q] != ge[k] for k, q in zip(k_iae2, P["O", a, s, "I-ae2"]))
            discord[f"{a}|{s}"] = n
            # iBOL y F2: guardadas (Anexo 5)
            for t in ("O", "B"):
                fx = leer_csv(f"fase7/anexo5/predicciones/{t}/{a}/semilla_{s}.csv")
                for c, cj in (("F1", f1), ("F2", f2)):
                    d = {r["id"]: r for r in fx if r["conjunto"] == c}
                    P[t, a, s, c] = np.array([CLASES.index(d[f["archivo"]]["prediccion"]) for f in cj])
                    PR[t, a, s, c] = np.array([float(d[f["archivo"]]["prob_albopictus"]) for f in cj])
    tot = sum(discord.values())
    print(f"  Comprobacion O (clase repetida frente a la guardada en 524 x 20): {tot} diferencias"
          + ("" if tot == 0 else f"  -> {[k for k, v in discord.items() if v]}"))
    resultado = {"comprobacion_O_diferencias": discord}

    # ================= M =================
    titulo("2. CAPACIDAD DISCRIMINATIVA Y CORRIMIENTO (M)")
    y1 = np.array([CLASES.index(f["especie"]) for f in f1])
    y_ind = np.concatenate([np.ones(len(ial), int), np.zeros(len(iae2), int)])
    aut_ind = np.array([(f.get("autor") or f"obs_{f.get('observacion', i)}").strip().lower() for i, f in enumerate(ial + iae2)])
    conjuntos = {"iBOL": (y1, ("F1",), reps_imagen_estratificado(y1, R, S)),
                 "iNat_indep": (y_ind, ("I-al", "I-ae2"), reps_obs(aut_ind, R, S + 21, estratos=y_ind))}
    def vec(t, a, s, cs, prob=False):
        src = PR if prob else P
        return np.concatenate([src[t, a, s, c] for c in cs])
    resM = {}
    for nom, (y, cs, reps) in conjuntos.items():
        prev = float(np.mean(y == 0))
        print(f"\n  {nom}: {len(y)} imagenes, proporcion real de Ae. aegypti {prev:.3f}")
        print(f"  {'Arquitectura':<20}{'AUC O':>8}{'AUC B':>8}{'ΔAUC (IC)':>26}{'tasa ae O':>11}{'tasa ae B':>11}"
              f"{'Δ tasa (IC)':>26}  veredicto")
        resM[nom] = {"n": len(y), "proporcion_aegypti": r4(prev), "por_arquitectura": {}}
        for a in ARQUITECTURAS:
            sO, sB = med["O"][a], med["B"][a]
            pO, pB = vec("O", a, sO, cs), vec("B", a, sB, cs)
            qO, qB = vec("O", a, sO, cs, True), vec("B", a, sB, cs, True)
            aO, aB = auc(y, qO), auc(y, qB)
            tO, tB = float(np.mean(pO == 0)), float(np.mean(pB == 0))
            bd = [(auc(y[r], qB[r]) - auc(y[r], qO[r]), float(np.mean(pB[r] == 0)) - float(np.mean(pO[r] == 0))) for r in reps]
            ic_auc = ic([x[0] for x in bd if not np.isnan(x[0])])
            ic_t = ic([x[1] for x in bd])
            ic_aO = ic([auc(y[r], qO[r]) for r in reps[:R]])
            ic_aB = ic([auc(y[r], qB[r]) for r in reps[:R]])
            disc = (aB - aO) >= 0.05 and ic_auc[0] > 0
            corr = (tB - tO) < 0 and ic_t[1] < 0
            vd = ("discrimina mejor y predice mas albopictus" if disc and corr else "discrimina mejor" if disc
                   else "mejora por corrimiento hacia albopictus" if corr else "sin cambio concluyente")
            por_esp = {e: {t: r4(float(np.mean(p[y == c] == 0))) for t, p in (("O", pO), ("B", pB))}
                       for e, c in (("aegypti", 0), ("albopictus", 1))}
            cinco = {t: {"auc": [r4(np.mean(v)), r4(np.std(v, ddof=1))] for v in
                         [[auc(y, vec(t, a, s, cs, True)) for s in SEMILLAS]]} for t in ("O", "B")}
            for t in ("O", "B"):
                v = [float(np.mean(vec(t, a, s, cs) == 0)) for s in SEMILLAS]
                cinco[t]["tasa_aegypti"] = [r4(np.mean(v)), r4(np.std(v, ddof=1))]
            resM[nom]["por_arquitectura"][a] = {
                "auc_O": r4(aO), "ic_auc_O": [r4(x) for x in ic_aO], "auc_B": r4(aB), "ic_auc_B": [r4(x) for x in ic_aB],
                "delta_auc": r4(aB - aO), "ic_delta_auc": [r4(x) for x in ic_auc],
                "tasa_aegypti_O": r4(tO), "tasa_aegypti_B": r4(tB), "delta_tasa": r4(tB - tO),
                "ic_delta_tasa": [r4(x) for x in ic_t], "tasa_aegypti_por_especie": por_esp,
                "cinco_corridas": cinco, "veredicto": vd}
            print(f"  {NOMBRE[a]:<20}{aO:>8.3f}{aB:>8.3f}{aB - aO:>+9.3f} {fic(ic_auc, True):>16}"
                  f"{tO:>11.3f}{tB:>11.3f}{tB - tO:>+9.3f} {fic(ic_t, True):>16}  {vd}")
    print("\n  Tasa de prediccion de Ae. aegypti en F2 (359 albopictus; sin AUC, una sola especie):")
    al2 = np.array([f["especie"] == "aedes_albopictus" for f in f2])
    resM["F2"] = {}
    for a in ARQUITECTURAS:
        tO = float(np.mean(P["O", a, med["O"][a], "F2"][al2] == 0))
        tB = float(np.mean(P["B", a, med["B"][a], "F2"][al2] == 0))
        resM["F2"][a] = {"tasa_aegypti_O": r4(tO), "tasa_aegypti_B": r4(tB)}
        print(f"    {NOMBRE[a]:<20} O {tO:.3f}  B {tB:.3f}")
    resultado["M"] = resM

    # ================= R2 =================
    if not args.solo_M:
        titulo("3. SEGUNDO REVISOR (R2)")
        clave = {r["codigo"]: r for r in leer_csv(ver / "clave.csv")}
        r1 = {r["codigo"]: DEC[r["decision"].strip().lower()] for r in leer_csv(ver / "revision.csv")}
        r2 = {r["codigo"]: DEC[r["decision"].strip().lower()] for r in leer_csv(r2p)}
        cod = sorted(clave)
        A1 = np.array([r1[c] for c in cod]); A2 = np.array([r2[c] for c in cod])
        rnd = np.random.default_rng(S)
        bs = [rnd.integers(0, len(cod), len(cod)) for _ in range(R)]
        k3 = kappa(A1, A2, CAT)
        det = (A1 != "ind") & (A2 != "ind")
        k2 = kappa(A1[det], A2[det], CAT[:2])
        ik3 = ic([kappa(A1[b], A2[b], CAT) for b in bs])
        ik2 = ic([v for v in (kappa(A1[b][det[b]], A2[b][det[b]], CAT[:2]) for b in bs) if not np.isnan(v)])
        banda = "sustancial o mayor" if k3 >= 0.61 else "moderado" if k3 >= 0.41 else "bajo: revision no fiable"
        print(f"  Kappa (3 categorias, 120): {k3:.3f} {fic(ik3)}  acuerdo {np.mean(A1 == A2):.1%}  -> {banda}")
        print(f"  Kappa (ambos determinables, {det.sum()}): {f3(k2)} {fic(ik2)}")
        print("  Tabla cruzada R1 (filas) x R2 (columnas):")
        for c1 in CAT:
            print("    " + f"{c1[6:] if c1 != 'ind' else 'indet.':<12}" + "".join(f"{int(np.sum((A1 == c1) & (A2 == c2))):>8}" for c2 in CAT))
        resR = {"kappa_3": r4(k3), "ic_kappa_3": [r4(x) for x in ik3], "kappa_determinables": r4(k2),
                "ic_kappa_determinables": [r4(x) for x in ik2], "n_determinables_ambos": int(det.sum()),
                "acuerdo": r4(float(np.mean(A1 == A2))), "banda": banda,
                "tabla_cruzada": {c1: {c2: int(np.sum((A1 == c1) & (A2 == c2))) for c2 in CAT} for c1 in CAT}}
        pos = {"I-al": {k: i for i, k in enumerate(k_ial)}, "I-ae2": {k: i for i, k in enumerate(k_iae2)}}
        for g, esp in (("I-al", "aedes_albopictus"), ("I-ae2", "aedes_aegypti")):
            cs = [c for c in cod if clave[c]["grupo"] == g]
            cls = CLASES.index(esp)
            acu = {}
            for nm, rv in (("R1", r1), ("R2", r2)):
                n = Counter("confirmada" if rv[c] == esp else "indeterminable" if rv[c] == "ind" else "discrepante" for c in cs)
                acu[nm] = {**n, "discrepantes_sobre_determinables": r4(n["discrepante"] / max(1, n["discrepante"] + n["confirmada"]))}
            ambos = [c for c in cs if r1[c] == esp and r2[c] == esp]
            solo2 = [c for c in cs if r2[c] == esp]
            U = [c for c in cs if c not in ambos]
            idx60 = np.array([pos[g][clave[c]["archivo"]] for c in cs])
            iA = np.array([pos[g][clave[c]["archivo"]] for c in ambos], int)
            i2 = np.array([pos[g][clave[c]["archivo"]] for c in solo2], int)
            iU = np.array([pos[g][clave[c]["archivo"]] for c in U], int)
            autA = np.array([clave[c].get("autor") or clave[c]["observacion"] for c in ambos])
            print(f"\n  {g}: R1 {dict(acu['R1'])}  R2 {dict(acu['R2'])}  confirmadas por ambos {len(ambos)}  inciertas {len(U)}")
            print(f"  {'Arquitectura':<20}{'':>3}{'sens 60':>9}{'ambos':>8}{'IC obs.':>18}{'dif.':>8}{'<0,05':>7}{'solo R2':>9}"
                  f"{'cota inf.':>11}{'cota sup.':>11}")
            resR[g] = {"acuerdo_con_etiqueta": acu, "n_confirmadas_ambos": len(ambos), "n_inciertas": len(U), "por_arquitectura": {}}
            rp = reps_obs(autA, R, S + 31) if len(ambos) else []
            for a in ARQUITECTURAS:
                for t in ("O", "B"):
                    pr = P[t, a, med[t][a], g]
                    s60 = float(np.mean(pr[idx60] == cls))
                    sA = float(np.mean(pr[iA] == cls)) if len(iA) else np.nan
                    s2 = float(np.mean(pr[i2] == cls)) if len(i2) else np.nan
                    icA = ic([float(np.mean(pr[iA][r] == cls)) for r in rp]) if len(iA) else (None, None)
                    aC = int(np.sum(pr[iA] == cls)); nC = len(iA)
                    aU = int(np.sum(pr[iU] == cls)); fU = len(iU) - aU
                    lo_b = aC / (nC + fU) if nC + fU else np.nan
                    hi_b = (aC + aU) / (nC + aU) if nC + aU else np.nan
                    cumple = abs(sA - s60) < 0.05 if not np.isnan(sA) else None
                    resR[g]["por_arquitectura"][f"{a}|{t}"] = {
                        "sens_60": r4(s60), "sens_ambos": r4(sA), "ic_ambos": [r4(x) for x in icA], "dif": r4(sA - s60),
                        "cumple_criterio_anexo5": cumple, "sens_solo_R2": r4(s2), "cota_inferior": r4(lo_b), "cota_superior": r4(hi_b)}
                    print(f"  {NOMBRE[a] if t == 'O' else '':<20}{t:>3}{s60:>9.3f}{f3(sA):>8}{fic(icA):>18}{sA - s60:>+8.3f}"
                          f"{('si' if cumple else 'no') if cumple is not None else '—':>7}{f3(s2):>9}{f3(lo_b):>11}{f3(hi_b):>11}")
        print("\n  Criterio (anexo 6, 2.3), modelos O en I-al:")
        for a in ARQUITECTURAS:
            v = resR["I-al"]["por_arquitectura"][f"{a}|O"]
            ok = v["cota_superior"] < 0.5
            v["atajo_no_explicado_por_etiquetas"] = bool(ok)
            print(f"    {NOMBRE[a]:<20} cota superior {v['cota_superior']:.3f}: "
                  + ("el atajo NO se explica por errores de etiqueta ni en el peor caso" if ok
                     else "los errores de etiqueta NO se pueden descartar como explicacion"))
        resultado["R2"] = resR

    guardar_json(sal / ("anexo6_M.json" if args.solo_M else "anexo6.json"),
                 {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "anexo6_sha256": sha, "replicas": R,
                  "semilla": S, "medianas": med, **resultado})
    print(f"\n  Resultados: {sal / ('anexo6_M.json' if args.solo_M else 'anexo6.json')}")


if __name__ == "__main__":
    main()
