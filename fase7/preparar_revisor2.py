"""
============================================================
 ANEXO 6 - PAQUETE PARA EL SEGUNDO REVISOR DE ETIQUETAS
============================================================
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 Arma, a partir de la revision ciega del Anexo 5, el paquete
 que recibe el segundo revisor (R2): las 120 imagenes V001-V120,
 las hojas de miniaturas, la guia (Apendice A del Anexo 6) y una
 hoja vacia revision_R2.csv. NO incluye clave.csv (etiquetas),
 revision.csv (decisiones del autor) ni predicciones.

 USO (desde ~/Imagenes/tesis)
   cp ~/Descargas/guia_revisor2.pdf fase7/anexo6/
   python fase7/preparar_revisor2.py
   -> fase7/anexo6/paquete_revisor2.zip  (es lo que se envia)
============================================================
"""
import argparse
import csv
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ANEXO6_SHA = "02b88f03cc94f3185ed4730cd5be635591709e0e7d623df6258a94968c58ea0e"
PROHIBIDOS = {"clave.csv", "revision.csv", "codigos.csv"}


def sha256(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anexo", default="fase2/protocolo_evaluacion_anexo6.md")
    ap.add_argument("--origen", default="fase7/anexo5/verificacion")
    ap.add_argument("--guia", default="fase7/anexo6/guia_revisor2.pdf")
    ap.add_argument("--salida", default="fase7/anexo6")
    args = ap.parse_args()
    print("=" * 66 + "\n  ANEXO 6: PAQUETE PARA EL SEGUNDO REVISOR\n" + "=" * 66)
    sha = sha256(args.anexo)
    print(f"  Anexo 6: {'coincide' if sha == ANEXO6_SHA else 'NO COINCIDE o falta ' + args.anexo}")
    org, sal = Path(args.origen), Path(args.salida)
    imgs = sorted((org / "imagenes").glob("V*.jpg"))
    hojas = sorted((org / "hojas").glob("*.jpg"))
    problemas = []
    if sha != ANEXO6_SHA:
        problemas.append("la huella del Anexo 6 no coincide")
    if len(imgs) != 120 or [p.stem for p in imgs] != [f"V{i:03d}" for i in range(1, 121)]:
        problemas.append(f"se esperaban V001-V120 en {org / 'imagenes'} y hay {len(imgs)}")
    if not Path(args.guia).exists():
        problemas.append(f"falta la guia {args.guia} (copiela desde Descargas)")
    if problemas:
        sys.exit("  PROBLEMAS:\n   - " + "\n   - ".join(problemas))
    dest = sal / "revisor2"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "imagenes").mkdir(parents=True)
    (dest / "hojas").mkdir()
    for p in imgs:
        shutil.copy2(p, dest / "imagenes" / p.name)
    for p in hojas:
        shutil.copy2(p, dest / "hojas" / p.name)
    shutil.copy2(args.guia, dest / "guia_revisor2.pdf")
    with open(dest / "revision_R2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["codigo", "decision", "nota"])
        for i in range(1, 121):
            w.writerow([f"V{i:03d}", "", ""])
    nombres = [p.name for p in dest.rglob("*") if p.is_file()]
    malos = [n for n in nombres if n in PROHIBIDOS]
    if malos:
        sys.exit(f"  ERROR: el paquete contiene {malos}")
    z = sal / "paquete_revisor2.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                zf.write(p, Path("revisor2") / p.relative_to(dest))
    print(f"  Imagenes: {len(imgs)}   hojas: {len(hojas)}   guia: si   hoja vacia: revision_R2.csv")
    print(f"  Paquete: {z}  ({z.stat().st_size / 1e6:.1f} MB)  SHA-256 {sha256(z)[:16]}...")
    print("  Sin clave.csv, revision.csv ni predicciones. Envie solo el .zip al segundo revisor.")
    print("  Cuando lo devuelva, copie su hoja a fase7/anexo6/revision_R2.csv y no la modifique.")


if __name__ == "__main__":
    main()
