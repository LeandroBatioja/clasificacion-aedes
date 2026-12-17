"""
============================================================
 ANEXO 5 - VERIFICACION CIEGA DE ETIQUETAS (V)
============================================================
 Comparacion de arquitecturas de aprendizaje profundo para
 la clasificacion de mosquitos vectores del dengue
 Leandro Steven Batioja Mena - PUCE Esmeraldas 2026-2027

 fase2/protocolo_evaluacion_anexo5.md (seccion 2):
   - 60 imagenes de I-al (Anexo 2) y 60 de I-ae2 (Anexo 3),
     muestreo aleatorio simple con semilla 42 en cada grupo
   - se mezclan en orden aleatorio (semilla 42) y se renombran
     V001 a V120, sin nombre de archivo, ubicacion, observador ni
     especie (se vuelven a guardar sin metadatos EXIF)
   - la clave (clave.csv) NO se abre hasta terminar la revision

 Genera:
   fase7/anexo5/verificacion/imagenes/V001.jpg ...   (lado mayor 1024 px)
   fase7/anexo5/verificacion/hojas/hoja_01.jpg ...    (12 por hoja)
   fase7/anexo5/verificacion/revision.csv            (para llenar)
   fase7/anexo5/verificacion/clave.csv               (NO ABRIR)

 USO (desde ~/Imagenes/tesis)
   python fase7/preparar_verificacion.py
============================================================
"""

import csv
import hashlib
import random
import sys
from pathlib import Path

ANEXO5_SHA = "94a32d4dc1c1288ac188faf2874679526bc3a0fb81de7d6b562dc66090c5c360"
SEMILLA = 42
N_GRUPO = 60
LADO = 1024
COLS, FILAS, CELDA = 3, 4, 420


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


def main():
    from PIL import Image, ImageDraw, ImageOps
    Image.MAX_IMAGE_PIXELS = None
    anexo = Path("fase2/protocolo_evaluacion_anexo5.md")
    sha = hashlib.sha256(anexo.read_bytes()).hexdigest() if anexo.exists() else None
    print("=" * 66)
    print("  ANEXO 5: VERIFICACION CIEGA DE ETIQUETAS")
    print("=" * 66)
    print(f"  Anexo 5: {'coincide' if sha == ANEXO5_SHA else 'NO COINCIDE'}")
    if sha != ANEXO5_SHA:
        sys.exit(1)
    sal = Path("fase7/anexo5/verificacion")
    if (sal / "clave.csv").exists():
        sys.exit(f"  Ya existe {sal / 'clave.csv'}: la muestra ya se genero. No se vuelve a sortear.")
    ial = sorted(leer_csv("fase6/tutor/inat_albopictus/conjunto_I-al.csv"), key=lambda r: r["archivo"])
    iae = sorted(leer_csv("fase6/anexo3/inat_aegypti/conjunto_I-ae2.csv"), key=lambda r: r["archivo"])
    m_al = random.Random(SEMILLA).sample(ial, N_GRUPO)
    m_ae = random.Random(SEMILLA).sample(iae, N_GRUPO)
    todos = [("I-al", "aedes_albopictus", r) for r in m_al] + [("I-ae2", "aedes_aegypti", r) for r in m_ae]
    random.Random(SEMILLA).shuffle(todos)
    (sal / "imagenes").mkdir(parents=True, exist_ok=True)
    (sal / "hojas").mkdir(parents=True, exist_ok=True)
    clave, rev = [], []
    for k, (grupo, esp, r) in enumerate(todos, 1):
        cod = f"V{k:03d}"
        with Image.open(r["ruta"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((LADO, LADO))
            im.save(sal / "imagenes" / f"{cod}.jpg", quality=92)      # sin EXIF
        clave.append({"codigo": cod, "grupo": grupo, "etiqueta": esp, "archivo": r["archivo"],
                      "observacion": r.get("observacion", ""), "autor": r.get("autor", "")})
        rev.append({"codigo": cod, "propuesta_ia": "", "decision": "", "nota": ""})
    escribir_csv(sal / "clave.csv", clave, ["codigo", "grupo", "etiqueta", "archivo", "observacion", "autor"])
    escribir_csv(sal / "revision.csv", rev, ["codigo", "propuesta_ia", "decision", "nota"])
    escribir_csv(sal / "codigos.csv", [{"codigo": c["codigo"], "imagen": f"imagenes/{c['codigo']}.jpg",
                                         "hoja": f"hoja_{(i // (COLS * FILAS)) + 1:02d}.jpg"} for i, c in enumerate(clave)],
                 ["codigo", "imagen", "hoja"])
    f_ = fuente(24)
    por = COLS * FILAS
    for h in range((len(rev) + por - 1) // por):
        sub = rev[h * por:(h + 1) * por]
        hoja = Image.new("RGB", (COLS * CELDA, ((len(sub) + COLS - 1) // COLS) * CELDA), "white")
        d = ImageDraw.Draw(hoja)
        for j, f in enumerate(sub):
            with Image.open(sal / "imagenes" / f"{f['codigo']}.jpg") as im:
                im.thumbnail((CELDA - 6, CELDA - 34))
                x, y = (j % COLS) * CELDA, (j // COLS) * CELDA
                hoja.paste(im, (x + 3, y + 32))
            d.rectangle([x + 2, y + 2, x + 84, y + 30], fill=(255, 255, 0))
            d.text((x + 6, y + 3), f["codigo"], fill=(0, 0, 0), font=f_)
        hoja.save(sal / "hojas" / f"hoja_{h + 1:02d}.jpg", quality=90)
    print(f"  Muestra: {N_GRUPO} de I-al ({len(ial)}) y {N_GRUPO} de I-ae2 ({len(iae)}), mezcladas como V001-V{len(rev):03d}")
    print(f"  Hojas: {sal / 'hojas'} ({(len(rev) + por - 1) // por})   imagenes completas: {sal / 'imagenes'}")
    print(f"  Revision: {sal / 'revision.csv'}   (NO abrir {sal / 'clave.csv'} hasta terminar)")


if __name__ == "__main__":
    main()
