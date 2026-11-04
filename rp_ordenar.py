# RenderPasses for ComfyUI — © 2026 NeuroPixel+ — AGPL-3.0-or-later
# -*- coding: utf-8 -*-
# "Order PSD": production background PSDs often arrive as hundreds of unnamed layers ("Layer 204", "Rectangle 11 copy"), camera guides
# left visible and smart objects stretched far outside the canvas. This writes a clean COPY (the artist's file is never touched):
#   · planes: the groups the artist called FG / MG / BG (or foreground, midground, background…); without them, the plate's depth (MoGe,
#     when passes exist) or the stacking order in thirds;
#   · elements: every group inside a plane; a group holding many loose layers (≥ 10) is another container and each loose layer with a real
#     name is an element; loose unnamed layers join the element they overlap most;
#   · every element = ONE layer with the colour exactly as the artist painted it (its effects and clipped layers baked in), and the shape
#     of its normal layers plus the effect layers with a shape of their own (the shaded side of a post is a multiply); veils and light rays
#     covering more than 1/4 of the frame give no shape;
#   · set aside and hidden: _REFERENCE (the flattened original), _GUIDES (cameras, overscan, reference) and _EFFECTS (large loose effects).
# Each element is composited only inside its own box: psd-tools blends the WHOLE canvas through every pass-through group, so a tiny prop
# used to cost ~5 s per pass on a 6K canvas.
# Returns a report for the artist (unnamed, empty and giant layers, visible guides) and how much the copy differs from the original.
import json
import os
import re
import time

try:
    from . import rp_psd as psd_capas
except ImportError:                     # standalone, to try it from a console
    import rp_psd as psd_capas

_PLANOS = [  # (group name in the copy, names that mean it: the whole name, without numbers or separators around it)
    ("1 FOREGROUND", re.compile(r"(fg|foreground|fore ?ground|primer ?plano|primero|frente|delante|near)", re.I)),
    ("2 MIDGROUND", re.compile(r"(mg|midground|mid ?ground|middle ?ground|plano ?medio|medio|mid)", re.I)),
    ("3 BACKGROUND", re.compile(r"(bg|background|back ?ground|fondo lejano|lejos|far|plano ?(de )?fondo)", re.I)),
]
_GENERICO = re.compile(r"^(capa|layer|grupo|group|rect[aá]ngulo|rectangle|elipse|ellipse|forma|shape|trazado|path|objeto inteligente|"
                       r"smart object|obeto inteligente|sin t[ií]tulo|untitled)\b[\s\d]*((copia|copy)[\s\d]*)*$|^(.*\s)?(copia|copy)[\s\d]*$|^[\s\d\W]*$", re.I)
CONTENEDOR = 10         # loose unclipped layers that make a group a container, not an element
GRANDE = 0.25           # an effect covering more of the frame than this gives no shape (veil, rays, overall colour)


def _area(c, W, H):
    x0, y0, x1, y1 = c.bbox
    return max(0, min(x1, W) - max(x0, 0)) * max(0, min(y1, H) - max(y0, 0)) / float(W * H)


def _limpio(n):
    return re.sub(r"\s+", " ", (n or "").replace("/", "∕")).strip() or "unnamed"


def _plano_de(nombre):
    n = re.sub(r"^[\s\d_.\-]+|[\s\d_.\-]+$", "", nombre or "")
    for k, (pl, rx) in enumerate(_PLANOS):
        if rx.fullmatch(n):
            return k
    return None


def _es_contenedor(g):
    sueltas = [c for c in g if c.visible and not c.clipping and (c.is_group() or str(c.kind) != "adjustment")]
    return len(sueltas) >= CONTENEDOR


def _cajas_tocan(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    return max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))


def analizar(psd):
    """→ (elements [{nombre, plano (0-2 or None), ruta, capas [layer]}], guides [layer], loose effects [layer], report)."""
    W, H = psd.width, psd.height
    elementos, guias, efectos, sueltas = [], [], [], []
    inf = {"capas": 0, "sin_nombre": [], "vacias": [], "guias_visibles": [], "gigantes": [], "fuera_del_cuadro": []}

    def hojas_de(g):
        for c in g:
            if not c.visible:
                continue
            if c.is_group():
                yield from hojas_de(c)
            else:
                yield c

    def nota(c, ruta):
        inf["capas"] += 1
        if _GENERICO.search(c.name.strip()):
            inf["sin_nombre"].append(ruta)
        if not c.is_group() and (not c.has_pixels() or c.width <= 0) and str(c.kind) in ("pixel", "smartobject"):
            inf["vacias"].append(ruta)
        if not c.is_group() and (c.width > 4 * W or c.height > 4 * H):
            inf["gigantes"].append("%s (%d×%d px)" % (ruta, c.width, c.height))
        if not c.is_group() and c.width > 0 and _area(c, W, H) == 0:
            inf["fuera_del_cuadro"].append(ruta)

    def nuevo(nombre, plano, ruta, capas):
        elementos.append({"nombre": _limpio(nombre), "plano": plano, "ruta": ruta, "capas": list(capas), "orden": len(elementos)})

    def rec(g, ruta, plano):
        for c in reversed(list(g)):                                     # top to bottom
            if not c.visible:
                continue
            r = (ruta + "/" if ruta else "") + _limpio(c.name)
            if psd_capas.tipo_auto(c, r)[0] == "guia":
                guias.extend([c] if not c.is_group() else list(hojas_de(c)))
                inf["guias_visibles"].append(r)
                continue
            p = _plano_de(c.name)
            envuelve = c.is_group() and any(h.visible and h.is_group() and _plano_de(h.name) is not None for h in c)
            if c.is_group() and (p is not None or envuelve or _es_contenedor(c)):
                rec(c, r, plano if p is None else p)                    # plane or container: go one level down
            elif c.is_group():
                nuevo(c.name, plano, r, hojas_de(c))
            elif c.clipping:
                continue                                                # goes with its base (the next unclipped layer below)
            else:
                suelta = {"capa": c, "ruta": r, "plano": plano, "orden": len(elementos), "clip": []}
                if (not c.has_pixels() and str(c.kind) in ("pixel", "smartobject")) or _area(c, W, H) == 0:
                    continue                                            # empty or outside the frame (it goes to the report)
                if psd_capas.es_efecto(c, r) and _area(c, W, H) > GRANDE:
                    efectos.append(c)
                elif _GENERICO.search(c.name.strip()) and _area(c, W, H) > 0.5:
                    nuevo("base " + (ruta.rsplit("/", 1)[-1] if ruta else "of the frame"), plano, r, [c])   # the full-frame painted backdrop
                elif _GENERICO.search(c.name.strip()) or psd_capas.es_efecto(c, r):
                    sueltas.append(suelta)
                else:
                    nuevo(c.name, plano, r, [c])
        # clipped layers go with the base layer under them
        lista = [c for c in g if c.visible]
        for i, c in enumerate(lista):
            if not c.is_group() and c.clipping:
                base = next((b for b in reversed(lista[:i]) if not b.clipping), None)
                if base is not None:
                    for e in elementos:
                        if any(x is base for x in e["capas"]):
                            e["capas"].append(c)
                            break
                    else:
                        for s in sueltas:
                            if s["capa"] is base:
                                s["clip"].append(c)

    rec(psd, "", None)

    def notas(g, ruta):
        for c in g:
            if not c.visible:
                continue
            r = (ruta + "/" if ruta else "") + _limpio(c.name)
            nota(c, r)
            if c.is_group():
                notas(c, r)
    notas(psd, "")
    # loose unnamed layers and small effects join the element of the same plane they overlap most
    for s in sueltas:
        caja = s["capa"].bbox
        cand = [e for e in elementos if e["plano"] == s["plano"]] or elementos
        mejor = max(cand, key=lambda e: max([_cajas_tocan(caja, x.bbox) for x in e["capas"]] + [0]) - abs(e["orden"] - s["orden"]) * 1e-6, default=None)
        if mejor is None or max([_cajas_tocan(caja, x.bbox) for x in mejor["capas"]] + [0]) <= 0:
            nuevo("misc " + (s["ruta"].rsplit("/", 2)[-2] if "/" in s["ruta"] else ""), s["plano"], s["ruta"], [s["capa"]] + s["clip"])
        else:
            mejor["capas"].extend([s["capa"]] + s["clip"])
    # repeated names → "POST 2"
    vistos = {}
    for e in elementos:
        k = e["nombre"].lower()
        vistos[k] = vistos.get(k, 0) + 1
        if vistos[k] > 1:
            e["nombre"] = "%s %d" % (e["nombre"], vistos[k])
    return elementos, guias, efectos, inf


def _todas(g):
    for c in g:
        yield c
        if c.is_group():
            yield from _todas(c)


def _planos_por_profundidad(elementos, alfas, prof):
    """Without FG/MG/BG groups: the median depth (MoGe, placed on the canvas) of what is visible of each element → three planes."""
    import numpy as np
    z = []
    for e, a in zip(elementos, alfas):                                   # a = (mask of the crop, x, y) or None
        if a is None or not a[0].any():
            z.append(None)
            continue
        m, x, y = a
        z.append(float(np.median(prof[y:y + m.shape[0], x:x + m.shape[1]][m])))
    val = sorted(v for v in z if v is not None)
    if len(val) < 3:
        return
    q1, q2 = val[len(val) // 3], val[2 * len(val) // 3]
    for e, v in zip(elementos, z):
        if e["plano"] is None and v is not None:
            e["plano"] = 0 if v <= q1 else 1 if v <= q2 else 2


def _abrir(ruta_psd):
    import psd_tools.api.utils as pu
    from psd_tools import PSDImage
    # smart objects stretched far outside the frame (a floor can measure 134 850 px): psd-tools refuses layers wider than 30 000 px
    pu.MAX_DIMENSION_PSD = max(pu.MAX_DIMENSION_PSD, 200_000)
    pu.MAX_PIXELS_PSD = pu.MAX_DIMENSION_PSD ** 2
    if hasattr(pu, "MAX_ALLOC_BYTES"):
        pu.MAX_ALLOC_BYTES = max(pu.MAX_ALLOC_BYTES, 60 * 1024 ** 3)
    return PSDImage.open(ruta_psd)


def _componer(psd, e):
    """One element → (RGBA uint8 cropped to its shape, x, y, fraction of the frame) or None when empty. psd-tools blends the WHOLE canvas
    through every pass-through group (a tiny prop cost ~5 s on a 6K canvas): here only the box of its layers is composited."""
    import numpy as np
    W, H = psd.width, psd.height

    def filtro(capas):
        ids = {id(c) for c in capas}
        for c in capas:
            q = c.parent
            while q is not None and q is not psd:
                ids.add(id(q))
                q = q.parent
        return lambda l: l.is_visible() and id(l) in ids
    forma = [c for c in e["capas"] if not c.clipping and not (psd_capas.es_efecto(c, c.name) and _area(c, W, H) > GRANDE)] or e["capas"]
    cajas = [c.bbox for c in forma if c.bbox[2] > c.bbox[0] and c.bbox[3] > c.bbox[1]]
    if not cajas:
        return None
    caja = (max(0, min(b[0] for b in cajas)), max(0, min(b[1] for b in cajas)), min(W, max(b[2] for b in cajas)), min(H, max(b[3] for b in cajas)))
    if caja[2] <= caja[0] or caja[3] <= caja[1]:
        return None
    rgba = np.array(psd.composite(viewport=caja, layer_filter=filtro(e["capas"])).convert("RGBA"), dtype=np.uint8)
    a = np.asarray(psd.composite(viewport=caja, layer_filter=filtro(forma)).convert("RGBA"), dtype=np.uint8)[..., 3]
    rgba[..., 3] = a
    ys, xs = np.nonzero(a > 2)
    if not len(xs):
        return None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return np.ascontiguousarray(rgba[y0:y1, x0:x1]), caja[0] + x0, caja[1] + y0, float((a > 2).sum()) / (W * H)


PROCESOS = 12           # processes composing elements at once (each opens the PSD on its own)


def _trabajador(ruta_psd, carpeta, i, n):
    """Child process: composites the elements k with k % n == i and leaves each one in carpeta/e_KKK.npz (the analysis is deterministic:
    the same element order as in the main process)."""
    import numpy as np
    psd = _abrir(ruta_psd)
    elementos = analizar(psd)[0]
    for k in range(i, len(elementos), n):
        r = _componer(psd, elementos[k])
        tmp = os.path.join(carpeta, "e_%03d.tmp.npz" % k)
        if r is None:
            np.savez(tmp, vacio=np.array(1))
        else:
            np.savez(tmp, rgba=r[0], xya=np.array([r[1], r[2], r[3]], dtype=np.float64))
        os.replace(tmp, os.path.join(carpeta, "e_%03d.npz" % k))


def _en_paralelo(ruta_psd, total, n, avance):
    """Shares the elements out between n Python processes (ComfyUI's own interpreter) and waits; → a list like _componer's."""
    import shutil
    import subprocess
    import sys
    import tempfile
    import numpy as np
    carpeta = tempfile.mkdtemp(prefix="rp_order_")
    mod = os.path.splitext(os.path.basename(__file__))[0]
    codigo = ("import sys; sys.path.insert(0, sys.argv[1]); import %s as m; m._trabajador(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))"
              % mod)
    sin_ventana = 0x08000000 if os.name == "nt" else 0            # CREATE_NO_WINDOW: no console windows popping up on Windows
    try:
        hijos = [subprocess.Popen([sys.executable, "-I", "-c", codigo, os.path.dirname(os.path.abspath(__file__)), ruta_psd, carpeta, str(i), str(n)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=sin_ventana) for i in range(n)]
        hechos = -1
        while any(h.poll() is None for h in hijos):
            ya = len([f for f in os.listdir(carpeta) if f.endswith(".npz") and ".tmp" not in f])
            if ya != hechos:
                hechos = ya
                avance(ya)
            time.sleep(0.5)
        malos = [h for h in hijos if h.returncode != 0]
        if malos:
            raise RuntimeError((malos[0].stderr.read() or b"").decode("utf-8", "replace").strip().splitlines()[-1:] or "a worker process failed")
        out = []
        for k in range(total):
            with np.load(os.path.join(carpeta, "e_%03d.npz" % k)) as z:
                out.append(None if "vacio" in z else (z["rgba"], int(z["xya"][0]), int(z["xya"][1]), float(z["xya"][2])))
        return out
    finally:
        shutil.rmtree(carpeta, ignore_errors=True)


def ordenar(ruta_psd, salida, profundidad=None, avance=None, marco=None):
    """Writes the ordered copy to `salida` (.psd) + <salida>_preview.jpg + <salida>.json. profundidad = the plate's depth EXR/PNG (optional,
    for the planes when the PSD has no FG/MG/BG groups); marco = [x0, y0, width, height] of the plate on the canvas (cripto.json). → report."""
    import numpy as np
    from PIL import Image, ImageDraw
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer, Group

    def av(t):
        if avance:
            avance(t)
    av("Opening the PSD…")
    psd = _abrir(ruta_psd)
    W, H = psd.width, psd.height
    vp = (0, 0, W, H)
    elementos, guias, efectos, inf = analizar(psd)
    if not elementos:
        raise ValueError("no visible elements found in the PSD")
    # the elements are shared out between several processes (psd-tools uses a single core)
    t0 = time.time()
    res = None
    n = min(PROCESOS, max(1, (os.cpu_count() or 2) // 2), len(elementos))
    if n > 1:
        try:
            res = _en_paralelo(ruta_psd, len(elementos), n, lambda h: av("Elements ready: %d of %d (%d processes at once)…" % (h, len(elementos), n)))
        except Exception as ex:
            print("[RenderPasses] order PSD: parallel run failed, going on in one process:", ex)
            res = None
    if res is None:
        res = []
        for k, e in enumerate(elementos):
            av("Element %d of %d: %s…" % (k + 1, len(elementos), e["nombre"]))
            res.append(_componer(psd, e))
    inf["segundos_elementos"] = round(time.time() - t0, 1)
    capas_sal, alfas = [], []
    for e, r in zip(elementos, res):
        if r is None:
            capas_sal.append(None)
            alfas.append(None)
            inf["vacias"].append(e["ruta"])
            continue
        rgba, x, y, area = r
        alfas.append((rgba[..., 3] > 127, x, y))
        capas_sal.append((Image.fromarray(rgba), x, y, area))
    # missing planes: depth (when there is one) or thirds of the stack
    if any(e["plano"] is None for e in elementos) and profundidad and os.path.isfile(profundidad):
        try:
            import cv2
            os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
            Z = cv2.imread(profundidad, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
            if Z is not None:
                Z = Z[..., 0] if Z.ndim == 3 else Z
                x0, y0, mw, mh = (float(v) for v in (marco or (0, 0, W, H)))
                M = np.float32([[mw / Z.shape[1], 0, x0], [0, mh / Z.shape[0], y0]])          # plate → canvas (with overscan)
                Zc = cv2.warpAffine(Z.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                _planos_por_profundidad(elementos, alfas, Zc)
                inf["planos_por"] = "depth"
        except Exception as ex:
            print("[RenderPasses] order PSD: depth skipped:", ex)
    sin = [e for e in elementos if e["plano"] is None]
    for i, e in enumerate(sin):
        e["plano"] = min(2, i * 3 // max(1, len(sin)))
        inf.setdefault("planos_por", "stacking order")
    inf.setdefault("planos_por", "the artist's groups")

    av("Writing the ordered copy…")
    out = PSDImage.new("RGB", (W, H))
    # the reference: the flattened image the PSD already stores ("maximize compatibility"); without it, composite the canvas (~40 s at 6K)
    try:
        ref = psd.topil()
    except Exception:
        ref = None
    ref = ref.convert("RGBA") if ref is not None and ref.size == (W, H) else psd.composite(viewport=vp).convert("RGBA")
    L = PixelLayer.frompil(ref, out, "_REFERENCE (flattened original)", 0, 0)
    L.visible = False
    gg = Group.new(out, "_GUIDES (cameras, overscan, reference) · not rendered")
    gg.visible = False
    for c in guias:
        if c.has_pixels() and c.width > 0:
            try:
                PixelLayer.frompil(c.topil().convert("RGBA"), gg, _limpio(c.name), c.top, c.left)
            except Exception as ex:
                print("[RenderPasses] order PSD: guide skipped", c.name, ex)
    ge = Group.new(out, "_EFFECTS (the artist's large veils and rays)")
    ge.visible = False
    for c in efectos:
        if c.has_pixels() and c.width > 0:
            try:
                x = PixelLayer.frompil(c.topil().convert("RGBA"), ge, _limpio(c.name), c.top, c.left)
                x.blend_mode, x.opacity = c.blend_mode, c.opacity
            except Exception as ex:
                print("[RenderPasses] order PSD: effect skipped", c.name, ex)
    # the copy is also stacked in memory (normal layers, "over"): compare it with the original without compositing the canvas again
    acc = np.zeros((H, W, 3), np.float32)
    cub = np.zeros((H, W, 1), np.float32)
    for p in (2, 1, 0):                                                 # back to front: the last one ends up on top
        es = [(e, s) for e, s in zip(elementos, capas_sal) if e["plano"] == p and s]
        if not es:
            continue
        g = Group.new(out, _PLANOS[p][0])
        for e, (im, x, y, _) in sorted(es, key=lambda t: -t[0]["orden"]):
            PixelLayer.frompil(im, g, e["nombre"], y, x)
            q = np.asarray(im, np.float32) / 255.0
            a = q[..., 3:]
            h, w = q.shape[:2]
            acc[y:y + h, x:x + w] = q[..., :3] * a + acc[y:y + h, x:x + w] * (1 - a)
            cub[y:y + h, x:x + w] = a + cub[y:y + h, x:x + w] * (1 - a)
    nue = Image.fromarray((np.clip(acc / np.maximum(cub, 1e-6), 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    R, N = np.asarray(ref.convert("RGB"), np.float32), np.asarray(nue, np.float32)
    d = np.abs(R - N)
    inf["diferencia_media"] = round(float(d.mean()), 2)
    inf["pixeles_distintos"] = round(float((d.max(-1) > 8).mean() * 100), 2)
    out.save(salida)

    # preview: the whole copy and every element over grey, with its plane and name
    base = os.path.splitext(salida)[0]
    tw = 360
    th = max(1, round(tw * H / W))
    todo = [("ORDERED COPY", nue.convert("RGBA"), 0, 0)] + [("%s · %s" % (_PLANOS[e["plano"]][0], e["nombre"]), s[0], s[1], s[2])
                                                             for e, s in zip(elementos, capas_sal) if s]
    cols = 5
    hoja = Image.new("RGB", (cols * tw, ((len(todo) + cols - 1) // cols) * (th + 22)), (25, 25, 25))
    dr = ImageDraw.Draw(hoja)
    f = tw / W
    for k, (t, im, x, y) in enumerate(todo):                           # each crop is shrunk on its own (no 6K canvas per element)
        lien = Image.new("RGBA", (tw, th), (90, 90, 90, 255))
        mini = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.LANCZOS)
        lien.alpha_composite(mini, (min(tw - 1, round(x * f)), min(th - 1, round(y * f))))
        X, Y = (k % cols) * tw, (k // cols) * (th + 22)
        hoja.paste(lien.convert("RGB"), (X, Y + 22))
        dr.text((X + 4, Y + 5), t[:58], fill=(230, 255, 90))
    hoja.save(base + "_preview.jpg", quality=86)
    inf["elementos"] = [{"plano": _PLANOS[e["plano"]][0], "nombre": e["nombre"], "ruta": e["ruta"], "capas": len(e["capas"]),
                         "area": round(s[3], 4) if s else 0} for e, s in zip(elementos, capas_sal)]
    inf["guias"] = len(guias)
    inf["efectos_sueltos"] = len(efectos)
    inf["lienzo"] = [W, H]
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(inf, f, ensure_ascii=False, indent=1)
    return inf
