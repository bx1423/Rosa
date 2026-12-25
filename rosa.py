import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pygame

# Constantes globales de tiempo, ángulos y plano del suelo
TAU = np.pi * 2
LOOP = 20.0         # Duración total de un ciclo de animación (segundos)
FLOOR = -1.22       # Altura Y del suelo para calcular el reflejo

# Paletas de caracteres ASCII ordenadas de menor a mayor densidad visual
POOLS = ["1il!;:", "rtfjcvxz=+", "aeoun0{}[]<>", "08B$#&%Q"]   # Oscuro -> brillante
CHARS = " .,:~+*^01|/\\-_#()x" + "".join(POOLS)
AT = {c: i for i, c in enumerate(CHARS)}                    # Mapa carácter -> índice
FILL = np.array([[AT[p[k % len(p)]] for k in range(12)] for p in POOLS], dtype=np.int32)

# Identificadores numéricos para cada tipo de elemento o efecto en la escena
STEM, LEAF, SEPAL, PETAL, EDGE, GLINT, FIRE_R, FIRE_B, DUST, REFL = range(10)


def smooth(x):
    """Interpolación suave (smoothstep) acotada al rango [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ============================================================================
# Geometría del tallo y las hojas
# ============================================================================

HEAD_Y = 0.22  # Altura donde nace la cabeza de la flor


def stem_curve(s):
    """Curva central del tallo parametrizada por s in [0, 1] (base -> flor)."""
    y = -1.150222 + s * (HEAD_Y + 1.15)
    x = 0.045 * np.sin(s * 3.100222 + 0.4) - 0.02
    z = 0.020222 * np.sin(s * 2.0)
    return np.stack([x, y, z], -1)


def stem():
    """Genera la malla tubular (puntos, normales y parámetro s) del tallo."""
    s, phi = [a.ravel() for a in np.meshgrid(np.linspace(0, 1, 260), np.linspace(0, TAU, 14, endpoint=False))]
    c = stem_curve(s)
    n = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], 1)
    r = 0.026 + 0.006 * (1 - s)
    return c + n * r[:, None], n, s


def leaf(at, side, length, lift, twist):
    """Crea una hoja doblada en V con caída en la punta y calcula sus normales."""
    s, w = [a.ravel() for a in np.meshgrid(np.linspace(0, 1, 70), np.linspace(-1, 1, 25))]
    base = stem_curve(np.array(at))
    d = np.array([side * np.cos(lift), np.sin(lift), 0.25 * twist])
    d /= np.linalg.norm(d)
    wide = np.cross(d, [0, 0, 1.0])
    wide /= np.linalg.norm(wide)
    up = np.cross(wide, d)
    hw = 0.15 * np.sin(np.pi * np.clip(s, 0, 1)) ** 0.75 * length / 0.42
    p = (base + d * 0.07 + d * (s * length)[:, None] + wide * (w * hw)[:, None]
         + up * (0.05 * np.abs(w) - 0.10 * s ** 2)[:, None])
    # Derivadas numéricas para obtener el vector normal de cada punto
    du = np.gradient(p.reshape(25, 70, 3), axis=1).reshape(-1, 3)
    dv = np.gradient(p.reshape(25, 70, 3), axis=0).reshape(-1, 3)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    n *= np.sign(n @ up + 1e-9)[:, None]
    return p, n, s


# Precalculo estático de tallo y dos hojas opuestas
STEM_P, STEM_N, STEM_S = stem()
LEAF_AT = [0.32, 0.55]
LEAVES = [leaf(LEAF_AT[0], -1, 0.42, 0.35, 1), leaf(LEAF_AT[1], 1, 0.36, 0.45, -1)]

# ============================================================================
# Sépalos
# ============================================================================

SEP_S, SEP_W = [x.ravel() for x in np.meshgrid(np.linspace(0, 1, 34), np.linspace(-1, 1, 9))]
SEP_ANGLES = TAU * np.arange(5) / 5 + 0.3
SEP_COS = np.cos(SEP_ANGLES)
SEP_SIN = np.sin(SEP_ANGLES)


def sepals(open_):
    """Genera los 5 sépalos; se pliegan más hacia atrás a medida que open_ sube."""
    s, w = SEP_S, SEP_W
    beta = (1.05 + 0.35 * open_) + (0.55 + 0.75 * open_) * s
    L = 0.36 - 0.06 * open_
    sin_b, cos_b = np.sin(beta), np.cos(beta)
    r = 0.045 + L * s * sin_b
    ang = SEP_ANGLES[:, None] + w[None, :] * 0.10 * (1 - s[None, :]) ** 1.3 / np.maximum(r[None, :] / 0.2, 0.25)
    y = HEAD_Y + 0.02 + L * s * cos_b
    ca, sa = np.cos(ang), np.sin(ang)
    p = np.stack([ca * r[None, :], np.broadcast_to(y[None, :], ang.shape), sa * r[None, :]], -1).reshape(-1, 3)
    n = np.stack([ca * cos_b[None, :], np.broadcast_to(-sin_b[None, :], ang.shape), sa * cos_b[None, :]], -1).reshape(-1, 3)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return p, n


N_SEPAL = 5 * len(SEP_S)

# ============================================================================
# Floración / Pétalos (superficie en espiral interpolada desde un capullo)
# ============================================================================

NT, NX = 1300, 40
TH, XX = np.meshgrid(np.linspace(2.2 * np.pi, 20 * np.pi, NT), np.linspace(0, 1, NX))
THN = (TH - TH.min()) / (TH.max() - TH.min())           # 0 exterior -> 1 centro
PETAL_ID = np.floor(3.6 * TH / TAU).astype(int)
SIZE = 0.80

# Términos precalculados para acelerar petals(open_)
SIN_TH, COS_TH = np.sin(TH), np.cos(TH)
X_MOD = 1 - 0.5 * (1.25 * (1 - np.mod(3.6 * TH, TAU) / np.pi) ** 2 - 0.25) ** 2
BUD_R = 0.170 * XX ** 0.70 * (1 - XX) ** 0.75 / 0.367 * (1 - 0.30 * THN) + 0.003
BUD_Y = HEAD_Y + 0.03 + 0.52 * XX * (1 - 0.06 * THN)
BUD_P = np.stack([BUD_R * SIN_TH, BUD_Y, BUD_R * COS_TH], -1)
OUT_DIR = np.stack([SIN_TH, np.full_like(TH, 0.2), COS_TH], -1)
EDGE_MASK = (XX > 0.93).reshape(-1)


def petals(open_):
    """Calcula puntos, normales y máscara de borde de los pétalos según apertura open_."""
    A = 1.60 + 4.00 * open_
    phi = (np.pi / 2) * np.exp(-TH / (A * np.pi))
    sin_p, cos_p = np.sin(phi), np.cos(phi)
    yy = 1.95653 * XX ** 2 * (1.27689 * XX - 1) ** 2 * sin_p
    r = X_MOD * (XX * sin_p + yy * cos_p)
    p = np.stack([r * SIN_TH, X_MOD * (XX * cos_p - yy * sin_p), r * COS_TH], -1) * SIZE
    p[..., 1] *= 0.84 + 0.16 * open_
    p[..., [0, 2]] *= 1.05 - 0.05 * open_
    p[..., 1] += HEAD_Y

    # Mezcla suave entre capullo cerrado (BUD_P) y flor abierta (p)
    w = float(smooth(np.array(open_ / 0.6)))
    if w < 1.0:
        p = BUD_P * (1.0 - w) + p * w

    du = np.gradient(p, axis=1)
    dv = np.gradient(p, axis=0)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n *= np.sign((n * OUT_DIR).sum(-1, keepdims=True) + 1e-9)
    return p.reshape(-1, 3), n.reshape(-1, 3), EDGE_MASK


@lru_cache(maxsize=64)
def petals_cached(open_q):
    """Caché de pétalos para valores cuantizados de apertura."""
    return petals(open_q)


PETAL_J = PETAL_ID.reshape(-1) - PETAL_ID.min()
PETAL_SJ = 1 - THN.reshape(-1)                          # 0 centro -> 1 exterior
PETAL_V = XX.reshape(-1)
PETAL_LOOSE = np.clip((PETAL_SJ - 0.45) / 0.55, 0, 1) * PETAL_V ** 2
PETAL_DEPTH = 0.74 + 0.26 * PETAL_SJ


def bloom(t):
    """Curva de apertura: 0 = capullo cerrado, 1 = floración completa."""
    u = np.clip((t - 5.5) / 9.0, 0, 1)
    return u * (2 - u) * 0.55 + u * u * (3 - 2 * u) * 0.45


# ============================================================================
# Orden de revelado progresivo
# ============================================================================

O_STEM = STEM_S
O_LEAF = [LEAF_AT[k] + 0.05 + LEAVES[k][2] * 0.25 for k in range(2)]
O_SEPAL = 1.0 + 0.10 * np.tile(SEP_S, 5)
O_PETAL = 1.10 + PETAL_V * 0.42 + PETAL_SJ * 0.10
O_MAX = 1.66
DRAW = (0.3, 5.4)


def reveal(order, t):
    """Devuelve factor de aparición [0..1] y máscara del frente activo (tip)."""
    head = (t - DRAW[0]) / (DRAW[1] - DRAW[0]) * O_MAX
    soft = np.where(order >= 1.0, 0.09, 0.05)
    return smooth((head - order) / soft), (np.abs(head - order) < 0.03) & (order < 1.0)


# ============================================================================
# Cámara, iluminación y movimiento
# ============================================================================

CAM_TARGET = np.array([0.0, -0.05, 0.0])
CAM_EYE = np.array([0.0, 1.75, 4.0])
_FWD = (CAM_TARGET - CAM_EYE) / np.linalg.norm(CAM_TARGET - CAM_EYE)
_RIGHT = np.cross(_FWD, [0.0, 1.0, 0.0])
_RIGHT /= np.linalg.norm(_RIGHT)
_UP = np.cross(_RIGHT, _FWD)
VIEW_DIR = -_FWD
KEY_LIGHT = np.array([-0.35, 0.85, 0.65])
KEY_LIGHT /= np.linalg.norm(KEY_LIGHT)
HALF_K = (KEY_LIGHT + VIEW_DIR) / np.linalg.norm(KEY_LIGHT + VIEW_DIR)


def look(P):
    """Transforma puntos 3D al espacio de cámara (x derecha, y arriba, z profundidad)."""
    rel = P - CAM_EYE
    return rel @ _RIGHT, rel @ _UP, rel @ _FWD


def lights(t):
    """Devuelve luz principal, luz de contorno (rim) animada y vectores half."""
    rim = np.array([np.cos(t * 0.8), 0.4, np.sin(t * 0.8)])
    rim /= np.linalg.norm(rim)
    half_r = (rim + VIEW_DIR) / np.linalg.norm(rim + VIEW_DIR)
    return KEY_LIGHT, rim, HALF_K, half_r


def sway(t):
    """Balanceo lateral suave de la rosa a partir de t = 7 s."""
    return 0.22 * np.sin(max(t - 7.0, 0) * 0.35) * smooth((t - 7.0) / 4.0)


def rot_y(p, a):
    """Rota un arreglo de puntos 3D alrededor del eje Y."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * p[:, 0] + s * p[:, 2], p[:, 1], -s * p[:, 0] + c * p[:, 2]], 1)


# ============================================================================
# Sistemas de partículas: chispas, polvo brillante y gotas de rocío
# ============================================================================

SPK = np.random.default_rng(13).random((1600, 5))
SPK_A = SPK[:, 2] * TAU
SPK_V = np.stack([np.cos(SPK_A) * (0.3 + 0.5 * SPK[:, 3]), 0.3 + 0.7 * SPK[:, 4], np.sin(SPK_A) * (0.3 + 0.5 * SPK[:, 3])], 1)
SPK_KIND = np.where(SPK[:, 3] > 0.6, GLINT, DUST)


def sparks(t, tip_pts):
    """Chispas emitidas desde la punta de crecimiento mientras se dibuja la flor."""
    if len(tip_pts) == 0 or t > DRAW[1] + 0.2:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    k = (SPK[:, 0] * len(tip_pts)).astype(int)
    age = (t * 1.7 + SPK[:, 1]) % 1.0
    dt = age * 0.55
    p = tip_pts[k] + SPK_V * dt[:, None] - np.array([0.0, 0.7, 0.0]) * (dt * dt)[:, None]
    glow = (1 - age) ** 1.4 * (0.6 + 0.4 * np.sin(age * 25 + SPK_A))
    return p, glow, SPK_KIND


GLITTER = np.random.default_rng(21).random((700, 5))
GLITTER_KIND = np.select([GLITTER[:, 4] < 0.12, GLITTER[:, 4] < 0.3], [FIRE_B, FIRE_R], GLINT)


def glitter(t):
    """Nube lenta de partículas centelleantes alrededor de la rosa."""
    g = GLITTER
    a = g[:, 0] * TAU + t * (0.05 + 0.08 * g[:, 1])
    r = 0.55 + 1.6 * g[:, 2] ** 0.7
    y = -1.1 + 2.3 * g[:, 3] + 0.05 * np.sin(t * 0.6 + g[:, 4] * TAU)
    p = np.stack([np.cos(a) * r, y, np.sin(a) * r * 0.6 - 0.35], 1)
    tw = np.clip(np.sin(t * (1.2 + 2.5 * g[:, 1]) + g[:, 4] * 40), 0, 1) ** 6
    glow = (0.10 + 0.85 * tw) * smooth((t - 1.0 - g[:, 3] * 3.0) / 1.5)
    return p, glow, GLITTER_KIND


DEW = np.random.default_rng(31).random((40, 2))
DEW_OUTER = np.flatnonzero(PETAL_SJ > 0.55)
DEW_IDX = DEW_OUTER[(DEW[:, 0] * len(DEW_OUTER)).astype(int)]
DEW_PHASE = DEW[:, 1] * 30

# Selección de puntos bajos de pétalos donde cuelgan las gotas
_open = petals(1.0)[0]
_low = np.flatnonzero((PETAL_SJ > 0.7) & (PETAL_V > 0.82))
DROP_AT = _low[np.argsort(_open[_low, 1])[:400:67]]
DROP_T0 = 13.4 + np.array([0.0, 1.5, 2.8, 4.0])
SPLASH = np.random.default_rng(51).random((8, 2))
SPLASH_A = SPLASH[:, 0] * TAU
SPLASH_SP = 0.25 + 0.35 * SPLASH[:, 1]
G_DROP = 1.7


def dew_drops(t, flower):
    """Simula gotas colgando, cayendo por gravedad y salpicando al tocar FLOOR."""
    P, S, T = [], [], []
    for idx, t0 in zip(DROP_AT, DROP_T0):
        tau = t - t0
        if tau < 0:
            continue
        hang = 1.4
        start = flower[idx] + np.array([0.0, -0.012, 0.01])
        if tau < hang:
            # Gota hinchándose antes de soltarse
            g = 0.006 + 0.012 * tau / hang
            P.append(start + np.array([[0, 0, 0], [g, 0, 0], [-g, 0, 0], [0, -g, 0], [0, -2 * g, 0]]))
            S.append([0.8 + 0.5 * tau / hang] * 5)
            T.append([FIRE_B] * 5)
            continue
        u = tau - hang
        y = start[1] - 0.5 * G_DROP * u ** 2
        if y > FLOOR + 0.02:
            # Estela vertical durante la caída
            v = G_DROP * u
            for j, back in enumerate((0.0, 0.02, 0.04, 0.07, 0.10)):
                P.append(np.array([[start[0], y + back * min(v, 1.2), start[2]]]))
                S.append([1.3 - 0.22 * j])
                T.append([FIRE_B])
        else:
            # Salpicadura en el suelo
            w = u - np.sqrt(2 * (start[1] - FLOOR) / G_DROP)
            if w > 0.7:
                continue
            px = start[0] + np.cos(SPLASH_A) * SPLASH_SP * w
            pz = start[2] + np.sin(SPLASH_A) * SPLASH_SP * w * 0.5
            py = FLOOR + 0.02 + 0.9 * SPLASH_SP * w - 0.5 * G_DROP * w ** 2
            ok = py >= FLOOR
            P.append(np.stack([px, py, pz], 1)[ok])
            S.append(np.full(ok.sum(), 0.9 * (1 - w / 0.7)))
            T.append(np.full(ok.sum(), FIRE_B))
    if not P:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    return np.concatenate(P), np.concatenate([np.asarray(x, float) for x in S]), np.concatenate([np.asarray(x, int) for x in T])


# ============================================================================
# Ensamblado de la escena 3D
# ============================================================================

_LP = [lf[0] for lf in LEAVES]
_LN = [lf[1] for lf in LEAVES]
_BASE_KIND = np.concatenate([
    np.full(len(STEM_P), STEM),
    np.full(len(_LP[0]) + len(_LP[1]), LEAF),
    np.full(N_SEPAL, SEPAL),
])
_BASE_PART = np.concatenate([
    np.zeros(len(STEM_P), int),
    np.ones(len(_LP[0]), int),
    np.full(len(_LP[1]), 2),
    np.full(N_SEPAL, 3),
])
_BASE_ORDER = np.concatenate([O_STEM] + O_LEAF + [O_SEPAL, O_PETAL])
_BASE_LEN = len(STEM_P) + len(_LP[0]) + len(_LP[1]) + N_SEPAL


def scene(t):
    """Construye geometría, iluminación, reflejo y partículas para el instante t."""
    yaw = sway(t)
    op = float(bloom(t))
    op_q = round(op, 4)
    pp, pn, pedge = petals_cached(op_q)
    sep_p, sep_n = sepals(op)

    body = np.concatenate([STEM_P, _LP[0], _LP[1], sep_p, pp])
    normal = np.concatenate([STEM_N, _LN[0], _LN[1], sep_n, pn])
    kind = np.concatenate([_BASE_KIND, np.where(pedge, EDGE, PETAL)])
    part = np.concatenate([_BASE_PART, 10 + PETAL_J])
    k, tip = reveal(_BASE_ORDER, t)

    # Retraso inercial y ligera ondulación en pétalos exteriores
    vel = (sway(t + 0.05) - sway(t - 0.05)) / 0.1
    fi0 = len(body) - len(pp)
    loose = PETAL_LOOSE * op
    ripple = 0.010 * np.sin(t * 2.4 + PETAL_J * 1.7) * smooth((t - 8.0) / 2.0)
    body[fi0:, 0] += -0.10 * vel * loose
    body[fi0:, 1] += (ripple - 0.006 * np.abs(vel)) * loose
    body = rot_y(body, yaw)
    normal = rot_y(normal, yaw)

    # Sombreado difuso + especular + oscurecimiento interior del capullo
    key, rim, half_k, half_r = lights(t)
    diff = np.clip(normal @ key, 0, 1)
    spec = np.clip(normal @ half_k, 0, 1) ** 24 + 0.7 * np.clip(normal @ half_r, 0, 1) ** 18
    is_petal = kind >= PETAL
    depth = np.concatenate([np.ones(fi0), PETAL_DEPTH])
    shade = (0.62 + 0.60 * diff + np.where(is_petal, 0.35, 0.25) * spec) * depth

    # Brillos de rocío en pétalos exteriores cuando la flor está casi abierta
    if op > 0.85:
        idx = DEW_IDX + fi0
        tw = np.clip(np.sin(t * 3 + DEW_PHASE), 0, 1) ** 8
        kind[idx] = np.where(tw > 0.4, GLINT, kind[idx])
        shade[idx] = np.maximum(shade[idx], 0.6 + 0.6 * tw)

    # Aplica máscara de revelado progresivo
    revealed = k >= 0.96
    part = np.where(revealed, part, -2)
    shade = np.where(revealed, shade, np.where(tip, 1.2, 0.0))
    kind = np.where(revealed, kind, np.where(tip, GLINT, DUST))

    # Reflejo simétrico respecto al suelo
    refl = body.copy()
    refl[:, 1] = 2 * FLOOR - refl[:, 1]
    rs = np.where(revealed, 0.18 * np.clip(shade, 0, 1.2), 0.0)

    # Combina cuerpo, reflejo y partículas
    sp, ss, st = sparks(t, body[tip])
    gp, gs, gt = glitter(t)
    dp, ds, dt_ = dew_drops(t, body[fi0:])
    P = np.concatenate([body, refl, gp, sp, dp])
    shade = np.concatenate([shade, rs, gs, ss, ds])
    tag = np.concatenate([kind, np.full(len(refl), REFL), gt, st, dt_])
    pp_ = np.concatenate([part, np.full(len(P) - len(part), -1)])
    return P, shade, tag, pp_, {"bloom": op, "deg": float(np.degrees(yaw) % 360)}


# ============================================================================
# Rasterizado ASCII, bordes y destellos
# ============================================================================

def outline_letter(gx, gy):
    """Elige el carácter de contorno según la dirección del gradiente (gx, gy)."""
    ax, ay = np.abs(gx), np.abs(gy)
    c = np.where(ax > 2 * ay, AT["|"], np.where(ay > 2 * ax, np.where(gy > 0, AT["_"], AT["-"]),
                 np.where(gx * gy > 0, AT["/"], AT["\\"])))
    return np.where((ax + ay) == 0, AT["+"], c)


def rays(char, lum, tag, cy, cx, reach, rows, cols, strength=1.0):
    """Dibuja rayos en cruz y diagonales alrededor de un punto brillante."""
    for dist in range(1, reach + 1):
        fade = (1 - dist / (reach + 1)) * strength
        for (dy, dx, ch) in ((0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")):
            yy, xx = cy + dy * dist, cx + dx * dist * 2
            if 0 <= yy < rows and 0 <= xx < cols and lum[yy, xx] < fade:
                char[yy, xx], lum[yy, xx], tag[yy, xx] = AT[ch], fade, GLINT
        if dist <= reach // 2:
            for (dy, dx, ch) in ((1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")):
                yy, xx = cy + dy * dist, cx + dx * dist
                if 0 <= yy < rows and 0 <= xx < cols and lum[yy, xx] < fade * 0.7:
                    char[yy, xx], lum[yy, xx], tag[yy, xx] = AT[ch], fade * 0.7, GLINT
    char[cy, cx], lum[cy, cx] = AT["*"], 1.0


# Configuración de ventana, grilla ASCII y colores por categoría
TITLE = "Rose"
SIGN = ""
CW, CH, FONT_PX = 9, 14, 15
W, H = 1080, 960
COLS, ROWS = W // CW, H // CH
ASPECT = (COLS * CW) / (ROWS * CH)
TRAIL = 0.5
COLORS = np.array([[70, 214, 96], [52, 196, 84], [80, 206, 100], [255, 34, 64], [255, 120, 146], [255, 255, 255],
                   [255, 176, 204], [188, 220, 255], [255, 214, 150], [140, 60, 76]], np.float32) / 255
DIM, PINK = (110, 104, 120), (255, 122, 182)
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"

# Hashes espaciales precalculados para el parpadeo de caracteres
_GRID_R, _GRID_C = np.mgrid[0:ROWS, 0:COLS]
GRID_H = (_GRID_R * 7919 + _GRID_C * 104729) % 9973
GRID_H_MOD11 = GRID_H % 11
GRID_H_MOD7 = GRID_H % 7
IS_FIRE_MASK = np.array([k in (GLINT, FIRE_B, FIRE_R) for k in range(len(COLORS) + 2)], dtype=bool)


def frame(t, cols, rows, aspect):
    """Proyecta la escena a la grilla ASCII con Z-buffer, bordes, partículas y rayos."""
    P, shade, T, K, info = scene(t)
    x, y, z = look(P)
    F = 2.9
    zz = np.maximum(z, 0.2)
    sx = (0.5 + x / zz * F * 0.5) * cols
    sy = (0.5 - y / zz * F * 0.5 * aspect) * rows
    ix, iy = sx.astype(int), sy.astype(int)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (z > 0.2)

    # Z-buffer del cuerpo: conserva la profundidad mínima por celda
    b = ok & (K >= 0)
    bi, bj, bz, bk, bs, bt = iy[b], ix[b], z[b], K[b], shade[b], T[b]
    depth = np.full((rows, cols), 99.0)
    part = np.full((rows, cols), -1)
    lum = np.zeros((rows, cols))
    tag = np.zeros((rows, cols), int)
    if len(bz):
        np.minimum.at(depth, (bi, bj), bz)
        near = bz <= depth[bi, bj] + 1e-5
        part[bi[near], bj[near]] = bk[near]
        lum[bi[near], bj[near]] = bs[near]
        tag[bi[near], bj[near]] = bt[near]
    body = depth < 90.0

    # Detección de siluetas y bordes entre distintas piezas
    pp = np.pad(part, 1, constant_values=-1)
    pd = np.pad(depth, 1, constant_values=99)
    edge = np.zeros_like(body)
    gx = np.zeros((rows, cols))
    gy = np.zeros((rows, cols))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            nb = pp[1 + dy:rows + 1 + dy, 1 + dx:cols + 1 + dx]
            nz = pd[1 + dy:rows + 1 + dy, 1 + dx:cols + 1 + dx]
            out = body & ((nb < 0) | ((nb != part) & (nz > depth + 0.035)))
            gx += dx * out
            gy += dy * out
            if dx == 0 or dy == 0:
                edge |= out

    # Selección de caracteres interiores, bordes y destellos
    level = np.clip((lum * 3.2).astype(int), 0, 3)
    inside = FILL[level, (GRID_H + int(t * 4) + GRID_H_MOD11) % 12]
    sparkle = body & (tag == GLINT)
    char = np.where(body, np.where(edge, outline_letter(gx, gy), inside), 0)
    char = np.where(sparkle, AT["*"], char)
    lum = np.where(body, np.where(edge, np.maximum(0.85, lum), np.clip(0.45 + 0.55 * lum / 0.9, 0.45, 1)), 0)

    # Partículas y reflejo ordenados de atrás hacia adelante solo donde no quedan ocultos
    fx = ok & (K < 0) & (shade > 0.02)
    if np.any(fx):
        fz = z[fx]
        p_order = np.argsort(-fz)
        fi = iy[fx][p_order]
        fj = ix[fx][p_order]
        fs = shade[fx][p_order]
        ft = T[fx][p_order]
        fz = fz[p_order]
        keep = (~body[fi, fj]) | (depth[fi, fj] > fz)
        fi, fj, fs, ft = fi[keep], fj[keep], fs[keep], ft[keep]
        refl = FILL[np.clip((fs * 6).astype(int), 0, 1), (fi * 31 + fj) % 12]
        mote = np.where(fs > 0.7, AT["*"], np.where(fs > 0.35, AT["+"], AT["."]))
        char[fi, fj], lum[fi, fj], tag[fi, fj] = np.where(ft == REFL, refl, mote), np.clip(fs, 0, 1), ft
    else:
        fi = fj = np.empty(0, dtype=np.intp)
        fs = np.empty(0, dtype=np.float64)
        ft = np.empty(0, dtype=np.intp)

    # Rayos en los destellos más intensos, gotas y partículas brillantes
    score = np.where(sparkle, lum + GRID_H_MOD7 * 0.01, 0)
    for n, idx in enumerate(np.argsort(score.ravel())[::-1][:4]):
        if score.ravel()[idx] <= 0:
            break
        cy, cx = divmod(int(idx), cols)
        rays(char, lum, tag, cy, cx, int(4 + 6 * (0.5 + 0.5 * np.sin(t * 7 + n * 1.7))), rows, cols)
    if len(ft):
        drop = (ft == FIRE_B) & (fs > 1.0)
        for cy, cx in zip(fi[drop], fj[drop]):
            rays(char, lum, tag, int(cy), int(cx), 5, rows, cols)
        bright = (fs > 0.9) & ((ft == GLINT) | (ft == FIRE_B) | (ft == FIRE_R))
        for cy, cx, v in list(zip(fi[bright], fj[bright], fs[bright]))[:5]:
            rays(char, lum, tag, int(cy), int(cx), int(2 + 3 * min(v, 1.1)), rows, cols, strength=0.6)
    return char, lum, tag, info, int(body.sum())


# ============================================================================
# Renderizado con Pygame, estela, bloom y bucle principal
# ============================================================================

def hud(info):
    """Texto de estado para el HUD inferior izquierdo."""
    return f"bloom {info['bloom'] * 100:5.1f}%   sway {info['deg']:06.2f}°"


def glyphs():
    """Pre-renderiza cada carácter de CHARS en un atlas de máscaras en escala de grises."""
    font = pygame.font.SysFont(MONO, FONT_PX)
    atlas = []
    for ch in CHARS:
        s = pygame.Surface((CW, CH))
        g = font.render(ch, True, (255, 255, 255))
        s.blit(g, ((CW - g.get_width()) // 2, (CH - g.get_height()) // 2))
        atlas.append(pygame.surfarray.array3d(s)[:, :, 0].T.astype(np.float32) / 255)
    return np.stack(atlas)


class Canvas:
    """Compone la grilla ASCII coloreada y acumula una estela temporal."""

    def __init__(self, atlas):
        self.atlas = (atlas * 255).astype(np.uint8)
        self.shape = pygame.Surface((COLS * CW, ROWS * CH))
        self.trail = pygame.Surface((W, H))
        self.fade = (int(TRAIL * 255),) * 3
        self.needs_scale = self.shape.get_size() != (W, H)

    def reset(self):
        """Limpia la estela acumulada."""
        self.trail.fill((0, 0, 0))

    def draw(self, t):
        """Genera el fotograma t, le aplica color y lo mezcla en self.trail."""
        char, lum, tag, info, count = frame(t, COLS, ROWS, ASPECT)
        mask = self.atlas[char.T].transpose(0, 3, 1, 2).reshape(COLS * CW, ROWS * CH)
        mask_rgb = np.stack([mask, mask, mask], axis=-1)
        pygame.surfarray.blit_array(self.shape, mask_rgb)

        col = (COLORS[np.clip(tag, 0, len(COLORS) - 1)] * np.clip(lum, 0, 1)[..., None] * 255).astype(np.uint8)
        tint = pygame.surfarray.make_surface(col.transpose(1, 0, 2))
        if self.needs_scale:
            tint = pygame.transform.scale(tint, self.shape.get_size())
        self.shape.blit(tint, (0, 0), special_flags=pygame.BLEND_MULT)

        # Atenúa el frame anterior y conserva el máximo brillo por píxel
        self.trail.fill(self.fade, special_flags=pygame.BLEND_MULT)
        self.trail.blit(self.shape, (0, 0), special_flags=pygame.BLEND_MAX)
        return self.trail, info, count


def blur(surf, k, radius, tmp):
    """Desenfoca reusando un buffer temporal para evitar asignaciones por frame."""
    small = pygame.transform.smoothscale(surf, (W // k, H // k))
    if hasattr(pygame.transform, "gaussian_blur"):
        small = pygame.transform.gaussian_blur(small, max(1, radius // k))
    pygame.transform.smoothscale(small, (W, H), tmp)
    return tmp


def glow_layer(surf, amount, out):
    """Escala la intensidad de una capa de resplandor en un buffer reutilizable."""
    out.blit(surf, (0, 0))
    out.fill((int(255 * amount),) * 3, special_flags=pygame.BLEND_MULT)
    return out


def window_size():
    """Ajusta el tamaño de la ventana si la pantalla es más pequeña o tiene escalado."""
    info = pygame.display.Info()
    k = 1.0
    if info.current_w > 0 and info.current_h > 0:
        k = min(1.0, 0.85 * info.current_h / H, 0.95 * info.current_w / W)
    return int(W * k), int(H * k)


def main():
    """Inicializa Pygame, gestiona eventos/controles y ejecuta el bucle de animación."""
    pygame.init()
    size = window_size()
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(TITLE)
    screen = pygame.Surface((W, H))
    blur_a = pygame.Surface((W, H))
    blur_b = pygame.Surface((W, H))
    glow_a = pygame.Surface((W, H))
    glow_b = pygame.Surface((W, H))
    small = pygame.font.SysFont(MONO, 17)
    canvas, clock = Canvas(glyphs()), pygame.time.Clock()
    t, paused = 0.0, False
    art, info, count = canvas.draw(t)
    dirty = True

    while True:
        # Procesamiento de eventos de ventana y teclado
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                t = 0.0
                canvas.reset()
                art, info, count = canvas.draw(t)
                dirty = True
            if e.type == pygame.KEYDOWN and e.key == pygame.K_s:
                pygame.image.save(screen, str(Path(__file__).with_name(f"rose_{int(time.time())}.png")))

        # Avance del reloj y actualización de la simulación
        dt = clock.tick(30) / 1000
        if not paused:
            t += min(dt, 1 / 15)
            if t > LOOP:
                t = 0.0
                canvas.reset()
            art, info, count = canvas.draw(t)
            dirty = True

        # Composición final (base + dos capas de bloom + HUD) solo cuando hay cambios
        if dirty:
            screen.fill((0, 0, 0))
            screen.blit(art, (0, 0))
            screen.blit(glow_layer(blur(art, 4, 5, blur_a), 0.75, glow_a), (0, 0), special_flags=pygame.BLEND_ADD)
            screen.blit(glow_layer(blur(art, 8, 22, blur_b), 0.45, glow_b), (0, 0), special_flags=pygame.BLEND_ADD)
            y = H - 70
            if SIGN:
                screen.blit(small.render(SIGN, True, (120, 112, 128)), (64, y - 26))
            screen.blit(small.render(hud(info), True, DIM), (64, y))
            screen.blit(small.render(f"letters {count:05,d}", True, DIM), (64, y + 26))
            tt = small.render(f"{'●' if int(t * 2) % 2 == 0 else ' '} t {t:05.2f}s", True, PINK)
            screen.blit(tt, (W - 64 - tt.get_width(), 30))
            dirty = False

        # Presentación en pantalla
        window.blit(screen if size == (W, H) else pygame.transform.smoothscale(screen, size), (0, 0))
        pygame.display.flip()


if __name__ == "__main__":
    sys.exit(main())