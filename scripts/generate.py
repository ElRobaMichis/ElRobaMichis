"""
Genera los GIFs ASCII animados del perfil de GitHub.

    python scripts/generate.py            # usa estadísticas reales (requiere GH_TOKEN o `gh`)
    python scripts/generate.py --offline  # usa scripts/stats.json

Salida en assets/: banner.webp, medusa.webp, stats.webp, avatar.png (GIF=1 también genera .gif)
Todo a 30 fps y en loop perfecto (180 fotogramas = 6 s).
"""
import argparse, datetime, gzip, json, math, os, shutil, subprocess, sys, tempfile, urllib.request
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, 'assets')
FONT_PATH = os.path.join(HERE, 'GeistMono.ttf')
USER = os.environ.get('GH_USER', 'ElRobaMichis')

FPS, T = 30, 180                       # 6 s por loop
S = 2                                  # escala de render (2× para pantallas retina)
CW, CH = 12 * S, 14 * S                # celda: 12×14 px en pantalla
RAMP = " .'`:;!otS%X8#@"
PAGE = np.array([7, 15, 18], float)
CARD_BG = np.array([7, 15, 18], float)
BORDER = np.array([27, 41, 46], float)
DIM_TXT = (88, 128, 134)
PAL_LO = np.array([[5, 15, 17], [6, 15, 17], [5, 15, 19], [3, 17, 25], [1, 22, 31], [1, 26, 36], [2, 32, 43],
                   [2, 38, 50], [4, 44, 56], [6, 52, 63], [10, 59, 70], [15, 68, 77], [22, 76, 83],
                   [32, 82, 89], [43, 90, 98]], float)
PAL_HI = np.array([[0, 0, 0]] * 7 + [[125, 169, 186], [130, 172, 185], [134, 177, 187], [138, 182, 190],
                   [145, 186, 193], [152, 191, 196], [165, 200, 203], [173, 204, 208]], float)
P_INV = np.array([0, 0, 0, 0, 0, 0, 0, .01, .07, .21, .35, .47, .65, .85, .93])
FG_LO, FG_HI = 135, -150


def font(px, weight=550):
    f = ImageFont.truetype(FONT_PATH, px)
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass
    return f


# ---------------------------------------------------------------------------
# Motor de celdas (mismas reglas que la medusa)
# ---------------------------------------------------------------------------
class Atlas:
    """Máscaras antialiasadas de cada carácter de la rampa para un tamaño de celda."""
    def __init__(self, cw, ch, px):
        k = 4
        f = font(px * k)
        self.m = np.zeros((len(RAMP), ch, cw), np.float32)
        for i, c in enumerate(RAMP):
            if c == ' ':
                continue
            im = Image.new('L', (cw * k, ch * k), 0)
            ImageDraw.Draw(im).text((cw * k / 2, ch * k / 2 - k * 0.5 * S), c, font=f, fill=255, anchor='mm')
            self.m[i] = np.asarray(im.resize((cw, ch), Image.BOX), np.float32) / 255
        self.cw, self.ch = cw, ch


def hash01(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.random(shape)


def render_cells(atlas, idx, inv, lo=None, gap=1):
    """idx: (R,C) 0..14, inv: (R,C) bool, lo: (R,C,3) color base opcional → imagen RGB float."""
    R, C = idx.shape
    cw, ch = atlas.cw, atlas.ch
    base = PAL_LO[idx] if lo is None else lo
    bg = np.where(inv[..., None], PAL_HI[idx], base)
    fg = np.clip(bg + np.where(inv, FG_HI, FG_LO)[..., None], 0, 255)
    empty = idx == 0
    bg[empty] = PAGE
    fg[empty] = PAGE
    m = atlas.m[idx]                                        # R,C,ch,cw
    img = bg[:, :, None, None, :] + (fg - bg)[:, :, None, None, :] * m[..., None]
    if gap:                                                 # separación oscura entre celdas
        img[:, :, :, cw - gap:, :] = img[:, :, :, cw - gap:, :] * 0.55 + PAGE * 0.45
        img[:, :, ch - gap:, :, :] = img[:, :, ch - gap:, :, :] * 0.75 + PAGE * 0.25
        img[empty] = PAGE
    img = img.transpose(0, 2, 1, 3, 4).reshape(R * ch, C * cw, 3)
    # rejilla tenue sobre el fondo
    grid = np.zeros(img.shape[:2], bool)
    grid[:, cw - 1::cw] = True
    grid[ch - 1::ch, :] = True
    emp = np.repeat(np.repeat(empty, ch, 0), cw, 1)
    img[grid & emp] += 4
    return img


def levels_to_cells(L, noise_char, noise_inv):
    """L: nivel 0..1 → (idx, inv) con el mismo tramado estático que la medusa."""
    idx = np.clip(np.floor(L * 15 + noise_char * 0.9), 0, 14).astype(int)
    inv = noise_inv < P_INV[idx]
    return idx, inv


# ---------------------------------------------------------------------------
# Marco de tarjeta (esquinas redondeadas transparentes)
# ---------------------------------------------------------------------------
def card_canvas(w, h, radius=12 * S):
    img = np.tile(CARD_BG, (h, w, 1))
    mask = Image.new('L', (w * 4, h * 4), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), radius * 4, fill=255)
    alpha = np.asarray(mask.resize((w, h), Image.BOX), float) / 255
    border = Image.new('L', (w * 4, h * 4), 0)
    ImageDraw.Draw(border).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), radius * 4, outline=255, width=4 * S)
    b = np.asarray(border.resize((w, h), Image.BOX), float)[..., None] / 255
    return img, alpha, b


def finish(img, alpha, border):
    img = img * (1 - border) + BORDER * border
    return np.dstack([np.clip(img, 0, 255), alpha * 255]).astype(np.uint8)


def write_gif(frames, path, max_colors=128):
    """WebP animado (siempre) y GIF opcional (GIF=1). 30 fps, loop infinito."""
    tmp = tempfile.mkdtemp()
    try:
        for i, f in enumerate(frames):
            Image.fromarray(f).save(os.path.join(tmp, f'{i:04d}.png'))
        pat = os.path.join(tmp, '%04d.png')
        wp = path[:-4] + '.webp'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i', pat, '-c:v', 'libwebp_anim',
                        '-lossless', '0', '-quality', os.environ.get('WEBP_QUALITY', '80'),
                        '-compression_level', '6', '-loop', '0', wp], check=True)
        print(f'  {os.path.basename(wp)}: {os.path.getsize(wp) / 1e6:.2f} MB')
        if os.environ.get('GIF'):
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i', pat, '-vf',
                            f'split[a][b];[a]palettegen=max_colors={max_colors}:reserve_transparent=1:stats_mode=full[p];'
                            f'[b][p]paletteuse=dither=none:alpha_threshold=128', '-loop', '0', path], check=True)
            print(f'  {os.path.basename(path)}: {os.path.getsize(path) / 1e6:.2f} MB')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Banner: columnas de luz que se mecen y "llueven" hacia abajo
# ---------------------------------------------------------------------------
def banner():
    cols, rows = 70, 20
    W, H = cols * CW, rows * CH
    atlas = Atlas(CW, CH, 11 * S)
    nc = hash01((rows, cols), 11) - 0.5
    ni = hash01((rows, cols), 12)
    x = np.arange(cols)[None, :] + 0.5
    y = np.arange(rows)[:, None] + 0.5
    rng = np.random.default_rng(3)
    bands = []
    for k in range(9):
        bands.append(dict(x0=rng.uniform(0, cols), amp=rng.uniform(1.5, 5), w=rng.uniform(2.2, 5.0),
                          ph=rng.uniform(0, 2 * np.pi), sw=rng.integers(1, 3), pulse=rng.integers(1, 3),
                          pph=rng.uniform(0, 2 * np.pi), gain=rng.uniform(.75, 1.05),
                          fall=rng.integers(1, 4) * rng.choice([1, 1, -1]), lam=rng.uniform(5, 11)))
    img0, alpha, border = card_canvas(W, H)
    frames = []
    for t in range(T):
        p = 2 * np.pi * t / T
        L = np.zeros((rows, cols))
        for b in bands:
            cx = b['x0'] + b['amp'] * np.sin(b['sw'] * p + b['ph'])
            dx = (x - cx + cols / 2) % cols - cols / 2          # envolvente horizontal periódica
            prof = np.exp(-(dx / b['w']) ** 2)
            inten = b['gain'] * (0.65 + 0.35 * np.sin(b['pulse'] * p + b['pph']))
            # textura que cae a lo largo de la columna (periódica en el loop)
            tex = 0.80 + 0.13 * np.sin(2 * np.pi * y / (b['lam'] * 1.8) - b['fall'] * p + b['ph']) \
                + 0.07 * np.sin(2 * np.pi * y / (b['lam'] * 0.6) - 2 * b['fall'] * p + 1.7 * b['ph'])
            L = np.maximum(L, prof * inten * tex)
        L = 0.22 + 0.78 * L + 0.06 * np.sin(2 * np.pi * x / 23 + p) * np.sin(2 * np.pi * y / 9 - p)   # fondo de ':' y ';'
        idx, inv = levels_to_cells(np.clip(L, 0, 1), nc, ni)
        img = render_cells(atlas, idx, inv)
        frames.append(finish(img, alpha, border))
    write_gif(frames, os.path.join(ASSETS, 'banner.gif'))
    return frames[0]


# ---------------------------------------------------------------------------
# 2. Tarjeta medusa (datos de la medusa en loop, re-muestreados a celdas grandes)
# ---------------------------------------------------------------------------
def medusa(w, h):
    raw = np.frombuffer(gzip.decompress(open(os.path.join(HERE, 'medusa.bin.gz'), 'rb').read()), np.uint8)
    D = raw.reshape(-1, 36, 71, 4).astype(float)
    nfr = D.shape[0]
    lvl = D[..., 0]                                           # 0..14
    rgb = D[..., 1:]
    hi = rgb.mean(-1) > 125
    base = np.where(hi[..., None], rgb - 128, rgb)            # color base (fondo "normal")
    pad = 14 * S
    cols, rows = (w - 2 * pad) // CW, (h - 2 * pad) // CH
    atlas = Atlas(CW, CH, 11 * S)
    nc = hash01((rows, cols), 21) - 0.5
    ni = hash01((rows, cols), 22)
    # región de la medusa en la rejilla original → muestreo por áreas
    # misma proporción que la tarjeta: alto de la región según el ancho completo (71 cols)
    x0, x1 = 3, 60
    y0 = 0
    y1 = min(36, (x1 - x0) * (1290 / 71) * (rows * CH) / (cols * CW) / 20)
    ys = np.linspace(y0, y1, rows + 1)
    xs = np.linspace(x0, x1, cols + 1)
    img0, alpha, border = card_canvas(w, h)
    frames = []
    for t in range(T):
        f = int(round(t * nfr / T)) % nfr
        Lsrc, Bsrc = lvl[f], base[f]
        L = np.zeros((rows, cols)); col = np.zeros((rows, cols, 3))
        for r in range(rows):
            for c in range(cols):
                a, b = int(ys[r]), max(int(ys[r]) + 1, int(math.ceil(ys[r + 1])))
                d, e = int(xs[c]), max(int(xs[c]) + 1, int(math.ceil(xs[c + 1])))
                blk = Lsrc[a:b, d:e]
                L[r, c] = (blk.mean() * 0.6 + blk.max() * 0.4) / 14
                wgt = blk[..., None] + 1e-3
                col[r, c] = (Bsrc[a:b, d:e] * wgt).sum((0, 1)) / wgt.sum((0, 1))
        idx, inv = levels_to_cells(L, nc, ni)
        lo = np.where(idx[..., None] > 0, 0.5 * col + 0.5 * PAL_LO[idx], PAGE)
        cells = render_cells(atlas, idx, inv, lo)
        img = img0.copy()
        img[pad:pad + rows * CH, pad:pad + cols * CW] = cells
        frames.append(finish(img, alpha, border))
    write_gif(frames, os.path.join(ASSETS, 'medusa.gif'))
    return frames[0]


# ---------------------------------------------------------------------------
# 3. Tarjeta de estadísticas
# ---------------------------------------------------------------------------
DIGITS = {
    '0': ['###', '#.#', '#.#', '#.#', '###'], '1': ['.#.', '##.', '.#.', '.#.', '###'],
    '2': ['###', '..#', '###', '#..', '###'], '3': ['###', '..#', '###', '..#', '###'],
    '4': ['#.#', '#.#', '###', '..#', '..#'], '5': ['###', '#..', '###', '..#', '###'],
    '6': ['###', '#..', '###', '#.#', '###'], '7': ['###', '..#', '..#', '..#', '..#'],
    '8': ['###', '#.#', '###', '#.#', '###'], '9': ['###', '#.#', '###', '..#', '###'],
    '.': ['...', '...', '...', '...', '.#.'], ',': ['...', '...', '...', '...', '.#.'],
}


def stats_card(w, h, st):
    pad = 24 * S
    img0, alpha, border = card_canvas(w, h)
    base = Image.fromarray(img0.astype(np.uint8))
    d = ImageDraw.Draw(base)
    small, big = font(11 * S, 500), font(26 * S, 500)
    d.text((pad, pad), 'contributions in the last year', font=small, fill=DIM_TXT)
    # números de la derecha
    rx = int(w * 0.66)
    d.text((rx, pad + 16 * S), f"{st['week']:,}".replace(',', '.'), font=big, fill=(226, 240, 242))
    d.text((rx, pad + 46 * S), 'this week', font=small, fill=DIM_TXT)
    d.text((rx, pad + 62 * S), f"{st['stars']:,}".replace(',', '.'), font=big, fill=(226, 240, 242))
    d.text((rx, pad + 92 * S), 'stars', font=small, fill=DIM_TXT)
    today = datetime.date.today()
    months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
    d.text((pad, h - pad - 10 * S), '12 months ago', font=small, fill=(62, 96, 102))
    upd = f"updated {today.day} {months[today.month - 1]}"
    d.text((w - pad - d.textlength(upd, font=small), h - pad - 10 * S), upd, font=small, fill=(62, 96, 102))
    img0 = np.asarray(base, float)

    # --- número grande: dígitos de 3×5 celdas ---
    total = f"{st['total']:,}".replace(',', '.')
    dc_w, dc_h = 13 * S, 14 * S
    datlas = Atlas(dc_w, dc_h, 11 * S)
    glyph_cols = []
    for ch in total:
        g = DIGITS[ch]
        if ch in '.,':
            g = [row[1] for row in g]
            glyph_cols += [[r for r in g]]
        else:
            for c in range(3):
                glyph_cols.append([row[c] for row in g])
        glyph_cols.append(['.'] * 5)
    on = np.array([[col[r] == '#' for col in glyph_cols[:-1]] for r in range(5)])
    nR, nC = on.shape
    dx0, dy0 = pad, pad + 21 * S
    # --- barras: 26 barras de 2 semanas ---
    weeks = st['weeks'][-52:]
    weeks = [0] * (52 - len(weeks)) + weeks
    bars = np.array([weeks[i] + weeks[i + 1] for i in range(0, 52, 2)], float)
    bc_w, bc_h = 14 * S, 13 * S
    batlas = Atlas(bc_w, bc_h, 11 * S)
    bmax_rows = 4
    hts = np.where(bars > 0, np.maximum(1, np.round(bars / max(bars.max(), 1) * bmax_rows)), 0).astype(int)
    by0 = h - pad - 19 * S - bmax_rows * bc_h
    bx0 = pad

    ni_d = hash01((nR, nC), 31); ni_b = hash01((bmax_rows, 26), 32)
    frames = []
    for t in range(T):
        p = 2 * np.pi * t / T
        img = img0.copy()
        # dígitos: ola diagonal que recorre el número y hace "respirar" los caracteres
        rr, cc = np.mgrid[0:nR, 0:nC]
        wave = 0.5 + 0.5 * np.sin(p * 2 - (cc * 0.55 + rr * 0.35))
        L = np.where(on, 0.70 + 0.30 * wave, 0)
        idx = np.clip(np.floor(L * 15), 0, 14).astype(int)
        inv = on & (ni_d < 0.75 + 0.3 * wave)
        cells = render_cells(datlas, idx, inv, gap=2)
        img[dy0:dy0 + nR * dc_h, dx0:dx0 + nC * dc_w] = cells
        # barras: base de '!' y un barrido de luz de izquierda a derecha
        rr, cc = np.mgrid[0:bmax_rows, 0:26]
        level_from_bottom = bmax_rows - 1 - rr
        inside = level_from_bottom < hts[None, :]
        sweep = np.exp(-(((cc - (t / T) * 34 + 4) % 34 - 4) / 2.2) ** 2)    # periódico
        frac = (level_from_bottom + 1) / np.maximum(hts[None, :], 1)
        L = np.where(inside, 0.40 + 0.35 * frac + 0.30 * sweep, 0)
        L[bmax_rows - 1] = np.where(hts > 0, L[bmax_rows - 1], 0.08 + 0.1 * sweep[bmax_rows - 1])
        idx = np.clip(np.floor(L * 15), 0, 14).astype(int)
        inv = inside & (ni_b < P_INV[idx] + 0.5 * sweep)
        cells = render_cells(batlas, idx, inv, gap=2)
        img[by0:by0 + bmax_rows * bc_h, bx0:bx0 + 26 * bc_w] = cells
        frames.append(finish(img, alpha, border))
    write_gif(frames, os.path.join(ASSETS, 'stats.gif'))
    return frames[0]


# ---------------------------------------------------------------------------
# 4. Avatar ASCII (PNG estático, para subirlo como foto de perfil)
# ---------------------------------------------------------------------------
def avatar():
    src = os.path.join(HERE, 'avatar_src.png')
    if not os.path.exists(src):
        return
    im = Image.open(src).convert('RGB')
    cols = rows = 40
    atlas = Atlas(CW, CW, 9 * S)
    # 1) separar figura y fondo por distancia de color al fondo (muestreado en los bordes)
    big = np.asarray(im.resize((cols * 6, rows * 6), Image.BOX), float)
    edge = np.concatenate([big[:12].reshape(-1, 3), big[:, :12].reshape(-1, 3), big[:, -12:].reshape(-1, 3)])
    bgc = np.median(edge, 0)
    dist = np.sqrt(((big - bgc) ** 2).sum(-1))
    fgm = (dist > 28).astype(float)
    fgm = np.asarray(Image.fromarray((fgm * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(7)), float) / 255
    cover = fgm.reshape(rows, 6, cols, 6).mean((1, 3))
    # 2) dentro de la figura: luminancia con contraste estirado (percentiles)
    lum = (big @ [0.2126, 0.7152, 0.0722]).reshape(rows, 6, cols, 6)
    lum = (lum * fgm.reshape(rows, 6, cols, 6)).sum((1, 3)) / np.maximum(fgm.reshape(rows, 6, cols, 6).sum((1, 3)), 1)
    vals = lum[cover > 0.5]
    lo_, hi_ = np.percentile(vals, 4), np.percentile(vals, 97)
    n = np.clip((lum - lo_) / max(hi_ - lo_, 1), 0, 1) ** 0.8
    L = np.where(cover > 0.35, 0.22 + 0.72 * n, 0) * np.clip(cover * 1.6, 0, 1)
    idx, inv = levels_to_cells(L, hash01((rows, cols), 41) - 0.5, hash01((rows, cols), 42))
    img = render_cells(atlas, idx, inv)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(ASSETS, 'avatar.png'))
    print('  avatar.png')


# ---------------------------------------------------------------------------
def fetch_stats():
    q = '''query($login:String!){ user(login:$login){ contributionsCollection{ contributionCalendar{
      totalContributions weeks{ contributionDays{ contributionCount } } } }
      repositories(ownerAffiliations: OWNER, first: 100, isFork: false){ nodes{ stargazerCount } } } }'''
    token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if token:
        req = urllib.request.Request('https://api.github.com/graphql',
                                     data=json.dumps({'query': q, 'variables': {'login': USER}}).encode(),
                                     headers={'Authorization': f'bearer {token}'})
        data = json.load(urllib.request.urlopen(req))
    else:
        out = subprocess.run(['gh', 'api', 'graphql', '-f', f'query={q}', '-F', f'login={USER}'],
                             capture_output=True, text=True, check=True).stdout
        data = json.loads(out)
    u = data['data']['user']
    cal = u['contributionsCollection']['contributionCalendar']
    weeks = [sum(d['contributionCount'] for d in w['contributionDays']) for w in cal['weeks']]
    return {'total': cal['totalContributions'], 'week': weeks[-1], 'weeks': weeks,
            'stars': sum(n['stargazerCount'] for n in u['repositories']['nodes'])}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--only', default='banner,medusa,stats,avatar')
    args = ap.parse_args()
    os.makedirs(ASSETS, exist_ok=True)
    sp = os.path.join(HERE, 'stats.json')
    if args.offline:
        st = json.load(open(sp))
    else:
        st = fetch_stats()
        json.dump(st, open(sp, 'w'))
    print('stats:', {k: v for k, v in st.items() if k != 'weeks'})
    only = args.only.split(',')
    W_CARD, H_CARD = 415 * S, 232 * S
    if 'banner' in only: banner()
    if 'medusa' in only: medusa(W_CARD, H_CARD)
    if 'stats' in only: stats_card(W_CARD, H_CARD, st)
    if 'avatar' in only: avatar()
