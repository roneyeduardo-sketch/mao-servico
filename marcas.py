"""Modo marcação: em vez de traçar as linhas, indica coração, cabeça e vida com número e seta.
A posição vem dos pontos da mão (MediaPipe) num gabarito anatômico; a rede de linhas só ajusta
o padrão mais parecido dentro de uma biblioteca fixa, então a marca nunca cai em lugar absurdo."""
import math, itertools
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps
from mao import hl, sess, TC, S, mp, COL, HERE

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
PG = [[80,176],[96,146],[108,126],[130,120],[148,125],[166,136],[186,150],[186,200],[168,236],[134,246],[106,232],[88,204]]
NOMES = {'pt': ('Coração', 'Cabeça', 'Vida'), 'es': ('Corazón', 'Cabeza', 'Vida')}
_face = None


def face():
    global _face
    if _face is None:
        try:
            from mediapipe.tasks.python import vision as mpv
            from mediapipe.tasks import python as mpp
            _face = mpv.FaceDetector.create_from_options(mpv.FaceDetectorOptions(
                base_options=mpp.BaseOptions(model_asset_path=HERE + '/face.tflite'), min_detection_confidence=.8))
        except Exception:
            _face = False
    return _face


# ---------- biblioteca de padrões (gabarito 256, polegar à esquerda) ----------
def _bez(p0, p1, p2, n=30):
    t = np.linspace(0, 1, n)[:, None]
    return ((1-t)**2*np.array(p0) + 2*(1-t)*t*np.array(p1) + t**2*np.array(p2)).tolist()


def _lib():
    heart, head, life = {}, {}, {}
    for hs in (150, 157, 164):
        for nm, end, ctrl in (('longa', (106, 137), (140, 140)), ('meio', (116, 144), (145, 146)), ('curta', (128, 152), (152, 153))):
            dy = hs - 157
            heart[f'{nm}{hs}'] = _bez((172, hs), (ctrl[0], ctrl[1]+dy*.8), (end[0], end[1]+dy*.4))
    for ye in (166, 178, 192):
        for xe in (148, 164):
            head[f'{ye}_{xe}'] = _bez((97, 158), ((97+xe)/2, (158+ye)/2 - 3), (xe, ye))
    for ex in (114, 122, 130):
        for cx in (120, 134, 148):
            if cx >= ex - 6: life[f'{ex}_{cx}'] = _bez((101, 150), (cx, 180), (ex, 228))
    return {'heart': heart, 'head': head, 'life': life}


LIB = _lib()
PADRAO = {'heart': LIB['heart']['meio157'], 'head': LIB['head']['178_164'], 'life': LIB['life']['122_134']}


def _score(pmd, pts):
    v = [pmd[int(round(y)), int(round(x))] if 0 <= x < S-.5 and 0 <= y < S-.5 else 0 for x, y in pts]
    return float(np.mean(v))


def escolher(pm):
    """Escolhe, para cada linha, o padrão da biblioteca que mais bate com o mapa da rede."""
    pmd = cv2.dilate(cv2.GaussianBlur(pm.astype(np.float32), (0, 0), 1.2), np.ones((5, 5), np.uint8))
    cand = {}
    for k, lib in LIB.items():
        lst = []
        for nm, pts in lib.items():
            for d in (-4, 0, 4):
                sh = [(x, y+d) for x, y in pts] if k != 'life' else [(x+d, y) for x, y in pts]
                lst.append((_score(pmd, sh), nm, sh))
        lst.sort(key=lambda t: -t[0]); cand[k] = lst[:8]
    best = None
    for a, b, c in itertools.product(cand['heart'], cand['head'], cand['life']):
        hx = np.array([q[0] for q in a[2]]); hy = np.array([q[1] for q in a[2]]); o = np.argsort(hx)
        dentro = [(x, y) for x, y in b[2] if hx.min() <= x <= hx.max()]
        if dentro and min(y - np.interp(x, hx[o], hy[o]) for x, y in dentro) < 9: continue   # coração acima da cabeça
        s = a[0] + b[0] + c[0]
        if best is None or s > best[0]: best = (s, a, b, c)
    if best is None or best[0] < .15: return dict(PADRAO), 'padrao'
    return {'heart': best[1][2], 'head': best[2][2], 'life': best[3][2]}, round(best[0], 2)


FAIXA = {'heart': (.20, .75), 'head': (.50, .92), 'life': (.30, .70)}


def _normais(pts):
    pts = np.array(pts, float); out = []
    for i in range(len(pts)):
        a = pts[max(0, i-1)]; b = pts[min(len(pts)-1, i+1)]; t = b - a; L = np.hypot(*t) or 1
        out.append(np.array([-t[1], t[0]])/L)
    return out


def _dist_curva(q, pts):
    return float(np.min(np.hypot(*(np.array(pts, float) - q).T)))


def pontos(pm, can):
    """Para cada linha, lista de pontos (gabarito) ordenada do vinco mais forte para o mais fraco,
    sempre no trecho da própria linha e longe das outras duas (a ponta da seta cai no vinco real)."""
    p = cv2.GaussianBlur(pm.astype(np.float32), (0, 0), .8)
    at = lambda x, y: float(p[int(round(y)), int(round(x))]) if 0 <= x < S-.5 and 0 <= y < S-.5 else 0.0
    out = {}
    for k, pts in can.items():
        outras = [can[o] for o in can if o != k]
        lo, hi = FAIXA[k]; n = len(pts); nr = _normais(pts); cand = []
        for i in range(int(lo*(n-1)), int(hi*(n-1))+1):
            best = (0.0, np.array(pts[i], float))
            for d in range(-5, 6):
                q = np.array(pts[i], float) + d*nr[i]
                v = at(*q)
                if v > best[0] and all(_dist_curva(q, o) >= 9 for o in outras): best = (v, q)
            cand.append(best)
        # prefere vinco contínuo: média com os vizinhos
        vs = np.array([c[0] for c in cand]); sm = np.convolve(vs, np.ones(5)/5, mode='same')
        ordem = [cand[i][1] for i in np.argsort(-sm) if sm[i] >= .2]
        meio = np.array(pts[int((lo+hi)/2*(n-1))], float)
        out[k] = ordem[:12] + [meio]
    return out


def pontos_img(pil, P, linhas):
    """Ponta da seta no vinco real: mapa de vincos (black-hat) + direção do vinco parecida com a da linha,
    procurando só perto do padrão escolhido e longe das outras duas linhas."""
    g = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2GRAY)
    lw = float(np.hypot(*(P[5]-P[17])))
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    ks = max(5, int(lw/12)) | 1
    # desfoca antes: some a textura fina da pele (digitais) e ficam só os vincos largos, que são as linhas principais
    gl = cv2.GaussianBlur(g, (0, 0), max(1.5, lw/100))
    bh = cv2.morphologyEx(gl, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))).astype(np.float32)
    gb = cv2.GaussianBlur(g.astype(np.float32), (0, 0), max(1, lw/60))
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1)
    sg = max(2, lw/25)
    jxx = cv2.GaussianBlur(gx*gx, (0, 0), sg); jyy = cv2.GaussianBlur(gy*gy, (0, 0), sg); jxy = cv2.GaussianBlur(gx*gy, (0, 0), sg)
    teta = 0.5*np.arctan2(2*jxy, jxx-jyy) + np.pi/2      # direção do vinco
    Hh, Ww = g.shape
    ref = np.percentile(bh[int(max(0, P[:, 1].min())):int(min(Hh, P[:, 1].max())), int(max(0, P[:, 0].min())):int(min(Ww, P[:, 0].max()))], 98) + 1e-3
    W = max(4, int(lw*.16)); afast = lw*.16
    ang_lado = math.atan2(*(P[5]-P[17])[::-1])
    bh2 = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))).astype(np.float32), (0, 0), max(1, lw/250))
    R = max(2, int(lw*.02))
    def _refina(q):   # leva a ponta para o fundo do vinco mais próximo (atravessando o vinco)
        x, y = int(round(q[0])), int(round(q[1]))
        if not (0 <= x < Ww and 0 <= y < Hh): return q
        nv = np.array([math.cos(teta[y, x] - math.pi/2), math.sin(teta[y, x] - math.pi/2)])
        best, bq = -1, q
        for dd in range(-R, R+1):
            c = q + dd*nv; cx, cy = int(round(c[0])), int(round(c[1]))
            if 0 <= cx < Ww and 0 <= cy < Hh and bh2[cy, cx] > best: best, bq = bh2[cy, cx], c
        return bq
    out = {}
    for k, pts in linhas.items():
        pts = np.array(pts, float); n = len(pts); outros = [o for o in linhas if o != k]; linhas = {o: np.array(v, float) for o, v in linhas.items()}
        lo, hi = FAIXA[k]; cand = []
        for i in range(int(lo*(n-1)), int(hi*(n-1))+1):
            a = pts[max(0, i-1)]; b = pts[min(n-1, i+1)]; t = b - a; t = t/(np.hypot(*t)+1e-6); nr = np.array([-t[1], t[0]])
            ang_l = math.atan2(t[1], t[0]); best = (0.0, pts[i])
            Wk = int(lw*.28) if k == 'head' else W      # a cabeça varia muito de inclinação: procura numa faixa mais larga
            for d in range(-Wk, Wk+1, max(1, Wk//14)):
                q = pts[i] + d*nr; x, y = int(round(q[0])), int(round(q[1]))
                if not (0 <= x < Ww and 0 <= y < Hh): continue
                if any(np.min(np.hypot(*(linhas[o] - q).T)) < (lw*.07 if {k, o} == {'heart', 'head'} else afast) for o in outros): continue
                if k == 'head':
                    hp = linhas['heart'][np.argmin(np.hypot(*(linhas['heart'] - q).T))]
                    if np.dot(q - hp, P[9] - P[0]) > 0: continue   # nunca acima do coração
                if k == 'head':   # cabeça corre de lado a lado da palma (até ~50 graus de inclinação)
                    c = abs(math.cos(teta[y, x] - ang_lado)); c = c if c > .62 else 0
                else:
                    c = abs(math.cos(teta[y, x] - ang_l)); c = c if c > (.65 if k == 'life' else .8) else 0   # a vida real costuma ser mais inclinada que o padrão
                v = float(bh[y, x])/ref * c*c * (1 - (.3 if k == 'head' else .65)*abs(d)/Wk)   # coração e vida: o padrão já costuma estar no vinco, prefere o mais perto
                if v > best[0]: best = (v, q)
            cand.append(best)
        vs = np.array([c[0] for c in cand]); sm = np.convolve(vs, np.ones(5)/5, mode='same')
        out[k] = [_refina(cand[i][1]) for i in np.argsort(-sm) if sm[i] >= .12][:12]
    return out


# ---------- análise ----------
def analyze(path):
    """Retorna (pil, P, linhas_na_imagem, info) ou levanta ValueError('sem_mao') com info['motivo']."""
    pil = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    if max(pil.size) > 1600: pil.thumbnail((1600, 1600))
    W, H = pil.size; rgb = np.array(pil)
    det = hl().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not det.hand_landmarks: raise Recusa('sem_mao')
    lm = det.hand_landmarks[0]
    Pn = np.array([[q.x, q.y] for q in lm]); P = Pn*[W, H]
    # palma inteira na foto (pulso e base dos dedos); dedos cortados tudo bem
    palma = Pn[[0, 1, 5, 9, 13, 17]]
    if palma.min() < -.03 or palma.max() > 1.03: raise Recusa('mao_cortada')
    lw = float(np.hypot(*(P[5]-P[17])))
    if lw < .12*min(W, H) or lw < 70: raise Recusa('mao_pequena')
    # a palma precisa ter tamanho coerente com os dedos (descarta mão de lado/fechada)
    if float(np.hypot(*(P[9]-P[0]))) < .6*lw: raise Recusa('mao_de_lado')
    f = face()
    if f:
        fd = f.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        for d in fd.detections:   # rosto grande na foto = selfie/print, não foto da palma
            if d.bounding_box.width > .6*lw: raise Recusa('rosto_na_foto')
    T = np.array([[TC[2*i]*S, TC[2*i+1]*S] for i in range(21)])
    best = None
    for flip_ in (True, False):
        pts = np.array([[((1-q.x) if flip_ else q.x)*W, q.y*H] for q in lm])
        sc = min(1, 1.2*np.hypot(*(T[5]-T[17])) / np.hypot(*(pts[5]-pts[17])))
        h, _ = cv2.findHomography((pts*sc).astype(np.float32), T.astype(np.float32), cv2.RANSAC, 5.0)
        if h is None: continue
        proj = cv2.perspectiveTransform((pts*sc)[None].astype(np.float32), h)[0]
        err = float(np.mean(np.hypot(*(proj-T).T)))
        if best is None or err < best[0]: best = (err, flip_, sc, h)
    if best is None: raise Recusa('sem_homografia')
    err, flip_, sc, h = best
    if err > 16: raise Recusa('mao_torta')   # pontos da mão não batem com uma palma aberta
    hi = np.linalg.inv(h)
    try:
        src = cv2.flip(rgb, 1) if flip_ else rgb
        small = cv2.resize(src, (max(1, int(W*sc)), max(1, int(H*sc))), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
        warp = cv2.warpPerspective(small, h, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        hsv = cv2.cvtColor(warp, cv2.COLOR_RGB2HSV)
        skin = (hsv[..., 0] <= 50) & (hsv[..., 1] >= 20) & (hsv[..., 2] >= 80)
        palm = np.zeros((S, S), np.uint8); cv2.fillPoly(palm, [np.array(PG, np.int32)], 1)
        img = warp.copy(); img[~(skin | (palm > 0))] = 255
        y = sess().run(['output'], {'input': (img.astype(np.float32)/255).transpose(2, 0, 1)[None]})[0]
        pm = 1 / (1 + np.exp(-y.astype(np.float64).reshape(S, S)))
        can, enc = escolher(pm)
        pts_alvo = pontos(pm, can)
    except Exception:
        can, enc = dict(PADRAO), 'padrao'; pts_alvo = None   # sem a rede, cai no gabarito: a marca continua no lugar certo
    def to_img(pts):
        q = cv2.perspectiveTransform(np.array(pts, np.float64)[None], hi)[0]
        return [((W - qx/sc) if flip_ else qx/sc, qy/sc) for qx, qy in q]
    linhas = {k: to_img(v) for k, v in can.items()}
    try:
        alvo = pontos_img(pil, P, linhas)
    except Exception:
        alvo = {}
    if pts_alvo:   # sem vinco claro na foto, usa o ponto da rede; por último o meio do padrão
        alvo = {k: list(alvo.get(k, [])) + to_img(v) for k, v in pts_alvo.items()}
    if alvo: linhas['_alvo'] = alvo
    info = {'encaixe': enc, 'erro_gabarito': round(err, 1)}
    if 'pm' in dir(): info['_pm'] = pm; info['_to_img'] = to_img
    return pil, P, linhas, info


class Recusa(ValueError):
    """Foto recusada. str() = 'sem_mao' para o fluxo da Leona; .motivo = detalhe."""
    def __init__(self, motivo):
        super().__init__('sem_mao'); self.motivo = motivo


# ---------- render ----------
def _crop(pil, P, ow):
    P0 = np.array(P, float)
    v = P[9]-P[0]; q = int(round(math.degrees(math.atan2(v[0], -v[1]))/90)) % 4   # gira só 90/180, sem faixa escura
    W, H = pil.size
    def rp(x, y):
        if q == 1: return (y, W-1-x)
        if q == 2: return (W-1-x, H-1-y)
        if q == 3: return (H-1-y, x)
        return (x, y)
    if q: pil = pil.transpose({1: Image.ROTATE_90, 2: Image.ROTATE_180, 3: Image.ROTATE_270}[q])
    P = np.array([rp(x, y) for x, y in P]); W0, H0 = pil.size
    Lp = float(np.hypot(*(P[9]-P[0])))
    x0, x1 = P[:, 0].min(), P[:, 0].max(); y0 = P[:, 1].min(); y1 = P[:, 1].max() + Lp*.12
    AR = .72; ch_ = max((y1-y0)*1.12, (x1-x0)*1.12/AR); cw_ = ch_*AR
    if cw_ > W0: cw_ = W0; ch_ = min(H0, cw_/AR)
    if ch_ > H0: ch_ = H0; cw_ = min(W0, ch_*AR)
    cx, cy = (x0+x1)/2, (y0+y1)/2
    bx = min(max(cx-cw_/2, 0), W0-cw_); by = min(max(cy-ch_/2, 0), H0-ch_)
    k = ow/cw_
    im = pil.crop((int(bx), int(by), int(bx+cw_), int(by+ch_))).resize((ow, int(round(ch_*k))), Image.LANCZOS).convert('RGBA')
    tr = lambda pts: [((rp(x, y)[0]-bx)*k, (rp(x, y)[1]-by)*k) for x, y in pts]
    return im, tr, np.array(tr(P0))


def render(pil, P, linhas, out_path, lang='pt-BR', ow=900):
    im, tr, Pc = _crop(pil, P, ow)
    L = {k: np.array(tr(v)) for k, v in linhas.items() if not k.startswith('_')}
    AL = {k: np.array(tr(v)) for k, v in linhas.get('_alvo', {}).items()}
    Wc, Hc = im.size
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    r = int(Wc*.045); f = ImageFont.truetype(FONT, int(r*1.15))
    # direções pelos eixos da própria mão: vale para mão girada, espelhada ou torta
    up = Pc[9]-Pc[0]; up = up/(np.linalg.norm(up)+1e-6)
    lado = Pc[5]-Pc[17]; lado = lado/(np.linalg.norm(lado)+1e-6)   # aponta para o lado do polegar
    alvo = {'heart': (.30, up - .15*lado), 'head': (.88, -up - .7*lado), 'life': (.55, lado - .25*up)}
    margem = r*1.2; leg_h = int(r*2.4)
    bolas = {}
    sep = .30*np.linalg.norm(Pc[5]-Pc[17])   # pontas de linhas diferentes nunca no mesmo vinco
    for n in ('life', 'heart', 'head'):
        t, dv = alvo[n]
        pts = L[n]
        # o ponto indicado precisa ficar dentro da área útil (fora da borda e da legenda): se não, anda pela linha
        dentro = lambda q: r*1.5 <= q[0] <= Wc-r*1.5 and r*1.5 <= q[1] <= Hc-leg_h-r*1.5
        cands = list(AL.get(n, [])) + [pts[i] for i in sorted(range(len(pts)), key=lambda i: abs(i/(len(pts)-1) - t))]
        sep_n = sep*.35 if linhas.get('_confia') else sep   # pontos vindos da IA de visão: confia na identificação da linha
        longe = lambda q: all(np.linalg.norm(q - v[0]) >= sep_n for v in bolas.values())
        p = next((q for q in cands if dentro(q) and longe(q)), None)
        if p is None: p = next((q for q in cands if dentro(q)), pts[int(t*(len(pts)-1))])
        dv = dv/np.linalg.norm(dv)
        b = p + dv*r*3.2
        b = np.array([min(max(b[0], margem), Wc-margem), min(max(b[1], margem), Hc-leg_h-margem)])
        bolas[n] = [p, b]
    # afasta bolinhas que se encostam
    ks = list(bolas)
    for _ in range(20):
        mexeu = False
        for i in range(3):
            for j in range(i+1, 3):
                a, c = bolas[ks[i]][1], bolas[ks[j]][1]; dd = c - a; dist = np.linalg.norm(dd)
                if dist < r*3.0:
                    u = dd/(dist+1e-6) if dist > 1e-3 else np.array([1.0, 0]); m = (r*3.0 - dist)/2 + 1
                    bolas[ks[i]][1] = a - u*m; bolas[ks[j]][1] = c + u*m; mexeu = True
        if not mexeu: break
    def _seg(c, a, b):
        ab = b - a; t = np.clip(np.dot(c - a, ab)/(np.dot(ab, ab)+1e-6), 0, 1); return np.linalg.norm(c - (a + t*ab))
    def _cruza(a, b, c, e):
        o = lambda p, q, t: np.sign((q[0]-p[0])*(t[1]-p[1]) - (q[1]-p[1])*(t[0]-p[0]))
        return o(a, b, c) != o(a, b, e) and o(c, e, a) != o(c, e, b)
    def _ok(n, b):
        if not (margem <= b[0] <= Wc-margem and margem <= b[1] <= Hc-leg_h-margem): return False
        for m, (pm_, bm) in bolas.items():
            if m == n: continue
            if np.linalg.norm(b - bm) < r*2.6: return False                 # bolinha encostando em bolinha
            if _seg(b, pm_, bm) < r*1.5: return False                      # bolinha em cima da seta da outra
            if _seg(bm, bolas[n][0], b) < r*1.5: return False              # minha seta passando na bolinha da outra
            if _cruza(bolas[n][0], b, pm_, bm): return False               # setas se cruzando
        return True
    for _ in range(3):
        for n in ks:
            p, b = bolas[n]
            if _ok(n, b): continue
            v = b - p; L0 = max(np.linalg.norm(v), r*2.6); a0 = math.atan2(v[1], v[0])
            for ang in (25, -25, 50, -50, 75, -75, 100, -100, 130, -130, 160, -160, 180):
                for esc in (1.0, 1.3, .85):
                    a1 = a0 + math.radians(ang); nb = p + L0*esc*np.array([math.cos(a1), math.sin(a1)])
                    if _ok(n, nb): bolas[n][1] = nb; break
                else: continue
                break
    for i, n in enumerate(('heart', 'head', 'life'), 1):
        p, b = bolas[n]; dv = (p - b); dist = np.linalg.norm(dv); dv = dv/(dist+1e-6)
        tip = p.copy(); ini = b + dv*r
        d.line([tuple(ini), tuple(tip)], fill=(255, 255, 255, 255), width=max(4, r//4))
        d.line([tuple(ini), tuple(tip)], fill=COL[n]+(255,), width=max(2, r//7))
        ah = -dv*r*.8; pr = np.array([-dv[1], dv[0]])*r*.5
        d.polygon([tuple(tip), tuple(tip+ah+pr), tuple(tip+ah-pr)], fill=COL[n]+(255,), outline=(255, 255, 255, 255))
        d.ellipse([b[0]-r, b[1]-r, b[0]+r, b[1]+r], fill=COL[n]+(255,), outline=(255, 255, 255, 255), width=max(2, r//6))
        d.text(tuple(b), str(i), font=f, fill=(255, 255, 255, 255), anchor='mm', stroke_width=2, stroke_fill=(60, 60, 60, 255))
    nomes = NOMES['es' if str(lang).lower().startswith('es') else 'pt']
    lf = ImageFont.truetype(FONT, int(r*.9)); y = Hc - leg_h/2 - 6
    d.rounded_rectangle([10, Hc-leg_h-6, Wc-10, Hc-6], radius=14, fill=(0, 0, 0, 150))
    x = 28
    for i, (n, nm) in enumerate(zip(('heart', 'head', 'life'), nomes), 1):
        d.ellipse([x, y-r*.55, x+r*1.1, y+r*.55], fill=COL[n]+(255,))
        d.text((x+r*.55, y), str(i), font=lf, fill='white', anchor='mm')
        d.text((x+r*1.4, y), nm, font=lf, fill='white', anchor='lm'); x += int(Wc/3)
    Image.alpha_composite(im, ov).convert('RGB').save(out_path, 'JPEG', quality=88)
    return out_path


if __name__ == '__main__':
    import sys
    try:
        pil, P, ln, info = analyze(sys.argv[1]); print(info); render(pil, P, ln, sys.argv[2])
    except Recusa as e:
        print('RECUSADA', e.motivo)
