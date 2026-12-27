"""Linhas da mão por modelo treinado com as correções do Roney (fora do ar).
1) MediaPipe acha os 21 pontos da mão (marcas.analyze, mesmas recusas).
2) Recorte da palma em pé (mesmo de gem2.palma) e pontos no recorte.
3) Regressão ridge: 21 pontos -> 3 linhas (8 pontos cada).
4) Encaixe no vinco: Hessiana na direção normal + programação dinâmica.
5) Ponta da seta: trecho de vinco mais nítido entre 10% e 90% da linha, longe das outras.
"""
import math, numpy as np, cv2
from PIL import Image
import marcas
PESOS = __file__.replace('modelo_linhas.py', 'modelo_linhas.json')
N = 8; NOMES = {'c': 'heart', 'h': 'head', 'v': 'life'}

def geo(pil, P):
    up = P[9]-P[0]; kq = int(round(math.degrees(math.atan2(up[0], -up[1]))/90.0)) % 4
    W, H = pil.size; im = pil.rotate(90*kq, expand=True)
    ida = lambda X, Y: [(X, Y), (Y, W-1-X), (W-1-X, H-1-Y), (H-1-Y, X)][kq]
    volta = lambda a, b: [(a, b), (W-1-b, a), (W-1-a, H-1-b), (b, H-1-a)][kq]
    Pr = np.array([ida(*p) for p in P]); lw = float(np.hypot(*(Pr[5]-Pr[17]))); pts = Pr[[0, 1, 2, 5, 9, 13, 17]]
    x0, y0 = pts.min(0)-lw*.12; x1, y1 = pts.max(0)+lw*.12
    x0, y0 = int(max(0, x0)), int(max(0, y0)); x1, y1 = int(min(im.size[0], x1)), int(min(im.size[1], y1))
    cr = im.crop((x0, y0, x1, y1)); s = 768/max(cr.size); cr = cr.resize((round(cr.width*s), round(cr.height*s)), Image.LANCZOS)
    to01 = lambda q: (lambda a, b: [(a-x0)/(x1-x0), (b-y0)/(y1-y0)])(*ida(*q))
    de01 = lambda q: volta(x0+q[0]*(x1-x0), y0+q[1]*(y1-y0))
    return cr, to01, de01

def resamp(p, n):
    p = np.array(p, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, d[-1], n); return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]

def _espelha(L): return L[1, 0] > L[17, 0]

def treinar(amostras, lam=.1, out=PESOS):
    """amostras: lista de (lm01 21x2, {'c':[[x,y]..],'h':..,'v':..})"""
    X, Y = [], []
    for L, corr in amostras:
        L = np.array(L, float); m = _espelha(L)
        if m: L[:, 0] = 1-L[:, 0]
        t = []
        for c in 'chv':
            q = resamp(corr[c], N)
            if m: q[:, 0] = 1-q[:, 0]
            t.append(q.ravel())
        X.append(L.ravel()); Y.append(np.concatenate(t))
    X, Y = np.array(X), np.array(Y); mx, my = X.mean(0), Y.mean(0); A = X-mx
    W = np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]), A.T@(Y-my))
    import json
    json.dump({'W': np.round(W, 6).tolist(), 'mx': np.round(mx, 6).tolist(), 'my': np.round(my, 6).tolist()}, open(out, 'w'), separators=(',', ':')); return out

def prever(L, pesos=PESOS):
    import json
    z = {k: np.array(v) for k, v in json.load(open(pesos)).items()} if str(pesos).endswith('.json') else np.load(pesos); L = np.array(L, float); m = _espelha(L)
    if m: L[:, 0] = 1-L[:, 0]
    y = (L.ravel()-z['mx'])@z['W']+z['my']; out = {}
    for i, c in enumerate('chv'):
        q = y[i*2*N:(i+1)*2*N].reshape(N, 2).copy()
        if m: q[:, 0] = 1-q[:, 0]
        out[c] = q
    return out

class Vinco:
    def __init__(self, cr, s=5):
        g = cv2.cvtColor(np.array(cr), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), s)
        H = [cv2.Sobel(g, cv2.CV_32F, *o, ksize=3) for o in ((2, 0), (1, 1), (0, 2))]
        sc = np.percentile(np.abs(np.r_[H[0].ravel(), H[2].ravel()]), 99)+1e-6; self.H = [h/sc for h in H]
    def _am(self, m, P):
        Hh, Ww = m.shape; x = np.clip((P[:, 0]*Ww).astype(int), 0, Ww-1); y = np.clip((P[:, 1]*Hh).astype(int), 0, Hh-1); return m[y, x]
    def resp(self, P, Nn):
        a, b, c = (self._am(h, P) for h in self.H)
        return np.clip(Nn[:, 0]**2*a+2*Nn[:, 0]*Nn[:, 1]*b+Nn[:, 1]**2*c, 0, None)

def normais(P):
    d = np.gradient(P, axis=0); n = np.c_[-d[:, 1], d[:, 0]]; return n/(np.linalg.norm(n, axis=1, keepdims=True)+1e-9)

def encaixa(v, linha, r1=.06, r2=.025, n=24, lam=4.):
    P = resamp(linha, n); Nn = normais(P)
    offs = np.linspace(-r1, r1, 33); P = P+offs[int(np.argmax([v.resp(P+o*Nn, Nn).mean() for o in offs]))]*Nn
    o2 = np.linspace(-r2, r2, 17); S = np.array([v.resp(P+o*Nn, Nn) for o in o2]); M = len(o2)
    cost = np.zeros((M, n)); bp = np.zeros((M, n), int); cost[:, 0] = -S[:, 0]
    idx = np.arange(M); pen = lam*((idx[:, None]-idx[None, :])/M)**2
    for j in range(1, n):
        t = cost[:, j-1][None, :]+pen; bp[:, j] = t.argmin(1); cost[:, j] = t.min(1)-S[:, j]
    path = [int(cost[:, -1].argmin())]
    for j in range(n-1, 0, -1): path.append(bp[path[-1], j])
    return P+o2[np.array(path[::-1])][:, None]*Nn

def ponta(v, linha, outras, ini=.1, fim=.9, sep=.06):
    P = resamp(linha, 40); r = v.resp(P, normais(P)); best = None
    for i in range(int(ini*40), int(fim*40)):
        dmin = min([np.hypot(*(o-P[i]).T).min() for o in outras] or [1])
        sc = r[i]*(1 if dmin > sep else .3)
        if best is None or sc > best[0]: best = (sc, i)
    return P[best[1]]

def linhas_recorte(cr, L01, pesos=PESOS):
    v = Vinco(cr); pr = prever(L01, pesos); lin = {c: encaixa(v, pr[c]) for c in 'chv'}
    pt = {c: ponta(v, lin[c], [lin[o] for o in 'chv' if o != c]) for c in 'chv'}
    return lin, pt

def analisar(path, pesos=PESOS):
    pil, P, ln, info = marcas.analyze(path)
    cr, to01, de01 = geo(pil, P)
    lin, pt = linhas_recorte(cr, [to01(q) for q in P], pesos)
    out = {NOMES[c]: [de01(q) for q in lin[c]] for c in 'chv'}
    out['_alvo'] = {NOMES[c]: [de01(pt[c])] for c in 'chv'}; out['_confia'] = True
    info['modelo'] = 'linhas_v1'
    return pil, P, out, info
