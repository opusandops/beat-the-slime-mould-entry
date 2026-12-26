"""Draws a railway from nothing but where people live: python entry.py city.json network.json

1. Guess how good this city's real railway is, and how unsure that guess is, from a few plain facts about the
   people map (`FACTS`, `BELIEF`). The coefficients were fitted on railways of about 88 cities made with city.py;
   no city, place or network is stored here.
2. Turn the guess into a table of expected scores: a design that clears more of the likely railways but costs more
   track is better or worse by exactly that table (`expected`).
3. Search for the layout with the lowest expected score: simulated annealing on a free-form network. Nodes slide,
   lines are added, dropped, swapped and joined, dead ends grow towards people, and the routes between all peaks
   are recomputed exactly after every change of layout (`anneal`).
"""
import json, math, multiprocessing, multiprocessing.connection, sys, time
import numpy as np
from numba import njit
from scipy.spatial.distance import cdist
from scipy.stats import norm

NP = 50                                                       # peaks, set again from the city
MD = 8                                                        # most lines at one node
NM = 700                                                      # room for nodes
REACH = 0.9994                                                # km; the scorer samples track every 0.05 km
P0, DP, DL, D0, DD, DC = 0.30, 0.01, 25.0, 1.10, 0.05, 0.04   # steps of the table of expected scores
sL, sC, sD, sB, sN, sF = range(6)                             # totals kept up to date: km, people, detours, bridge km, nodes, free slots
STAGES = ((16, 5000), (16, 5000), (16, 5000), (12, 6666), (8, 10000), (6, 13333), (4, 20000), (4, 20000), (2, 40000), (2, 40000))  # layouts, steps each
HOT, COLD, LOCAL, BEND, MOVES = 0.1, 0.0015, 0.3, 0.004, 60  # temperatures, share of it for local moves, price of a bend, local moves a step
GIVE0, GIVE1 = 3.0, 0.3                                       # how much worse a change may look before and after its local moves

# A layout G = (places of nodes, neighbours, number of neighbours, load and bridge flag of each line, how often each cell is covered, totals, free slots).
# The map D = (cells, people, first cell and order of the 1 km bins, running sum of people, 1 / distance of peaks, workspace).


@njit
def energy(L, cov, dsum, low, A, TB):
    """Expected score, read from a table over share of people near a line, km of track, detour and cut-off share."""
    x0 = (cov / A[1] - P0) / DP; x1 = L / DL; x2 = (dsum / A[0] - D0) / DD; x3 = math.sqrt(max(0.0, low / L)) / DC
    n0, n1, n2, n3 = TB.shape
    x0 = min(n0 - 1.001, max(0.0, x0)); x1 = min(n1 - 1.001, max(0.0, x1)); x2 = min(n2 - 1.001, max(0.0, x2)); x3 = min(n3 - 1.001, max(0.0, x3))
    a = int(x0); b = int(x1); c = int(x2); d = int(x3); x0 -= a; x1 -= b; x2 -= c; x3 -= d; e = 0.0
    for i in range(2):
        for j in range(2):
            w = (x0 if i else 1 - x0) * (x1 if j else 1 - x1); T = TB[a + i, b + j]
            e += w * ((1 - x2) * ((1 - x3) * T[c, d] + x3 * T[c, d + 1]) + x2 * ((1 - x3) * T[c + 1, d] + x3 * T[c + 1, d + 1]))
    return e + 0.004 * L                                      # tie-break: among equal scores the shorter network, also where every score is 150


@njit
def touch(ax, ay, bx, by, sgn, cells, w, bs, bo, cnt):
    """Add (sgn=1) or remove (sgn=-1) one straight piece of line; returns the change in people covered."""
    x0, x1 = (ax, bx) if ax < bx else (bx, ax); y0, y1 = (ay, by) if ay < by else (by, ay)
    i0 = max(0, int(x0 - REACH + 31)); i1 = min(61, int(x1 + REACH + 31)); j0 = max(0, int(y0 - REACH + 31)); j1 = min(61, int(y1 + REACH + 31))
    dx = bx - ax; dy = by - ay; l2 = dx * dx + dy * dy; g = 0.0; r2 = REACH * REACH
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            b = i * 62 + j
            for q in range(bs[b], bs[b + 1]):
                c = bo[q]; px = cells[c, 0] - ax; py = cells[c, 1] - ay
                t = (px * dx + py * dy) / l2 if l2 > 0 else 0.0
                t = 0.0 if t < 0 else (1.0 if t > 1 else t)
                ex = px - t * dx; ey = py - t * dy
                if ex * ex + ey * ey <= r2:
                    if sgn > 0:
                        if cnt[c] == 0: g += w[c]
                        cnt[c] += 1
                    else:
                        cnt[c] -= 1
                        if cnt[c] == 0: g -= w[c]
    return g


@njit
def slot(adj, deg, u, v):
    for a in range(deg[u]):
        if adj[u, a] == v: return a
    return -1


@njit
def link(adj, deg, ld, br, u, v, l, b):
    a = deg[u]; adj[u, a] = v; ld[u, a] = l; br[u, a] = b; deg[u] = a + 1
    a = deg[v]; adj[v, a] = u; ld[v, a] = l; br[v, a] = b; deg[v] = a + 1


@njit
def half_cut(adj, deg, ld, br, u, v):
    a = slot(adj, deg, u, v); z = deg[u] - 1
    adj[u, a] = adj[u, z]; ld[u, a] = ld[u, z]; br[u, a] = br[u, z]; deg[u] = z


@njit
def cut(adj, deg, ld, br, u, v):
    half_cut(adj, deg, ld, br, u, v); half_cut(adj, deg, ld, br, v, u)


@njit
def refresh(X, adj, deg, ld, br, S, inv, wk):
    """Exact routes between peaks, share of routes per piece of track, and pieces whose loss strands a peak. False if a peak is unreachable."""
    n = int(S[sN])
    # contract chains of plain bends
    key = np.empty(n, np.int32); back = np.empty(n, np.int32); m = 0
    for u in range(n):
        key[u] = -1
        if u >= NP and deg[u] == 0: continue
        if u < NP or deg[u] != 2: key[u] = m; back[m] = u; m += 1
    ce = np.empty((m, MD), np.int32); cl = np.empty((m, MD)); cs = np.empty((m, MD), np.int32)
    for i in range(m):
        u = back[i]
        for a in range(deg[u]):
            p = u; q = adj[u, a]; l = math.hypot(X[p, 0] - X[q, 0], X[p, 1] - X[q, 1])
            while key[q] < 0:
                r = adj[q, 0] if adj[q, 0] != p else adj[q, 1]
                l += math.hypot(X[r, 0] - X[q, 0], X[r, 1] - X[q, 1]); p = q; q = r
            ce[i, a] = key[q]; cl[i, a] = l; cs[i, a] = slot(adj, deg, q, p)
    cw = np.zeros((m, MD)); D = 0.0
    dist = np.empty(m); par = np.empty(m, np.int32); pa = np.empty(m, np.int32); order = np.empty(m, np.int32); acc = np.empty(m)
    hk = np.empty(m * MD + 1); hv = np.empty(m * MD + 1, np.int32); done = np.empty(m, np.bool_)
    for s in range(NP):
        if wk[s] == 0: continue
        dist[:] = 1e18; done[:] = False; dist[s] = 0; par[s] = -1; hk[0] = 0; hv[0] = s; h = 1; k = 0; left = NP - s
        while h and left:
            d = hk[0]; u = hv[0]; h -= 1
            x = hk[h]; y = hv[h]; i = 0
            while True:
                c = 2 * i + 1
                if c >= h: break
                if c + 1 < h and hk[c + 1] < hk[c]: c += 1
                if hk[c] >= x: break
                hk[i] = hk[c]; hv[i] = hv[c]; i = c
            hk[i] = x; hv[i] = y
            if done[u]: continue
            done[u] = True; order[k] = u; k += 1
            if s <= u < NP: left -= 1
            for a in range(deg[back[u]]):
                v = ce[u, a]
                if done[v]: continue
                nd = d + cl[u, a]
                if nd < dist[v]:
                    dist[v] = nd; par[v] = u; pa[v] = a
                    i = h; h += 1
                    while i:
                        c = (i - 1) >> 1
                        if hk[c] <= nd: break
                        hk[i] = hk[c]; hv[i] = hv[c]; i = c
                    hk[i] = nd; hv[i] = v
        if left: return False
        acc[:] = 0
        for t in range(s + 1, NP): acc[t] = inv[s, t]; D += dist[t] * inv[s, t]
        for z in range(k - 1, 0, -1):
            v = order[z]; u = par[v]
            if acc[v] > 0: cw[u, pa[v]] += acc[v]; acc[u] += acc[v]
    # bridges (lowlink) with peaks counted below
    tin = np.full(m, -1, np.int32); low = np.empty(m, np.int32); below = np.empty(m, np.int32); it = np.zeros(m, np.int32)
    pe = np.empty(m, np.int32); st = np.empty(m, np.int32); cb = np.zeros((m, MD), np.bool_)
    tin[0] = low[0] = 0; below[0] = 1; pe[0] = -1; st[0] = 0; sp = 1; tm = 1
    while sp:
        u = st[sp - 1]
        if it[u] < deg[back[u]]:
            a = it[u]; it[u] += 1; v = ce[u, a]
            if sp > 1 and pe[u] == a: continue
            if tin[v] < 0:
                tin[v] = low[v] = tm; tm += 1; below[v] = 1 if v < NP else 0; pe[v] = cs[u, a]; st[sp] = v; sp += 1
            elif tin[v] < low[u]: low[u] = tin[v]
        else:
            sp -= 1
            if sp:
                p = st[sp - 1]
                if low[u] < low[p]: low[p] = low[u]
                below[p] += below[u]
                if low[u] > tin[p] and 0 < below[u] < NP:
                    cb[u, pe[u]] = True
                    cb[p, it[p] - 1] = True
    # spread back over the bends
    B = 0.0; L = 0.0
    for i in range(m):
        for a in range(deg[back[i]]):
            w = cw[i, a] + cw[ce[i, a], cs[i, a]]; b = cb[i, a]; p = back[i]; z = a
            while True:
                q = adj[p, z]; ld[p, z] = w; br[p, z] = b
                l = 0.5 * math.hypot(X[p, 0] - X[q, 0], X[p, 1] - X[q, 1]); L += l
                if b: B += l
                z = slot(adj, deg, q, p); ld[q, z] = w; br[q, z] = b
                if key[q] >= 0: break
                p = q; z = 1 - z
    S[sL] = L; S[sD] = D; S[sB] = B
    return True


@njit
def put(G, D, u, v, l, b):
    X, adj, deg, ld, br, cnt, S, free = G; cells, w, bs, bo = D[:4]
    link(adj, deg, ld, br, u, v, l, b); d = math.hypot(X[u, 0] - X[v, 0], X[u, 1] - X[v, 1])
    S[sL] += d; S[sD] += d * l; S[sB] += d * b; S[sC] += touch(X[u, 0], X[u, 1], X[v, 0], X[v, 1], 1, cells, w, bs, bo, cnt)


@njit
def rid(G, D, u, v):
    X, adj, deg, ld, br, cnt, S, free = G; cells, w, bs, bo = D[:4]
    a = slot(adj, deg, u, v); l = ld[u, a]; b = br[u, a]
    d = math.hypot(X[u, 0] - X[v, 0], X[u, 1] - X[v, 1]); cut(adj, deg, ld, br, u, v)
    S[sL] -= d; S[sD] -= d * l; S[sB] -= d * b; S[sC] += touch(X[u, 0], X[u, 1], X[v, 0], X[v, 1], -1, cells, w, bs, bo, cnt)
    return l, b


@njit
def born(G, x, y):
    X, adj, deg, ld, br, cnt, S, free = G; k = int(S[sF])
    if k > 0: u = free[k - 1]; S[sF] = k - 1
    else:
        u = int(S[sN])
        if u >= NM: return -1
        S[sN] = u + 1
    X[u, 0] = min(30.0, max(-30.0, x)); X[u, 1] = min(30.0, max(-30.0, y)); deg[u] = 0
    return u


@njit
def die(G, u):
    G[7][int(G[6][sF])] = u; G[6][sF] += 1; G[2][u] = 0


@njit
def en(G, A, TB):
    S = G[6]; return energy(S[sL], S[sC], S[sD], S[sB], A, TB)


@njit
def alive(G, u): return u < NP or G[2][u] > 0


@njit
def ok(d, T): return d <= 0 or (T > 0 and np.random.random() < math.exp(-d / T))


@njit
def shift(G, D, A, TB, u, x, y, T, E):
    X, adj, deg, ld, br, cnt, S, free = G; cells, w, bs, bo = D[:4]
    x = min(30.0, max(-30.0, x)); y = min(30.0, max(-30.0, y)); ox = X[u, 0]; oy = X[u, 1]
    L = S[sL]; Q = S[sD]; B = S[sB]
    for a in range(deg[u]):
        v = adj[u, a]; d = math.hypot(x - X[v, 0], y - X[v, 1]) - math.hypot(ox - X[v, 0], oy - X[v, 1])
        L += d; Q += d * ld[u, a]; B += d * br[u, a]
    g = 0.0
    for a in range(deg[u]):
        v = adj[u, a]; g += touch(x, y, X[v, 0], X[v, 1], 1, cells, w, bs, bo, cnt); g += touch(ox, oy, X[v, 0], X[v, 1], -1, cells, w, bs, bo, cnt)
    F = energy(L, S[sC] + g, Q, B, A, TB)
    if ok(F - E, T):
        X[u, 0] = x; X[u, 1] = y; S[sL] = L; S[sD] = Q; S[sB] = B; S[sC] += g; return F
    for a in range(deg[u]):
        v = adj[u, a]; touch(ox, oy, X[v, 0], X[v, 1], 1, cells, w, bs, bo, cnt); touch(x, y, X[v, 0], X[v, 1], -1, cells, w, bs, bo, cnt)
    return E


@njit
def relax(G, D, A, TB, K, T, cand, nc):
    """Cheap moves that keep the routes: shift a node, add or drop a bend, grow, slide or drop a dead end."""
    X, adj, deg, ld, br, cnt, S, free = G; E = en(G, A, TB)
    for _ in range(K):
        u = cand[np.random.randint(nc)] if nc > 0 else np.random.randint(int(S[sN]))
        if not alive(G, u): continue
        r = np.random.random()
        if r < 0.72:
            if u < NP: continue
            s = 0.04 * math.exp(np.random.random() * 3.2)
            E = shift(G, D, A, TB, u, X[u, 0] + s * np.random.normal(), X[u, 1] + s * np.random.normal(), T, E)
        elif r < 0.80:
            if u < NP or deg[u] != 2: continue
            a = adj[u, 0]; b = adj[u, 1]
            if slot(adj, deg, a, b) >= 0: continue
            l, q = rid(G, D, u, a); rid(G, D, u, b); put(G, D, a, b, l, q); F = en(G, A, TB)
            if ok(F - E - A[2], T): E = F; die(G, u)
            else: rid(G, D, a, b); put(G, D, u, a, l, q); put(G, D, u, b, l, q); E = en(G, A, TB)
        elif r < 0.88:
            if deg[u] == 0: continue
            v = adj[u, np.random.randint(deg[u])]; f = 0.2 + 0.6 * np.random.random(); s = 0.1 + 0.5 * np.random.random()
            m = born(G, X[u, 0] * (1 - f) + X[v, 0] * f + s * np.random.normal(), X[u, 1] * (1 - f) + X[v, 1] * f + s * np.random.normal())
            if m < 0: continue
            l, q = rid(G, D, u, v); put(G, D, u, m, l, q); put(G, D, m, v, l, q); F = en(G, A, TB)
            if ok(F - E + A[2], T): E = F
            else: rid(G, D, u, m); rid(G, D, m, v); die(G, m); put(G, D, u, v, l, q); E = en(G, A, TB)
        elif r < 0.93:
            if deg[u] >= MD - 1: continue
            s = 0.4 + 1.8 * np.random.random(); t = 6.283185307 * np.random.random()
            m = born(G, X[u, 0] + s * math.cos(t), X[u, 1] + s * math.sin(t))
            if m < 0: continue
            put(G, D, u, m, 0.0, 0); F = en(G, A, TB)
            if ok(F - E, T): E = F
            else: rid(G, D, u, m); die(G, m); E = en(G, A, TB)
        else:
            if u < NP or deg[u] != 1: continue
            a = adj[u, 0]
            if r < 0.965 or deg[a] < 2:
                l, q = rid(G, D, u, a); F = en(G, A, TB)
                if ok(F - E, T): E = F; die(G, u)
                else: put(G, D, u, a, l, q); E = en(G, A, TB)
            else:
                b = adj[a, np.random.randint(deg[a])]
                if b == u or deg[b] >= MD - 1: continue
                l, q = rid(G, D, u, a); put(G, D, u, b, l, q); F = en(G, A, TB)
                if ok(F - E, T): E = F
                else: rid(G, D, u, b); put(G, D, u, a, l, q); E = en(G, A, TB)
    return E


@njit
def sweep(G, D):
    """Remove whatever no longer hangs together with peak 0. False if that would take a peak."""
    X, adj, deg, ld, br, cnt, S, free = G; n = int(S[sN]); seen = np.zeros(n, np.bool_); st = np.empty(n, np.int32); st[0] = 0; h = 1; seen[0] = True
    while h:
        h -= 1; u = st[h]
        for a in range(deg[u]):
            v = adj[u, a]
            if not seen[v]: seen[v] = True; st[h] = v; h += 1
    for u in range(NP):
        if not seen[u]: return False
    for u in range(NP, n):
        if not seen[u] and deg[u] > 0:
            while deg[u] > 0:
                v = adj[u, 0]; rid(G, D, u, v)
                if deg[v] == 0: die(G, v)
            die(G, u)
    return True


@njit
def drop_chain(G, D, u, a):
    """Remove the whole run of plain track through slot a of node u. Returns its far ends."""
    X, adj, deg, ld, br, cnt, S, free = G
    e0 = -1
    p = u; q = adj[u, a]; rid(G, D, p, q)
    for side in range(2):
        x = p if side == 0 else q
        while x >= NP and deg[x] == 1 and not (side == 0 and x == q):
            y = adj[x, 0]; rid(G, D, x, y); die(G, x); x = y
        if x >= NP and deg[x] == 0: die(G, x); x = -1
        if side == 0: e0 = x
        else: e1 = x
    if e0 >= NP and deg[e0] == 0: e0 = -1
    return e0, e1


@njit
def near_seg(G, u, reach):
    """Random piece of track near node u (not touching it): returns ends and the closest point's share, or -1."""
    X, adj, deg, ld, br, cnt, S, free = G; n = int(S[sN]); bx = -1; by = -1; bt = 0.0; bd = 1e18
    for p in range(n):
        for a in range(deg[p]):
            q = adj[p, a]
            if q < p or p == u or q == u: continue
            dx = X[q, 0] - X[p, 0]; dy = X[q, 1] - X[p, 1]; l2 = dx * dx + dy * dy
            t = ((X[u, 0] - X[p, 0]) * dx + (X[u, 1] - X[p, 1]) * dy) / l2 if l2 > 0 else 0.0
            t = min(1.0, max(0.0, t)); d = math.hypot(X[p, 0] + t * dx - X[u, 0], X[p, 1] + t * dy - X[u, 1])
            if d > reach: continue
            d *= 0.3 + 1.4 * np.random.random()
            if d < bd: bd = d; bx = p; by = q; bt = t
    return bx, by, bt


@njit
def tie(G, D, p, q, t):
    """A node on piece p-q at share t: an end if close, else a new one."""
    X, adj, deg, ld, br, cnt, S, free = G; d = math.hypot(X[p, 0] - X[q, 0], X[p, 1] - X[q, 1])
    if t * d < 0.3 and deg[p] < MD - 1: return p
    if (1 - t) * d < 0.3 and deg[q] < MD - 1: return q
    m = born(G, X[p, 0] + t * (X[q, 0] - X[p, 0]), X[p, 1] + t * (X[q, 1] - X[p, 1]))
    if m < 0: return -1
    l, b = rid(G, D, p, q); put(G, D, p, m, l, b); put(G, D, m, q, l, b)
    return m


@njit
def lay(G, D, u, v):
    """Straight track u-v, joined to every line it crosses."""
    X, adj, deg, ld, br, cnt, S, free = G; at = u
    for _ in range(12):
        n = int(S[sN]); bs = 2.0; bp = -1; bq = -1; bt = 0.0
        ax = X[at, 0]; ay = X[at, 1]; dx = X[v, 0] - ax; dy = X[v, 1] - ay
        for p in range(n):
            for a in range(deg[p]):
                q = adj[p, a]
                if q < p or p == at or q == at or p == v or q == v: continue
                ex = X[q, 0] - X[p, 0]; ey = X[q, 1] - X[p, 1]; det = dx * ey - dy * ex
                if abs(det) < 1e-12: continue
                s = ((X[p, 0] - ax) * ey - (X[p, 1] - ay) * ex) / det; t = ((X[p, 0] - ax) * dy - (X[p, 1] - ay) * dx) / det
                if 1e-6 < s < 1 - 1e-6 and 0 <= t <= 1 and s < bs: bs = s; bp = p; bq = q; bt = t
        if bp < 0: break
        m = tie(G, D, bp, bq, bt)
        if m < 0: return False
        if m != at:
            if slot(adj, deg, at, m) < 0:
                if deg[at] >= MD - 1 or deg[m] >= MD - 1: return False
                put(G, D, at, m, 0.0, 0)
            at = m
    if at != v and slot(adj, deg, at, v) < 0:
        if deg[at] >= MD - 1 or deg[v] >= MD - 1: return False
        put(G, D, at, v, 0.0, 0)
    return True


@njit
def pick(G):
    n = int(G[6][sN])
    while True:
        u = np.random.randint(n)
        if G[2][u] > 0: return u


@njit
def shake(G, D, c):
    """One change of layout. c returns the middle of it."""
    X, adj, deg, ld, br, cnt, S, free = G; cells, w, bs, bo, cum = D[:5]
    r = np.random.random(); u = pick(G); c[0] = X[u, 0]; c[1] = X[u, 1]
    if r < 0.22:                                              # drop a line
        a = np.random.randint(deg[u])
        if br[u, a]: return False
        drop_chain(G, D, u, a); return sweep(G, D)
    if r < 0.42:                                              # new line to a nearby one
        p, q, t = near_seg(G, u, 7.0)
        if p < 0 or deg[u] >= MD - 1: return False
        v = tie(G, D, p, q, t)
        return v >= 0 and v != u and slot(adj, deg, u, v) < 0 and lay(G, D, u, v)
    if r < 0.62:                                              # swap a line for another
        a = np.random.randint(deg[u]); e0, e1 = drop_chain(G, D, u, a)
        x = e0 if np.random.random() < 0.5 else e1
        if x < 0: x = e0 if e0 >= 0 else e1
        if x < 0 or deg[x] >= MD - 1: return False
        for _ in range(int(np.random.random() * 3)):
            if deg[x] > 0:
                x = adj[x, np.random.randint(deg[x])]
        p, q, t = near_seg(G, x, 7.0)
        if p < 0: return False
        v = tie(G, D, p, q, t)
        if v < 0 or v == x or slot(adj, deg, x, v) >= 0 or not lay(G, D, x, v): return False
        return sweep(G, D)
    if r < 0.80:                                              # slide the end of a line along its neighbour
        if deg[u] < 2: return False
        a = np.random.randint(deg[u]); b = np.random.randint(deg[u])
        if a == b: return False
        v = adj[u, a]; x = adj[u, b]
        if slot(adj, deg, v, x) >= 0 or deg[x] >= MD - 1: return False
        rid(G, D, u, v); put(G, D, x, v, 0.0, 0)
        if deg[u] == 1 and u >= NP: rid(G, D, u, x); die(G, u)
        return sweep(G, D)
    if r < 0.88:                                              # pull two close lines together
        p, q, t = near_seg(G, u, 2.0)
        if p < 0: return False
        v = tie(G, D, p, q, t)
        if v < 0 or v == u: return False
        if v < NP: u, v = v, u
        if v < NP or deg[u] + deg[v] >= MD: return False
        while deg[v] > 0:
            x = adj[v, 0]; rid(G, D, v, x)
            if x != u and slot(adj, deg, u, x) < 0: put(G, D, u, x, 0.0, 0)
        die(G, v); return True
    for _ in range(40):                                       # reach out to people without a line
        k = np.searchsorted(cum, np.random.random() * cum[-1])
        if k < len(cnt) and cnt[k] == 0:
            m = born(G, cells[k, 0], cells[k, 1])
            if m < 0: return False
            c[0] = X[m, 0]; c[1] = X[m, 1]; p, q, t = near_seg(G, m, 6.0)
            if p < 0: die(G, m); return False
            v = tie(G, D, p, q, t)
            if v < 0: return False
            put(G, D, v, m, 0.0, 0)
            if np.random.random() < 0.5:
                p, q, t = near_seg(G, m, 6.0)
                if p >= 0:
                    x = tie(G, D, p, q, t)
                    if x >= 0 and x != v and x != m and slot(adj, deg, m, x) < 0: return lay(G, D, m, x)
            return True
    return False


@njit
def copy(G, H):
    n = int(max(G[6][sN], H[6][sN]))
    H[0][:n] = G[0][:n]; H[1][:n] = G[1][:n]; H[2][:n] = G[2][:n]; H[3][:n] = G[3][:n]; H[4][:n] = G[4][:n]; H[5][:] = G[5]; H[6][:] = G[6]; H[7][:n] = G[7][:n]


@njit
def anneal(G, H, BST, D, A, TB, steps, T0, T1, K, seed):
    """Metropolis walk over layouts from temperature T0 to T1. Returns the energy of the last (H) and the best (BST) layout."""
    np.random.seed(seed); X, adj, deg, ld, br, cnt, S, free = G; inv, wk = D[5], D[6]
    c = np.zeros(2); cand = np.empty(NM, np.int32)
    refresh(X, adj, deg, ld, br, S, inv, wk)
    E = en(G, A, TB); copy(G, H); copy(G, BST); EB = E
    for it in range(steps):
        T = T0 * (T1 / T0) ** (it / steps)
        good = shake(G, D, c)
        if good: good = refresh(X, adj, deg, ld, br, S, inv, wk)
        if good:
            nc = 0; rr = 2.5 + 3.0 * np.random.random()
            for u in range(int(S[sN])):
                if alive(G, u) and abs(X[u, 0] - c[0]) < rr and abs(X[u, 1] - c[1]) < rr: cand[nc] = u; nc += 1
            F = en(G, A, TB); good = F - E < GIVE0 + 20 * T
            if good and nc: F = relax(G, D, A, TB, K, T * A[3], cand, nc); good = F - E < GIVE1 + 10 * T and refresh(X, adj, deg, ld, br, S, inv, wk)
            if good: F = en(G, A, TB); good = ok(F - E, T)
        if good:
            E = F; copy(G, H)
            if E < EB: EB = E; copy(H, BST)
        else: copy(H, G)
    return E, EB


def prep(people, peaks):
    c = people[:, :2]; w = people[:, 2]; b = np.clip((c + 31).astype(int), 0, 61); k = b[:, 0] * 62 + b[:, 1]
    bo = np.argsort(k, kind="stable").astype(np.int32); bs = np.searchsorted(k[bo], np.arange(62 * 62 + 1)).astype(np.int32)
    d = cdist(peaks, peaks); inv = 1 / np.where(d == 0, 1, d); np.fill_diagonal(inv, 0)
    return c.copy(), w.copy(), bs, bo, np.cumsum(w), inv, np.ones(NP)


def fresh(ncell):
    return (np.zeros((NM, 2)), np.zeros((NM, MD), np.int32), np.zeros(NM, np.int32), np.zeros((NM, MD)), np.zeros((NM, MD), np.int8), np.zeros(ncell, np.int16), np.zeros(8), np.zeros(NM, np.int32))


def tree(G, D, peaks):
    """Start: peaks joined whenever no third peak lies in the circle between them (Gabriel graph)."""
    G[0][:NP] = peaks; G[6][sN] = NP; d2 = cdist(peaks, peaks) ** 2
    for a in range(NP):
        for b in range(a + 1, NP):
            if all(d2[a, c] + d2[b, c] >= d2[a, b] for c in range(NP) if c != a and c != b) and max(G[2][a], G[2][b]) < MD - 1: put(G, D, a, b, 0.0, 0)


def start(people, peaks, D):
    G = fresh(len(people)); tree(G, D, peaks); return G


# What the guess is made of: name, mean and spread over the cities of the fit.
FACTS = {"people": (15.5319, 0.6523), "cells": (8.4422, 0.3487), "crowded_5pct": (0.3771, 0.1319), "thin_quarter": (4.1333, 1.5768), "within_5km": (13.49, 0.6899)}
# Each line: constant, weights of the facts, weight of z, spread left over. z = how much richer the real network is than expected.
# "near" and "cut_off" are guessed as log-odds, "km" as log km, "detour" as log(detour - 1). Caution set by hand and already in the
# numbers: the weights of z are 15% wider than fitted, the constants stand for z = 0.1 instead of 0.
BELIEF = {
    "near": (0.2072, {"crowded_5pct": 0.2041, "thin_quarter": 0.0973, "within_5km": 0.1352}, 0.6250, 0.0),
    "km": (6.1514, {"people": 0.1038, "cells": 0.2693, "thin_quarter": 0.1658}, 0.4187, 0.2127),
    "detour": (-0.4728, {"cells": -0.1433, "within_5km": -0.0722}, -0.0709, 0.2109),
    "cut_off": (-1.4275, {"people": -0.4195, "cells": -0.3876}, -0.7112, 0.6524),
}


def facts(people):
    w = people[:, 2]; total = w.sum(); near = np.hypot(people[:, 0], people[:, 1]) < 5
    seen = {"people": np.log(total), "cells": np.log(len(w)), "crowded_5pct": np.cumsum(np.sort(w)[::-1])[int(0.05 * len(w))] / total,
            "thin_quarter": np.log(np.quantile(w, 0.25) + 1), "within_5km": np.log(w[near].sum() + 1e4)}
    return {k: (seen[k] - m) / s for k, (m, s) in FACTS.items()}


def expected(f):
    """Table of expected scores over (share of people near a line, km of track, detour, root of the cut-off share)."""
    mean = {k: b[0] + sum(c * f[n] for n, c in b[1].items()) for k, b in BELIEF.items()}
    z = np.linspace(-3.5, 3.5, 141); w = norm.pdf(z); w /= w.sum(); logit = lambda q: np.log(q / (1 - q))
    real = 1 / (1 + np.exp(-(mean["near"] + BELIEF["near"][2] * z))); of = lambda k: mean[k] + BELIEF[k][2] * z; sd = lambda k: BELIEF[k][3]
    p = P0 + DP * np.arange(70); km = DL * np.arange(45); d = D0 + DD * np.arange(27); c = (DC * np.arange(21)) ** 2
    m = np.log(np.maximum(100 * km, 1e-9))[:, None] - of("km"); top = np.log(150.0); s = sd("km")
    gain = 150 - np.exp(m + s ** 2 / 2) * norm.cdf((top - m) / s - s) - 150 * norm.sf((top - m) / s)
    pass_d = norm.cdf((of("detour") - np.log(d - 1)[:, None]) / sd("detour")); pass_c = norm.cdf((of("cut_off") - logit(np.clip(c, 1e-5, .98))[:, None]) / sd("cut_off"))
    pass_p = np.clip((p[:, None] - real) / DP + .5, 0, 1)
    return 150 - np.einsum("s,ps,ls,ds,cs->pldc", w, pass_p, gain, pass_d, pass_c, optimize=True)


def work(job):
    layout, steps, hot, cold, seed = job
    H, B = fresh(len(layout[5])), fresh(len(layout[5]))
    E, best = anneal(layout, H, B, *WORLD, steps, hot, cold, MOVES, seed)
    return E, H, best, B


def serve(pipe):
    while True: pipe.send(work(pipe.recv()))


def hire(n):
    """Workers behind plain pipes: multiprocessing.Pool needs a writable /dev/shm, which a locked-down machine may not have."""
    fork = multiprocessing.get_context("fork"); ends = [fork.Pipe() for _ in range(n)]
    for _, far in ends: fork.Process(target=serve, args=(far,), daemon=True).start()
    return [near for near, _ in ends]


def share(workers, jobs):
    todo, busy, done = list(enumerate(jobs))[::-1], {}, [None] * len(jobs)
    while todo or busy:
        for w in workers:
            if todo and w not in busy: busy[w], job = todo.pop(); w.send(job)
        for w in multiprocessing.connection.wait(list(busy)): done[busy.pop(w)] = w.recv()
    return done


def search(people, peaks, workers, began):
    """A shrinking crowd of layouts: every stage cools a little further and only the better ones go on."""
    crowd = [(0.0, start(people, peaks, WORLD[0]))] * STAGES[0][0]; best = (1e18, None); T = lambda i: HOT * (COLD / HOT) ** (i / len(STAGES))
    for i, (many, steps) in enumerate(STAGES):
        t = time.time(); crowd = sorted(crowd, key=lambda c: c[0])[:many]
        done = share(workers, [(G, steps, T(i), T(i + 1), 1000 * i + j) for j, (_, G) in enumerate(crowd)])
        crowd = [(E, H) for E, H, _, _ in done]; best = min([best] + [(e, B) for _, _, e, B in done], key=lambda b: b[0])
        if 2 * time.time() - t - began > 520:                 # the next stage might not end in 10 minutes: only on a machine several times slower than ours
            break
    return best


def network(B):
    X, adj, deg, S = B[0], B[1], B[2], B[6]
    ids = [u for u in range(int(S[sN])) if u < NP or deg[u] > 0]; m = {u: i for i, u in enumerate(ids)}
    return {"nodes": [X[u].tolist() for u in ids], "links": [[m[u], m[int(adj[u, a])]] for u in ids for a in range(deg[u]) if u < adj[u, a]], "peaks": list(range(NP))}


if __name__ == "__main__":
    began = time.time(); city = json.load(open(sys.argv[1])); people, peaks = np.array(city["people"], float), np.array(city["peaks"], float); NP = len(peaks)
    WORLD = (prep(people, peaks), np.array([NP * (NP - 1) / 2, people[:, 2].sum(), BEND, LOCAL]), expected(facts(people)))      # map, scales of the energy, table
    _, _, _, first = work((start(people, peaks, WORLD[0]), 50, HOT, HOT, 0))          # compiles once, before the two workers are hired
    json.dump(network(first), open(sys.argv[2], "w"))
    score, B = search(people, peaks, hire(2), began)
    json.dump(network(B), open(sys.argv[2], "w")); S = B[6]
    print(f"expected score {score:.1f}, {S[sL]:.0f} km, {time.time() - began:.0f} s")
