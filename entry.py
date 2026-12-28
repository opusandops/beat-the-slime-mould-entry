"""Draws a railway from nothing but where people live: python entry.py city.json network.json

1. Guess how good this city's real railway is, and how unsure that guess is, from a few plain facts about the
   people map (`FACTS`, `BELIEF`). The coefficients were fitted on railways of about 88 cities made with city.py;
   no city, place or network is stored here.
2. Turn the guess into a table of expected scores: a design that clears more of the likely railways but costs more
   track is better or worse by exactly that table (`expected`).
3. Search for the layout with the lowest expected score. First a crowd of layouts is cooled down by simulated annealing
   on a free-form network: nodes slide, lines are added, dropped, swapped and joined, dead ends grow towards people,
   and the routes between all peaks are recomputed exactly after every change of layout (`anneal`). Then the layouts
   take over parts of each other wherever that helps (`breed`), and the best one is smoothed (`polish`).
"""
import json, math, multiprocessing, multiprocessing.connection, signal, sys, time
import numpy as np
from numba import njit
from scipy.spatial.distance import cdist
from scipy.stats import norm

leaf = njit(_nrt=False)                                       # for functions that ask for no memory: no counting of references
NP = 50                                                       # peaks, set again from the city
MD = 8                                                        # most lines at one node
NM = 700                                                      # room for nodes
REACH = 0.9994                                                # km; the scorer samples track every 0.05 km
P0, DP, DL, D0, DD, DC = 0.30, 0.01, 25.0, 1.10, 0.05, 0.04   # steps of the table of expected scores
sL, sC, sD, sB, sN, sF = range(6)                             # totals kept up to date: km, people, detours, bridge km, nodes, free slots
STAGES = ((32, 3000),) * 8                                    # first part of the search: layouts, steps each
HOT, COLD, LOCAL, BEND, MOVES = 0.1, 0.0015, 0.3, 0.004, 15  # temperatures, share of it for local moves, price of a bend, local moves in the first portion (then 15, 30, 60, 120)
MILD, WARM = 0.004, (0.012, 0.004)                             # temperature at the end of the first part; at the start of each short run in the first and last round of the second part
ROUNDS, TRIES, SHORT, CULL = 26, 8, 400, {4: 16}   # second part: rounds, parts exchanged a round, steps after each exchange, {round: layouts kept from then on}
GIVE = np.array([[1.0, 5.0], [0.5, 3.0], [0.3, 3.0], [0.15, 5.0], [0.03, 8.0], [0.0, 8.0]])   # how much worse (+ how many T) a change may look before and after each portion of small moves
AIM, EACH, FREE, LAST = 0.2, 8, 200, (1600, 1600, 0.005)       # share of `aim`; every EACH steps FREE small moves; rounds, moves, temperature of `polish`
STEEP = 0.06                                                  # points per km of track from which on the full temperature holds
PULL = 0.4                                                    # share of the node moves that follow the pull of the lines

# A layout G = (places of nodes, neighbours, number of neighbours, load and bridge flag of each line, how often each cell is covered, totals, free slots).
# The map D = (people of the cells, their x, y of the rows, first row and first cell where to look, 1 / distance of peaks, places of the cells, running sum of people, log of changed cells, workspaces of `refresh` and `loads`, memory of `swing`).

EVERY = np.array([0.0, 0.0, 1.0, 0.0, 1e9, 1e9])                # the region that leaves nothing out


@leaf
def energy(L, cov, dsum, low, A, TB):
    """Expected score, read from a table over share of people near a line, km of track, detour and cut-off share."""
    x0 = (cov / A[1] - P0) / DP; x1 = L / DL; x2 = (dsum / A[0] - D0) / DD; x3 = math.sqrt(max(0.0, low / max(L, 1e-9))) / DC
    n0, n1, n2, n3 = TB.shape
    x0 = min(n0 - 1.001, max(0.0, x0)); x1 = min(n1 - 1.001, max(0.0, x1)); x2 = min(n2 - 1.001, max(0.0, x2)); x3 = min(n3 - 1.001, max(0.0, x3))
    a = int(x0); b = int(x1); c = int(x2); d = int(x3); x0 -= a; x1 -= b; x2 -= c; x3 -= d; e = 0.0
    for i in range(2):
        for j in range(2):
            w = (x0 if i else 1 - x0) * (x1 if j else 1 - x1); T = TB[a + i, b + j]
            e += w * ((1 - x2) * ((1 - x3) * T[c, d] + x3 * T[c, d + 1]) + x2 * ((1 - x3) * T[c + 1, d] + x3 * T[c + 1, d + 1]))
    return e + 0.004 * L                                      # tie-break: among equal scores the shorter network, also where every score is 150


@leaf
def touch(ax, ay, bx, by, sgn, D, cnt):
    """Add (sgn=1) or remove (sgn=-1) one straight piece of line; returns the change in people covered."""
    w, cx, ry, rl, cl = D[:5]
    dx = bx - ax; dy = by - ay; l = math.sqrt(dx * dx + dy * dy); r2 = REACH * REACH; g = 0.0
    f = 1 / dy if abs(dy) > 1e-12 else 1e12; k = REACH * dx / l * (1.0 if f > 0 else -1.0) if l > 0 else 0.0
    y0, y1 = (ay, by) if ay < by else (by, ay); y0 -= REACH; y1 += REACH
    i = rl[max(0, int(y0 * 4 + 128))]
    while ry[i] < y0: i += 1
    while ry[i] <= y1:
        v = ry[i] - ay; t = min(1.0, max(0.0, (v + k) * f)); u = v - t * dy; h = r2 - u * u
        if h >= 0:
            z = ax + t * dx + math.sqrt(h); t = min(1.0, max(0.0, (v - k) * f)); u = v - t * dy; x = ax + t * dx - math.sqrt(max(0.0, r2 - u * u))
            q = cl[i, max(0, int(x * 2 + 64))]
            while cx[q] < x: q += 1
            while cx[q] <= z:
                if sgn > 0:
                    if cnt[q] == 0: g += w[q]
                    cnt[q] += 1
                else:
                    cnt[q] -= 1
                    if cnt[q] == 0: g -= w[q]
                q += 1
        i += 1
    return g


@leaf
def spans(ax, ay, bx, by, D, out):
    """The cells within reach of the line a-b, as one run (from, to) in out for each row of cells; returns the first row and the number of rows."""
    w, cx, ry, rl, cl = D[:5]; r2 = REACH * REACH; dx = bx - ax; dy = by - ay; l = math.sqrt(dx * dx + dy * dy)
    f = 1 / dy if abs(dy) > 1e-12 else 1e12; k = REACH * dx / l * (1.0 if f > 0 else -1.0) if l > 0 else 0.0
    y0, y1 = (ay, by) if ay < by else (by, ay); y0 -= REACH; y1 += REACH
    i = rl[max(0, int(y0 * 4 + 128))]
    while ry[i] < y0: i += 1
    first = i; n = 0
    while ry[i] <= y1:
        v = ry[i] - ay; t = min(1.0, max(0.0, (v + k) * f)); u = v - t * dy; h = r2 - u * u; p = 0; q = 0
        if h >= 0:
            z = ax + t * dx + math.sqrt(h); t = min(1.0, max(0.0, (v - k) * f)); u = v - t * dy; x = ax + t * dx - math.sqrt(max(0.0, r2 - u * u))
            p = cl[i, max(0, int(x * 2 + 64))]
            while cx[p] < x: p += 1
            q = max(p, cl[i, max(0, int(z * 2 + 64))])
            while cx[q] <= z: q += 1
        out[n] = p; out[n + 1] = q; n += 2; i += 1
    return first, n


@leaf
def more(q, w, cnt, log, m):
    cnt[q] += 1; log[m] = q
    return w[q] if cnt[q] == 1 else 0.0


@leaf
def less(q, w, cnt, log, m):
    cnt[q] -= 1; log[m] = -1 - q
    return -w[q] if cnt[q] == 0 else 0.0


@leaf
def trade(a0, a1, b0, b1, w, cnt, log, m):
    """In one row of cells the run a0..a1 loses a line and b0..b1 gets one; what changes is noted in log from place m."""
    g = 0.0
    if a0 == b0 and a1 == b1: return g, m
    if a1 <= b0 or b1 <= a0:                                  # nothing in common
        for q in range(b0, b1): g += more(q, w, cnt, log, m); m += 1
        for q in range(a0, a1): g += less(q, w, cnt, log, m); m += 1
    else:
        for q in range(b0, a0): g += more(q, w, cnt, log, m); m += 1
        for q in range(a1, b1): g += more(q, w, cnt, log, m); m += 1
        for q in range(a0, b0): g += less(q, w, cnt, log, m); m += 1
        for q in range(b1, a1): g += less(q, w, cnt, log, m); m += 1
    return g, m


@leaf
def known(u, a, X, adj, D):
    """The runs of cells beside line a of node u, kept in D[11]: worked out again only if an end has moved."""
    new, C, R, I, F = D[11]; v = adj[u, a]; c = C[u, a]
    if c[0] != X[u, 0] or c[1] != X[u, 1] or c[2] != X[v, 0] or c[3] != X[v, 1]:
        i, n = spans(X[u, 0], X[u, 1], X[v, 0], X[v, 1], D, I[u, a]); R[u, a, 0] = i; R[u, a, 1] = n; c[0] = X[u, 0]; c[1] = X[u, 1]; c[2] = X[v, 0]; c[3] = X[v, 1]


@leaf
def fork(o, i0, n0, e, i1, n1, f, i2, n2, way, D, cnt, log):
    """way 1: the line with the runs o makes room for the two lines e and f; way -1: the other way round. Returns people gained and the number of notes."""
    w = D[0]; g = 0.0; m = 0
    for i in range(min(i0, i1, i2), max(i0 + n0 // 2, i1 + n1 // 2, i2 + n2 // 2)):
        r = 2 * (i - i0); s = 2 * (i - i1); t = 2 * (i - i2); a0 = 0; a1 = 0; b0 = 0; b1 = 0; c0 = 0; c1 = 0; d0 = 0; d1 = 0
        if 0 <= r < n0: a0 = o[r]; a1 = o[r + 1]
        if 0 <= s < n1: b0 = e[s]; b1 = e[s + 1]
        if 0 <= t < n2: c0 = f[t]; c1 = f[t + 1]
        if b0 == b1: b0 = c0; b1 = c1
        elif c0 < c1:
            if b0 <= c1 and c0 <= b1: d0 = max(b0, c0); d1 = min(b1, c1); b0 = min(b0, c0); b1 = max(b1, c1)   # one run, its middle twice
            else: d0 = c0; d1 = c1
        if way > 0:
            h, m = trade(a0, a1, b0, b1, w, cnt, log, m); g += h
            for q in range(d0, d1): g += more(q, w, cnt, log, m); m += 1
        else:
            h, m = trade(b0, b1, a0, a1, w, cnt, log, m); g += h
            for q in range(d0, d1): g += less(q, w, cnt, log, m); m += 1
    return g, m


@leaf
def undo(cnt, log, m):
    for a in range(m):
        q = log[a]
        if q >= 0: cnt[q] -= 1
        else: cnt[-1 - q] += 1


@leaf
def swing(u, a, x, y, X, adj, D, cnt, log, m):
    """The end u of its line number a moves to x, y. Notes every cell that changes in log (q for one more line, -1 - q for one less) from place m; returns people gained and the new m."""
    w = D[0]; new, C, R, I, F = D[11]; v = adj[u, a]; o = I[u, a]; e = new[a + 1]; g = 0.0; known(u, a, X, adj, D)
    i0 = R[u, a, 0]; n0 = R[u, a, 1]; i1, n1 = spans(x, y, X[v, 0], X[v, 1], D, e); F[a, 0] = i1; F[a, 1] = n1
    for i in range(min(i0, i1), max(i0 + n0 // 2, i1 + n1 // 2)):
        r = 2 * (i - i0); s = 2 * (i - i1); a0 = 0; a1 = 0; b0 = 0; b1 = 0
        if 0 <= r < n0: a0 = o[r]; a1 = o[r + 1]
        if 0 <= s < n1: b0 = e[s]; b1 = e[s + 1]
        f, m = trade(a0, a1, b0, b1, w, cnt, log, m); g += f
    return g, m


@leaf
def slot(adj, deg, u, v):
    for a in range(deg[u]):
        if adj[u, a] == v: return a
    return -1


@leaf
def link(adj, deg, ld, br, u, v, l, b):
    a = deg[u]; adj[u, a] = v; ld[u, a] = l; br[u, a] = b; deg[u] = a + 1
    a = deg[v]; adj[v, a] = u; ld[v, a] = l; br[v, a] = b; deg[v] = a + 1


@leaf
def half_cut(adj, deg, ld, br, u, v):
    a = slot(adj, deg, u, v); z = deg[u] - 1
    adj[u, a] = adj[u, z]; ld[u, a] = ld[u, z]; br[u, a] = br[u, z]; deg[u] = z


@leaf
def cut(adj, deg, ld, br, u, v):
    half_cut(adj, deg, ld, br, u, v); half_cut(adj, deg, ld, br, v, u)


@leaf
def push(head, nxt, who, k, d, v):
    who[k] = v; nxt[k] = head[d]; head[d] = k
    return k + 1


@leaf
def refresh(X, adj, deg, S, inv, W, full):
    """Exact routes between all peaks: km, sum of detours and (if full) km whose loss strands a peak. False if a peak is unreachable.
    Runs of plain bends count as one line. Nodes are then taken out one by one, few neighbours first and peaks last, while the shortest way through
    each is kept as a line between its neighbours; the distances among the last ones left give those of all before them. `loads` goes the same way back."""
    key, back, ce, cs, cl, bufM, bufV, bufN, dg, ln, order, at, R, head, nxt, who, cb, sl, F = W; n = int(S[sN]); m = 0
    for u in range(n):
        key[u] = -1
        if u >= NP and deg[u] == 0: continue
        if u < NP or deg[u] != 2: key[u] = m; back[m] = u; m += 1
    M = bufM[:m * m].reshape(m, m); V = bufV[:m * m].reshape(m, m); N = bufN[:m * m].reshape(m, m)
    M[:] = 1e18; dg[:m] = 0; L = 0.0; S[7] = m
    for i in range(m):
        u = back[i]
        for a in range(deg[u]):
            p = u; q = adj[u, a]; l = math.sqrt((X[p, 0] - X[q, 0]) ** 2 + (X[p, 1] - X[q, 1]) ** 2)
            while key[q] < 0:
                r = adj[q, 0] if adj[q, 0] != p else adj[q, 1]
                l += math.sqrt((X[r, 0] - X[q, 0]) ** 2 + (X[r, 1] - X[q, 1]) ** 2); p = q; q = r
            j = key[q]; ce[i, a] = j; cl[i, a] = l; L += l
            if full: cs[i, a] = slot(adj, deg, q, p)
            if i < j and l < M[i, j]:
                if M[i, j] == 1e18: N[i, dg[i]] = j; N[j, dg[j]] = i; dg[i] += 1; dg[j] += 1
                M[i, j] = l; M[j, i] = l; V[i, j] = -1; V[j, i] = -1; sl[i, j] = a
    S[sL] = 0.5 * L
    # take the nodes out
    head[:m] = -1; at[:m] = 1 << 20; ne = 0
    for i in range(m): ln[i] = dg[i]
    ne = 0; free = 0
    for phase in range(2):
        for i in range(NP if phase == 0 else 0, m if phase == 0 else NP): free = push(head, nxt, who, free, dg[i], i)
        low = 0; end = m - NP if phase == 0 else m
        while ne < end:
            while head[low] < 0: low += 1
            k = head[low]; v = who[k]; head[low] = nxt[k]
            if at[v] < 1 << 20 or dg[v] != low: continue
            if low == 0 and phase == 1 and ne < m - 1: return False
            at[v] = ne; order[ne] = v; ne += 1; T = N[v]; d = 0
            for c in range(ln[v]):
                x = T[c]
                if at[x] == 1 << 20: T[d] = x; d += 1
            ln[v] = d
            for a in range(d):
                x = T[a]; dg[x] -= 1; wx = M[v, x]
                for b in range(a):
                    y = T[b]; l = wx + M[v, y]
                    if l < M[x, y]:
                        if M[x, y] == 1e18: N[x, ln[x]] = y; N[y, ln[y]] = x; ln[x] += 1; ln[y] += 1; dg[x] += 1; dg[y] += 1
                        M[x, y] = l; M[y, x] = l; V[x, y] = v; V[y, x] = v
            for a in range(d):
                x = T[a]
                if phase == 1 or x >= NP:
                    free = push(head, nxt, who, free, dg[x], x)
                    if dg[x] < low: low = dg[x]
    # distances among the peaks, last one out first
    D = 0.0; R[0, 0] = 0.0
    for p in range(1, NP):
        v = order[m - 1 - p]; row = R[p]; row[:p] = 1e18
        for a in range(ln[v]):
            x = N[v, a]; o = R[m - 1 - at[x]]; l = M[v, x]
            for q in range(p):
                z = o[q] + l
                row[q] = z if z < row[q] else row[q]
        row[p] = 0.0
        for q in range(p): R[q, p] = row[q]; D += row[q] * inv[v, order[m - 1 - q]]
    S[sD] = D
    if not full: return True
    # lines whose loss strands a peak (lowlink), with peaks counted below
    tin, low_, below, it, pe, st = F[0], F[1], F[2], F[3], F[4], F[5]
    tin[:m] = -1; it[:m] = 0; cb[:m] = 0; B = 0.0
    tin[0] = low_[0] = 0; below[0] = 1; pe[0] = -1; st[0] = 0; sp = 1; tm = 1
    while sp:
        u = st[sp - 1]
        if it[u] < deg[back[u]]:
            a = it[u]; it[u] += 1; v = ce[u, a]
            if sp > 1 and pe[u] == a: continue
            if tin[v] < 0:
                tin[v] = low_[v] = tm; tm += 1; below[v] = 1 if v < NP else 0; pe[v] = cs[u, a]; st[sp] = v; sp += 1
            elif tin[v] < low_[u]: low_[u] = tin[v]
        else:
            sp -= 1
            if sp:
                p = st[sp - 1]
                if low_[u] < low_[p]: low_[p] = low_[u]
                below[p] += below[u]
                if low_[u] > tin[p] and 0 < below[u] < NP: cb[u, pe[u]] = 1; cb[p, it[p] - 1] = 1; B += cl[u, pe[u]]
    S[sB] = B
    return True


@leaf
def loads(X, adj, deg, ld, br, S, inv, W, FL):
    """After a full refresh: share of the routes on each piece of track, by the same way back."""
    key, back, ce, cs, cl, bufM, bufV, bufN, dg, ln, order, at, R, head, nxt, who, cb, sl, F = W; m = int(S[7])
    M = bufM[:m * m].reshape(m, m); V = bufV[:m * m].reshape(m, m); N = bufN[:m * m].reshape(m, m); C, best, ix = FL[1], FL[2], FL[3]; H = FL[0][:m * m].reshape(m, m)
    for p in range(NP):
        v = order[m - 1 - p]
        for q in range(p): C[p, q] = inv[v, order[m - 1 - q]]
    for i in range(m):                                        # H[v, x]: routes on the line v-x, v taken out before x
        v = order[i]
        for a in range(ln[v]): H[v, N[v, a]] = 0.0
    for p in range(NP - 1, 0, -1):
        v = order[m - 1 - p]; d = ln[v]; T = N[v]
        best[:p] = 1e18
        for a in range(d):                                    # which neighbour the shortest way goes through
            o = R[m - 1 - at[T[a]]]; l = M[v, T[a]]; f = float(a)
            for q in range(p):
                z = o[q] + l; y = z < best[q]
                best[q] = z if y else best[q]; ix[q] = f if y else ix[q]
        for q in range(p):
            x = T[int(ix[q])]; r = m - 1 - at[x]; f = C[p, q]; H[v, x] += f
            if r > q: C[r, q] += f
            elif r < q: C[q, r] += f
    for i in range(m - 1, -1, -1):
        v = order[i]; T = N[v]
        for a in range(ln[v]):
            x = T[a]
            for b in range(a):
                y = T[b]
                if V[x, y] == v:
                    f = H[x, y] if at[x] < at[y] else H[y, x]
                    H[v, x] += f; H[v, y] += f
    for i in range(m):
        for a in range(deg[back[i]]):
            j = ce[i, a]; o = cs[i, a]
            if j < i or (i == j and o < a): continue
            w = 0.0
            if i != j and V[i, j] < 0 and sl[i, j] == a: w = H[i, j] if at[i] < at[j] else H[j, i]
            b = cb[i, a]; p = back[i]; z = a
            while True:
                q = adj[p, z]; ld[p, z] = w; br[p, z] = b
                z = slot(adj, deg, q, p); ld[q, z] = w; br[q, z] = b
                if key[q] >= 0: break
                p = q; z = 1 - z


def desk():
    """Room for `refresh` and `loads`, so that they need not ask for memory."""
    i4, i2 = np.int32, np.int16; z = np.zeros
    return ((z(NM, i4), z(NM, i4), z((NM, MD), i4), z((NM, MD), i4), z((NM, MD)), z(NM * NM), z(NM * NM, i2), z(NM * NM, i2), z(NM, i4), z(NM, i4), z(NM, i4), z(NM, i4),
             z((NP, NP)), z(NM, i4), z(NM * NM, i4), z(NM * NM, i4), z((NM, MD), np.int8), z((NM, NM), i2), z((6, NM), i4)), (z(NM * NM), z((NP, NP)), z(NP), z(NP)))


@leaf
def put(G, D, u, v, l, b):
    X, adj, deg, ld, br, cnt, S, free = G
    link(adj, deg, ld, br, u, v, l, b); d = math.hypot(X[u, 0] - X[v, 0], X[u, 1] - X[v, 1])
    S[sL] += d; S[sD] += d * l; S[sB] += d * b; S[sC] += touch(X[u, 0], X[u, 1], X[v, 0], X[v, 1], 1, D, cnt)


@leaf
def rid(G, D, u, v):
    X, adj, deg, ld, br, cnt, S, free = G
    a = slot(adj, deg, u, v); l = ld[u, a]; b = br[u, a]
    d = math.hypot(X[u, 0] - X[v, 0], X[u, 1] - X[v, 1]); cut(adj, deg, ld, br, u, v)
    S[sL] -= d; S[sD] -= d * l; S[sB] -= d * b; S[sC] += touch(X[u, 0], X[u, 1], X[v, 0], X[v, 1], -1, D, cnt)
    return l, b


@leaf
def born(G, x, y):
    X, adj, deg, ld, br, cnt, S, free = G; k = int(S[sF])
    if k > 0: u = free[k - 1]; S[sF] = k - 1
    else:
        u = int(S[sN])
        if u >= NM: return -1
        S[sN] = u + 1
    X[u, 0] = min(30.0, max(-30.0, x)); X[u, 1] = min(30.0, max(-30.0, y)); deg[u] = 0
    return u


@leaf
def die(G, u):
    G[7][int(G[6][sF])] = u; G[6][sF] += 1; G[2][u] = 0


@leaf
def en(G, A, TB):
    S = G[6]; return energy(S[sL], S[sC], S[sD], S[sB], A, TB)


@leaf
def alive(G, u): return u < NP or G[2][u] > 0


@leaf
def ok(d, T): return d <= 0 or (T > 0 and np.random.random() < math.exp(-d / T))


@leaf
def shift(G, D, A, TB, u, x, y, T, E):
    X, adj, deg, ld, br, cnt, S, free = G; log = D[8]
    x = min(30.0, max(-30.0, x)); y = min(30.0, max(-30.0, y)); ox = X[u, 0]; oy = X[u, 1]
    L = S[sL]; Q = S[sD]; B = S[sB]; g = 0.0; m = 0
    for a in range(deg[u]):
        v = adj[u, a]; d = math.sqrt((x - X[v, 0]) ** 2 + (y - X[v, 1]) ** 2) - math.sqrt((ox - X[v, 0]) ** 2 + (oy - X[v, 1]) ** 2)
        L += d; Q += d * ld[u, a]; B += d * br[u, a]; f, m = swing(u, a, x, y, X, adj, D, cnt, log, m); g += f
    F = energy(L, S[sC] + g, Q, B, A, TB)
    if ok(F - E, T):
        X[u, 0] = x; X[u, 1] = y; S[sL] = L; S[sD] = Q; S[sB] = B; S[sC] += g; new, C, R, I, f2 = D[11]
        for a in range(deg[u]):
            C[u, a, 0] = x; C[u, a, 1] = y; R[u, a, 0] = f2[a, 0]; R[u, a, 1] = f2[a, 1]
            for b in range(f2[a, 1]): I[u, a, b] = new[a + 1, b]
        return F
    undo(cnt, log, m); return E


@leaf
def bend(G, D, A, TB, u, v, x, y, T, E):
    """Try a new bend at x, y in the line u-v."""
    X, adj, deg, ld, br, cnt, S, free = G; log = D[8]; x = min(30.0, max(-30.0, x)); y = min(30.0, max(-30.0, y)); ax = X[u, 0]; ay = X[u, 1]; bx = X[v, 0]; by = X[v, 1]
    if S[sF] == 0 and S[sN] >= NM: return E
    d = math.sqrt((ax - x) ** 2 + (ay - y) ** 2) + math.sqrt((bx - x) ** 2 + (by - y) ** 2) - math.sqrt((ax - bx) ** 2 + (ay - by) ** 2); a = slot(adj, deg, u, v); l = ld[u, a]; b = br[u, a]
    new, C, R, I, f2 = D[11]; known(u, a, X, adj, D); i1, n1 = spans(ax, ay, x, y, D, new[0]); i2, n2 = spans(x, y, bx, by, D, new[1]); g, m = fork(I[u, a], R[u, a, 0], R[u, a, 1], new[0], i1, n1, new[1], i2, n2, 1, D, cnt, log)
    F = energy(S[sL] + d, S[sC] + g, S[sD] + d * l, S[sB] + d * b, A, TB)
    if ok(F - E + A[2], T):
        k = born(G, x, y); cut(adj, deg, ld, br, u, v); link(adj, deg, ld, br, u, k, l, b); link(adj, deg, ld, br, k, v, l, b)
        S[sL] += d; S[sD] += d * l; S[sB] += d * b; S[sC] += g; return F
    undo(cnt, log, m); return E


@leaf
def unbend(G, D, A, TB, u, T, E):
    """Try to leave out the bend u."""
    X, adj, deg, ld, br, cnt, S, free = G; log = D[8]; p = adj[u, 0]; q = adj[u, 1]; x = X[u, 0]; y = X[u, 1]; ax = X[p, 0]; ay = X[p, 1]; bx = X[q, 0]; by = X[q, 1]
    d = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2) - math.sqrt((ax - x) ** 2 + (ay - y) ** 2) - math.sqrt((bx - x) ** 2 + (by - y) ** 2); l = ld[u, 0]; b = br[u, 0]
    new, C, R, I, f2 = D[11]; known(u, 0, X, adj, D); known(u, 1, X, adj, D); i0, n0 = spans(ax, ay, bx, by, D, new[0]); g, m = fork(new[0], i0, n0, I[u, 0], R[u, 0, 0], R[u, 0, 1], I[u, 1], R[u, 1, 0], R[u, 1, 1], -1, D, cnt, log)
    F = energy(S[sL] + d, S[sC] + g, S[sD] + d * l, S[sB] + d * b, A, TB)
    if ok(F - E - A[2], T):
        cut(adj, deg, ld, br, u, p); cut(adj, deg, ld, br, u, q); link(adj, deg, ld, br, p, q, l, b); die(G, u)
        S[sL] += d; S[sD] += d * l; S[sB] += d * b; S[sC] += g; return F
    undo(cnt, log, m); return E


@leaf
def aim(G, D, A, TB, u, T, E):
    """Pull a line near node u just far enough to reach a cell without a line: move the end of the piece if the cell is there, else a new bend."""
    X, adj, deg, ld, br, cnt, S, free = G; w, cx, ry, rl, cl = D[:5]
    v = int(adj[u, np.random.randint(deg[u])]); dx = X[v, 0] - X[u, 0]; dy = X[v, 1] - X[u, 1]; l = math.sqrt(dx * dx + dy * dy)
    if l < 1e-6: return E
    f = np.random.random(); h = REACH + 0.8 * np.random.random()
    if np.random.random() < 0.5: h = -h
    x = X[u, 0] + f * dx - h * dy / l; y = X[u, 1] + f * dy + h * dx / l
    i = rl[min(259, max(0, int(y * 4 + 128)))]
    while ry[i] < y - 0.45: i += 1
    if ry[i] > 1e17: return E
    q = cl[i, min(139, max(0, int(x * 2 + 64)))]
    while cx[q] < x - 0.4: q += 1
    if cx[q] > 1e17 or cnt[q] > 0: return E
    x = cx[q]; y = ry[i]; t = ((x - X[u, 0]) * dx + (y - X[u, 1]) * dy) / (l * l); t = min(1.0, max(0.0, t)); m = -1
    if t * l < 0.4 and u >= NP: m = u
    elif (1 - t) * l < 0.4 and v >= NP: m = v
    elif l > 0.8: t = min(1 - 0.4 / l, max(0.4 / l, t))
    if m >= 0: bx = X[m, 0]; by = X[m, 1]
    else: bx = X[u, 0] + t * dx; by = X[u, 1] + t * dy
    d = math.sqrt((x - bx) ** 2 + (y - by) ** 2)
    if d <= REACH or d > REACH + 1.2: return E
    f = (d - REACH + 0.002 + 0.03 * np.random.random()) / d; bx += f * (x - bx); by += f * (y - by)
    if m >= 0: return shift(G, D, A, TB, m, bx, by, T, E)
    return bend(G, D, A, TB, u, v, bx, by, T, E)


@leaf
def relax(G, D, A, TB, K, T, cand, nc):
    """Cheap moves that keep the routes: shift a node, add or drop a bend, grow, slide or drop a dead end."""
    X, adj, deg, ld, br, cnt, S, free = G; E = en(G, A, TB)
    fL = (energy(S[sL] + 1.0, S[sC], S[sD], S[sB], A, TB) - E); fD = (energy(S[sL], S[sC], S[sD] * 1.005, S[sB], A, TB) - E) / (0.005 * max(S[sD], 1e-9))
    for _ in range(K):
        u = cand[np.random.randint(nc)] if nc > 0 else np.random.randint(int(S[sN]))
        if not alive(G, u): continue
        if np.random.random() < A[len(A) - 1]:
            if deg[u] > 0: E = aim(G, D, A, TB, u, T, E)
            continue
        r = np.random.random()
        if r < 0.72:
            if u < NP: continue
            s = 0.04 * math.exp(np.random.random() * 3.2)
            gx = 0.0; gy = 0.0
            if r < 0.72 * A[4]:
                for a in range(deg[u]):
                    v = adj[u, a]; ex = X[v, 0] - X[u, 0]; ey = X[v, 1] - X[u, 1]; f = (fL + fD * ld[u, a]) / (math.sqrt(ex * ex + ey * ey) + 1e-9); gx += f * ex; gy += f * ey
                f = math.sqrt(gx * gx + gy * gy)
                if f < 1e-9: continue
                f = s * (0.3 + 1.2 * np.random.random()) / f; gx *= f; gy *= f; s *= 0.25
            E = shift(G, D, A, TB, u, X[u, 0] + gx + s * np.random.normal(), X[u, 1] + gy + s * np.random.normal(), T, E)
        elif r < 0.80:
            if u < NP or deg[u] != 2: continue
            a = adj[u, 0]; b = adj[u, 1]
            if slot(adj, deg, a, b) >= 0: continue
            E = unbend(G, D, A, TB, u, T, E)
        elif r < 0.88:
            if deg[u] == 0: continue
            v = adj[u, np.random.randint(deg[u])]; f = 0.2 + 0.6 * np.random.random(); s = 0.1 + 0.5 * np.random.random()
            E = bend(G, D, A, TB, u, v, X[u, 0] * (1 - f) + X[v, 0] * f + s * np.random.normal(), X[u, 1] * (1 - f) + X[v, 1] * f + s * np.random.normal(), T, E)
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


@leaf
def sweep(G, D):
    """Remove whatever no longer hangs together with peak 0. False if that would take a peak."""
    X, adj, deg, ld, br, cnt, S, free = G; n = int(S[sN]); F = D[9][18]; seen = F[0]; st = F[1]; seen[:n] = 0; st[0] = 0; h = 1; seen[0] = 1
    while h:
        h -= 1; u = st[h]
        for a in range(deg[u]):
            v = adj[u, a]
            if not seen[v]: seen[v] = 1; st[h] = v; h += 1
    for u in range(NP):
        if not seen[u]: return False
    for u in range(NP, n):
        if not seen[u] and deg[u] > 0:
            while deg[u] > 0:
                v = adj[u, 0]; rid(G, D, u, v)
                if deg[v] == 0: die(G, v)
            die(G, u)
    return True


@leaf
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


@leaf
def near_seg(G, u, reach):
    """Random piece of track near node u (not touching it): returns ends and the closest point's share, or -1."""
    X, adj, deg, ld, br, cnt, S, free = G; n = int(S[sN]); bx = -1; by = -1; bt = 0.0; bd = 1e18
    for p in range(n):
        if p == u: continue
        for a in range(deg[p]):
            q = adj[p, a]
            if q < p or q == u: continue
            dx = X[q, 0] - X[p, 0]; dy = X[q, 1] - X[p, 1]; l2 = dx * dx + dy * dy
            t = ((X[u, 0] - X[p, 0]) * dx + (X[u, 1] - X[p, 1]) * dy) / l2 if l2 > 0 else 0.0
            t = min(1.0, max(0.0, t)); d = (X[p, 0] + t * dx - X[u, 0]) ** 2 + (X[p, 1] + t * dy - X[u, 1]) ** 2
            if d > reach * reach: continue
            d = math.sqrt(d)
            d *= 0.3 + 1.4 * np.random.random()
            if d < bd: bd = d; bx = p; by = q; bt = t
    return bx, by, bt


@leaf
def tie(G, D, p, q, t):
    """A node on piece p-q at share t: an end if close, else a new one."""
    X, adj, deg, ld, br, cnt, S, free = G; d = math.hypot(X[p, 0] - X[q, 0], X[p, 1] - X[q, 1])
    if t * d < 0.3 and deg[p] < MD - 1: return p
    if (1 - t) * d < 0.3 and deg[q] < MD - 1: return q
    m = born(G, X[p, 0] + t * (X[q, 0] - X[p, 0]), X[p, 1] + t * (X[q, 1] - X[p, 1]))
    if m < 0: return -1
    l, b = rid(G, D, p, q); put(G, D, p, m, l, b); put(G, D, m, q, l, b)
    return m


@leaf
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


@leaf
def inside(x, y, reg):
    """Is the place in the box reg = (middle x, y, direction x, y, half length, half width)?"""
    x -= reg[0]; y -= reg[1]
    return abs(x * reg[2] + y * reg[3]) < reg[4] and abs(y * reg[2] - x * reg[3]) < reg[5]


@leaf
def pick(G, reg):
    n = int(G[6][sN]); k = 0
    while True:
        u = np.random.randint(n)
        if G[2][u] > 0:
            k += 1
            if k > 300 or inside(G[0][u, 0], G[0][u, 1], reg): return u


@njit
def shake(G, D, c, reg):
    """One change of layout. c returns the middle of it."""
    X, adj, deg, ld, br, cnt, S, free = G; cells, cum = D[6], D[7]
    r = np.random.random(); u = pick(G, reg); c[0] = X[u, 0]; c[1] = X[u, 1]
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
        if k < len(cnt) and cnt[k] == 0 and inside(cells[k, 0], cells[k, 1], reg):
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


@leaf
def copy(G, H):
    X, adj, deg, ld, br, cnt, S, free = G; Y, bdj, eeg, me, cr, dnt, U, gree = H; n = int(max(S[sN], U[sN]))
    for u in range(n):
        Y[u, 0] = X[u, 0]; Y[u, 1] = X[u, 1]; eeg[u] = deg[u]; gree[u] = free[u]
        for a in range(deg[u]): bdj[u, a] = adj[u, a]; cr[u, a] = br[u, a]
    for q in range(len(cnt)): dnt[q] = cnt[q]
    for i in range(len(S)): U[i] = S[i]


@njit
def anneal(G, H, BST, D, A, TB, steps, T0, T1, K, seed, reg, every, free_K):
    """Metropolis walk over layouts from temperature T0 to T1. Returns the energy of the last (H) and the best (BST) layout."""
    np.random.seed(seed); X, adj, deg, ld, br, cnt, S, free = G; inv, W, FL = D[5], D[9], D[10]
    c = np.zeros(2); cand = np.empty(NM, np.int32)
    refresh(X, adj, deg, S, inv, W, True); loads(X, adj, deg, ld, br, S, inv, W, FL)
    E = en(G, A, TB); copy(G, H); copy(G, BST); EB = E
    for it in range(steps):
        T = T0 * (T1 / T0) ** (it / steps) * min(1.0, max(0.05, (energy(S[sL] + 5.0, S[sC], S[sD], S[sB], A, TB) - E) / (5.0 * STEEP)))   # colder where more track hardly costs: there the layout would melt
        if every > 0 and it % every == 0:                         # small moves alone, all over the region
            nc = 0
            for u in range(int(S[sN])):
                if alive(G, u) and inside(X[u, 0], X[u, 1], reg): cand[nc] = u; nc += 1
            refresh(X, adj, deg, S, inv, W, True); loads(X, adj, deg, ld, br, S, inv, W, FL)
            if nc: relax(G, D, A, TB, free_K, T * A[3], cand, nc)
            refresh(X, adj, deg, S, inv, W, False); E = en(G, A, TB); copy(G, H)
            if E < EB: EB = E; copy(H, BST)
        good = shake(G, D, c, reg)
        if good: good = refresh(X, adj, deg, S, inv, W, True)
        if good:
            nc = 0; rr = 2.5 + 3.0 * np.random.random()
            for u in range(int(S[sN])):
                if alive(G, u) and abs(X[u, 0] - c[0]) < rr and abs(X[u, 1] - c[1]) < rr: cand[nc] = u; nc += 1
            F = en(G, A, TB); good = nc > 0 and F - E < A[5] + A[6] * T
            if good:
                loads(X, adj, deg, ld, br, S, inv, W, FL)
                for k in range(len(A) // 2 - 4):
                    F = relax(G, D, A, TB, K << max(0, k - 1), T * A[3], cand, nc); good = F - E < A[7 + 2 * k] + A[8 + 2 * k] * T
                    if not good: break
                if good: good = refresh(X, adj, deg, S, inv, W, False)
            if good: F = en(G, A, TB); good = ok(F - E, T)
        if good:
            E = F; copy(G, H)
            if E < EB: EB = E; copy(H, BST)
        else: copy(H, G)
    return E, EB


@njit
def polish(G, H, D, A, TB, rounds, K, T, seed):
    """Only small moves, everywhere, colder and colder; G is left at the best state found (H is scratch)."""
    np.random.seed(seed); X, adj, deg, ld, br, cnt, S, free = G; inv, W, FL = D[5], D[9], D[10]; cand = np.empty(1, np.int32); EB = 1e18
    for r in range(rounds):
        refresh(X, adj, deg, S, inv, W, True); loads(X, adj, deg, ld, br, S, inv, W, FL); E = en(G, A, TB)
        if E < EB: EB = E; copy(G, H)
        relax(G, D, A, TB, K, T * (1 - r / rounds) ** 2, cand, 0)
    refresh(X, adj, deg, S, inv, W, True); E = en(G, A, TB)
    if E < EB: return E
    copy(H, G); return EB


@leaf
def wipe(G):
    G[2][:] = 0; G[5][:] = 0; G[6][:] = 0; G[6][sN] = NP


@leaf
def side(X, u, v, cut_):
    return (0.5 * (X[u, 0] + X[v, 0]) - cut_[0]) * cut_[2] + (0.5 * (X[u, 1] + X[v, 1]) - cut_[1]) * cut_[3]


@njit
def cross(P, Q, G, D, reg, box, seed):
    """G = the lines of Q in the region (box: inside the box, else: beyond the line through its middle) and the lines of P elsewhere, loose ends tied together. False if that fails."""
    np.random.seed(seed); X, adj, deg, ld, br, cnt, S, free = G; wipe(G); X[:NP] = P[0][:NP]; mp = np.empty(NM, np.int32); loose = np.zeros(NM, np.bool_)
    for par in range(2):
        O = P if par == 0 else Q; oX = O[0]; n = int(O[6][sN])
        for u in range(n): mp[u] = u if u < NP else -1
        for u in range(n):
            for a in range(O[2][u]):
                v = O[1][u, a]
                if v < u: continue
                mx = 0.5 * (oX[u, 0] + oX[v, 0]); my = 0.5 * (oX[u, 1] + oX[v, 1])
                here = inside(mx, my, reg) if box else (mx - reg[0]) * reg[2] + (my - reg[1]) * reg[3] > 0
                if here != (par == 1): continue
                for e in range(2):
                    w = u if e == 0 else v
                    if mp[w] < 0:
                        mp[w] = born(G, oX[w, 0], oX[w, 1])
                        if mp[w] < 0: return False
                x = mp[u]; y = mp[v]
                if slot(adj, deg, x, y) >= 0: continue
                if deg[x] >= MD - 1 or deg[y] >= MD - 1: return False
                put(G, D, x, y, 0.0, 0)
        for u in range(n):
            if mp[u] >= NP and deg[mp[u]] < O[2][u]: loose[mp[u]] = True
    n = int(S[sN])
    for u in range(NP, n):
        if not loose[u] or deg[u] == 0 or deg[u] > 2: continue
        # another end close by: the two become one; else the closest piece of line
        bd = 0.6; v = -1
        for w in range(n):
            if w != u and deg[w] > 0 and slot(adj, deg, u, w) < 0:
                d = math.hypot(X[w, 0] - X[u, 0], X[w, 1] - X[u, 1])
                if d < bd: bd = d; v = w
        if v >= 0:
            if deg[v] < MD - 1: put(G, D, u, v, 0.0, 0)
        elif deg[u] == 1:
            p, q, t = near_seg(G, u, 5.0)
            if p >= 0:
                v = tie(G, D, p, q, t)
                if v >= 0 and v != u and slot(adj, deg, u, v) < 0: lay(G, D, u, v)
    # still in parts? join them by the shortest line
    for _ in range(12):
        n = int(S[sN]); seen = np.zeros(n, np.bool_); st = np.empty(n, np.int32); st[0] = 0; h = 1; seen[0] = True; left = NP - 1
        while h:
            h -= 1; u = st[h]
            for a in range(deg[u]):
                v = adj[u, a]
                if not seen[v]:
                    seen[v] = True; st[h] = v; h += 1
                    if v < NP: left -= 1
        if left == 0: return sweep(G, D)
        bd = 1e18; p = -1; q = -1
        for u in range(n):
            if seen[u] and deg[u] < MD - 1:
                for v in range(n):
                    if not seen[v] and (v < NP or deg[v] > 0) and deg[v] < MD - 1:
                        d = math.hypot(X[u, 0] - X[v, 0], X[u, 1] - X[v, 1])
                        if d < bd: bd = d; p = u; q = v
        if p < 0: return False
        put(G, D, p, q, 0.0, 0)
    return False


def breed(P, EP, Q, G, H, B, D, A, TB, tries, steps, T0, T1, K, seed, every, free_K):
    """Again and again: a part of P is replaced by the same part of Q (or only worked over), then the surroundings are annealed. P becomes the child if that is better."""
    rng = np.random.default_rng(seed); X = P[0]; reg = np.zeros(6); some = lambda a, b: a + b * rng.random()
    for i in range(tries):
        t = some(0, 2 * math.pi); on = np.flatnonzero(P[2] > 0); reg[:2] = X[on[rng.integers(len(on))]]; reg[2] = math.cos(t); reg[3] = math.sin(t)
        kind = rng.integers(3)                                # 0: beyond a line, 1: a box, 2: only work over
        if kind == 2: copy(P, G); reg[4:] = some(4, 6)
        elif kind == 1:
            reg[4] = some(3, 9); reg[5] = some(3, 9)
            if not cross(P, Q, G, D, reg, True, int(rng.integers(1 << 30))): continue
            reg[4:] += 2
        else:
            if not cross(P, Q, G, D, reg, False, int(rng.integers(1 << 30))): continue
            reg[4] = 4; reg[5] = 100
        E, EB = anneal(G, H, B, D, A, TB, steps, T0, T1, K, int(rng.integers(1 << 30)), reg, every, free_K)
        if EB < EP - 1e-9: EP = EB; copy(B, P)
    return EP


def scales(people):
    return np.array([NP * (NP - 1) / 2, people[:, 2].sum(), BEND, LOCAL, PULL, *np.ravel(GIVE), AIM])


def prep(people, peaks):
    """The map in rows from south to north, each row from west to east and closed by an empty cell far away; tables tell where to start looking."""
    p = people[np.lexsort((people[:, 0], people[:, 1]))]; ry, at = np.unique(p[:, 1], return_index=True); p = np.insert(p, at[1:], [[1e18, 0, 0]], axis=0); p = np.r_[p, [[1e18, 0, 0]]]
    at = np.r_[at + np.arange(len(at)), len(p)]; ry = np.r_[ry, 1e18]; rl = np.searchsorted(ry, np.arange(260) / 4 - 32).astype(np.int32)
    cl = np.array([a + np.searchsorted(p[a:b, 0], np.arange(140) / 2 - 32) for a, b in zip(at, at[1:])]).astype(np.int32)
    d = cdist(peaks, peaks); inv = 1 / np.where(d == 0, 1, d); np.fill_diagonal(inv, 0); p = np.ascontiguousarray(p); W, FL = desk()
    small = np.int16 if len(p) < 32000 else np.int32
    runs = tuple(np.full(k, v, t) for k, v, t in (((MD + 1, 2 * len(ry)), 0, small), ((NM, MD, 4), 1e9, float), ((NM, MD, 2), 0, small), ((NM, MD, 2 * len(ry)), 0, small), ((MD, 2), 0, small)))  # memory of `swing`
    return p[:, 2].copy(), p[:, 0].copy(), ry, rl, cl, inv, p[:, :2].copy(), np.cumsum(p[:, 2]), np.zeros(20000, np.int32), W, FL, runs


def fresh(ncell):
    return (np.zeros((NM, 2)), np.zeros((NM, MD), np.int32), np.zeros(NM, np.int32), np.zeros((NM, MD)), np.zeros((NM, MD), np.int8), np.zeros(ncell, np.int16), np.zeros(8), np.zeros(NM, np.int32))


def tree(G, D, peaks):
    """Start: peaks joined whenever no third peak lies in the circle between them (Gabriel graph)."""
    G[0][:NP] = peaks; G[6][sN] = NP; d2 = cdist(peaks, peaks) ** 2
    for a in range(NP):
        for b in range(a + 1, NP):
            if all(d2[a, c] + d2[b, c] >= d2[a, b] for c in range(NP) if c != a and c != b) and max(G[2][a], G[2][b]) < MD - 1: put(G, D, a, b, 0.0, 0)


def start(people, peaks, D):
    G = fresh(len(D[0])); tree(G, D, peaks); return G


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
    if job[0] == "breed":
        _, P, EP, Q, tries, steps, hot, cold, seed = job; n = len(P[5]); G, H, B = fresh(n), fresh(n), fresh(n)
        E = breed(P, EP, Q, G, H, B, *WORLD, tries, steps, hot, cold, MOVES, seed, EACH, FREE); return E, P
    if job[0] == "polish":
        _, P, rounds, moves, T, seed = job; E = polish(P, fresh(len(P[5])), *WORLD, rounds, moves, T, seed); return E, P
    layout, steps, hot, cold, seed = job
    H, B = fresh(len(layout[5])), fresh(len(layout[5]))
    E, best = anneal(layout, H, B, *WORLD, steps, hot, cold, MOVES, seed, EVERY, EACH, FREE)
    return E, H, best, B


def serve(pipe):
    while True: pipe.send(work(pipe.recv()))


def hire(n):
    """Workers behind plain pipes: multiprocessing.Pool needs a writable /dev/shm, which a locked-down machine may not have."""
    fork = multiprocessing.get_context("fork"); ends = []
    for _ in range(n): near, far = fork.Pipe(); fork.Process(target=serve, args=(far,), daemon=True).start(); far.close(); ends.append(near)      # far closed before the next fork: the loss of a worker is noticed at once
    return ends


def share(workers, jobs):
    todo, busy, done = list(enumerate(jobs))[::-1], {}, [None] * len(jobs)
    while todo or busy:
        for w in workers:
            if todo and w not in busy: busy[w], job = todo.pop(); w.send(job)
        for w in multiprocessing.connection.wait(list(busy)): done[busy.pop(w)] = w.recv()
    return done


def search(people, peaks, workers, began):
    """First a crowd of layouts that cools down, then the better ones take over parts of each other."""
    crowd = [(0.0, start(people, peaks, WORLD[0]))] * STAGES[0][0]; best = (1e18, None); T = lambda i: HOT * (MILD / HOT) ** (i / len(STAGES)); pool = []
    late = lambda t: 2 * time.time() - t - began > 520            # the next stage might not end in 10 minutes: only on a machine about twice as slow as a desktop
    for i, (many, steps) in enumerate(STAGES):
        t = time.time(); crowd = sorted(crowd, key=lambda c: c[0])[:many]
        done = share(workers, [(G, steps, T(i), T(i + 1), 1000 * i + j) for j, (_, G) in enumerate(crowd)])
        crowd = [(E, H) for E, H, _, _ in done]; pool = [(e, B) for _, _, e, B in done]
        if late(t): break
    json.dump(network(min(pool, key=lambda b: b[0])[1]), open(sys.argv[2], "w"))
    pool = sorted(pool, key=lambda b: b[0]); rng = np.random.default_rng(7); n = len(pool)
    for r in range(ROUNDS):
        if late(t): break
        t = time.time(); f = r / ROUNDS; hot = WARM[0] * (WARM[1] / WARM[0]) ** f; mate = [(i + 1 + int(rng.integers(n - 1))) % n for i in range(n)] if n > 1 else [0]
        pool = share(workers, [("breed", P, E, pool[mate[i]][1], TRIES, SHORT, hot, COLD, 50000 + 100 * r + i) for i, (E, P) in enumerate(pool)])
        if r in CULL: n = CULL[r]; pool = sorted(pool, key=lambda b: b[0])[:n]
    best = min([best] + pool, key=lambda b: b[0]); E, P = share(workers, [("polish", best[1], *LAST, 1)])[0]
    return E, P


def out_of_time(*_): raise TimeoutError


def network(B):
    X, adj, deg, S = B[0], B[1], B[2], B[6]
    ids = [u for u in range(int(S[sN])) if u < NP or deg[u] > 0]; m = {u: i for i, u in enumerate(ids)}
    return {"nodes": [X[u].tolist() for u in ids], "links": [[m[u], m[int(adj[u, a])]] for u in ids for a in range(deg[u]) if u < adj[u, a]], "peaks": list(range(NP))}


if __name__ == "__main__":
    began = time.time(); city = json.load(open(sys.argv[1])); people, peaks = np.array(city["people"], float), np.array(city["peaks"], float); NP = len(peaks)
    WORLD = (prep(people, peaks), scales(people), expected(facts(people)))      # map, scales of the energy, table
    _, _, _, first = work((start(people, peaks, WORLD[0]), 50, HOT, HOT, 0))          # compiles once, before the two workers are hired
    json.dump(network(first), open(sys.argv[2], "w"))
    work(("breed", first, 1e18, first, 9, 1, COLD, COLD, 0)); work(("polish", first, 1, 1, COLD, 0))     # compiles the rest
    signal.signal(signal.SIGALRM, out_of_time); signal.alarm(max(1, int(575 - time.time() + began)))
    try: score, B = search(people, peaks, hire(2), began)
    except (EOFError, OSError, TimeoutError): sys.exit(print("a worker was lost or the time is over: the last network written stays"))
    signal.alarm(0); json.dump(network(B), open(sys.argv[2], "w")); S = B[6]
    print(f"expected score {score:.1f}, {S[sL]:.0f} km, {time.time() - began:.0f} s")
