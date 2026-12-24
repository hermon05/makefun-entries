#!/usr/bin/env python3
"""Design a railway from population + peaks only.

Method: candidate long straight corridors (lines at many angles/offsets
through dense population, ring arcs, peak-to-peak segments) -> greedy
coverage selection -> build graph (chain nodes + peak connectors) ->
connect / eliminate peak-separating bridges / detour shortcuts / prune
under constraints -> planarize crossings.  numpy/scipy only, deterministic.
"""
import json, math, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

PARAMS = dict(
    cov_target=None,      # None -> adaptive from density (see design)
    detour_target=None,   # None -> adaptive from population
    cut_target=0.018,
    line_thr_frac=0.0011,   # covered pop per km > this share of total
    peak_bonus_frac=0.008, # greedy bonus per newly-near peak (share of pop)
    greedy_len_bias=1.5,
    split_len=1.5,          # chain node spacing along selected segments
    prune_passes=8,
)


# ------------------------------------------------------------------ segments
def seg_coverage(people_pts, segs):
    """segs: list of (a,b) arrays. Return bool (cells x segs) within 1 km."""
    a = np.array([s[0] for s in segs], float)
    b = np.array([s[1] for s in segs], float)
    ab = b - a
    denom = np.maximum((ab * ab).sum(1), 1e-12)
    cover = np.zeros((len(people_pts), len(segs)), bool)
    for s in range(0, len(segs), 256):
        aa, abb, dd = a[s:s+256], ab[s:s+256], denom[s:s+256]
        t = ((people_pts[:, None, :] - aa[None]) * abb[None]).sum(2) / dd[None]
        t = np.clip(t, 0, 1)
        proj = aa[None] + t[:, :, None] * abb[None]
        d2 = ((people_pts[:, None, :] - proj) ** 2).sum(2)
        cover[:, s:s+256] = d2 <= 1.0
    return cover


def polyline_length(pts):
    pts = np.asarray(pts, float)
    return float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def candidate_segments(people, peaks, P):
    """Return list of dicts: pts (polyline), length, kind."""
    pts, w = people[:, :2], people[:, 2]
    total = w.sum()
    thr = P['line_thr_frac'] * total
    centroid = (pts * w[:, None]).sum(0) / total
    cands = []

    # ---- straight lines: angles x offsets
    rel = pts - centroid
    for ai in range(12):
        th = ai * math.pi / 12
        u = np.array([math.cos(th), math.sin(th)])       # along
        v = np.array([-math.sin(th), math.cos(th)])      # perp
        t = rel @ u
        d = rel @ v
        for off in np.arange(-28.0, 28.01, 1.0):
            m = np.abs(d - off) <= 1.0
            if m.sum() < 5:
                continue
            tb = np.floor(t[m]).astype(int)
            lo, hi = tb.min(), tb.max()
            bins = np.bincount(tb - lo, weights=w[m], minlength=hi - lo + 1)
            # smooth 3
            sm = np.convolve(bins, [1, 2, 1], mode='same') / 4.0
            good = sm > thr
            # runs, merging gaps <=2
            runs = []
            i = 0
            while i < len(good):
                if good[i]:
                    j = i
                    gap = 0
                    last = i
                    while j + 1 < len(good):
                        if good[j + 1]:
                            j += 1; last = j; gap = 0
                        elif gap < 2:
                            j += 1; gap += 1
                        else:
                            break
                    runs.append((i, last))
                    i = last + 1
                else:
                    i += 1
            for a_bin, b_bin in runs:
                t0 = lo + a_bin - 0.5
                t1 = lo + b_bin + 1.5
                if t1 - t0 < 5.0:
                    continue
                p0 = centroid + u * t0 + v * off
                p1 = centroid + u * t1 + v * off
                cands.append(dict(pts=[p0, p1], length=float(t1 - t0), kind='line'))

    # ---- ring arcs around centroid
    r_cell = np.hypot(rel[:, 0], rel[:, 1])
    ang_cell = np.arctan2(rel[:, 1], rel[:, 0])
    for R in np.arange(3.5, 26.01, 1.75):
        m = np.abs(r_cell - R) <= 1.0
        if m.sum() < 5:
            continue
        nb = 72
        bins = np.bincount(((ang_cell[m] + math.pi) / (2 * math.pi) * nb).astype(int) % nb,
                           weights=w[m], minlength=nb)
        arc_km = 2 * math.pi * R / nb
        sm = (np.roll(bins, 1) + 2 * bins + np.roll(bins, -1)) / 4.0 / arc_km
        good = sm > thr
        if good.all():
            angs = np.linspace(-math.pi, math.pi, 73)
            poly = [centroid + R * np.array([math.cos(a), math.sin(a)]) for a in angs]
            cands.append(dict(pts=poly, length=2 * math.pi * R, kind='ring'))
            continue
        # runs on circle (duplicate array)
        g2 = np.concatenate([good, good])
        i = 0
        seen = set()
        while i < nb:
            if g2[i] and i not in seen:
                j = i
                while j + 1 < i + nb and g2[j + 1]:
                    j += 1
                for k in range(i, j + 1):
                    seen.add(k % nb)
                if (j - i + 1) * arc_km >= 5.0:
                    a0 = -math.pi + i / nb * 2 * math.pi
                    a1 = -math.pi + (j + 1) / nb * 2 * math.pi
                    steps = max(2, int((a1 - a0) * R / 1.5))
                    angs = np.linspace(a0, a1, steps + 1)
                    poly = [centroid + R * np.array([math.cos(a), math.sin(a)]) for a in angs]
                    cands.append(dict(pts=poly, length=float((a1 - a0) * R), kind='ring'))
                i = j + 1
            else:
                i += 1

    # ---- peak-to-peak segments
    n_pk = len(peaks)
    for i in range(n_pk):
        for j in range(i + 1, n_pk):
            L = float(np.hypot(peaks[i, 0] - peaks[j, 0], peaks[i, 1] - peaks[j, 1]))
            if 5.0 <= L <= 32.0:
                cands.append(dict(pts=[peaks[i].copy(), peaks[j].copy()], length=L, kind='peakpair'))
    return cands, centroid


def cand_coverage(people, peaks, cands):
    """Coverage bool matrix + peaks-near bool matrix for candidates."""
    sub_segs = []      # (a,b)
    owner = []
    for ci, c in enumerate(cands):
        pts = c['pts']
        for a, b in zip(pts, pts[1:]):
            sub_segs.append((np.asarray(a, float), np.asarray(b, float)))
            owner.append(ci)
    cover_sub = seg_coverage(people[:, :2], sub_segs)
    cover = np.zeros((len(people), len(cands)), bool)
    for si, ci in enumerate(owner):
        cover[:, ci] |= cover_sub[:, si]
    # peaks near (<=1.2 km)
    pk_sub = seg_coverage(peaks, sub_segs) if len(peaks) else np.zeros((0, len(sub_segs)), bool)
    # seg_coverage uses radius 1.0; acceptable proxy
    peaks_near = np.zeros((len(cands), len(peaks)), bool)
    for si, ci in enumerate(owner):
        peaks_near[ci] |= pk_sub[:, si]
    return cover, peaks_near


# ------------------------------------------------------------------ graph utils
def bridges_and_blocks(n, sel_edges, E, peak_set):
    adj = [[] for _ in range(n)]
    for eid in sel_edges:
        u, v, _ = E[eid]
        adj[u].append((v, eid)); adj[v].append((u, eid))
    disc = [-1] * n; low = [0] * n; parent_edge = [-1] * n; parent = [-1] * n
    sub_peak = [1 if i in peak_set else 0 for i in range(n)]
    total_peak = len(peak_set)
    timer = 0
    bridge_eids = set(); sep_bridge_eids = set()
    for start in range(n):
        if disc[start] != -1 or not adj[start]:
            continue
        stack = [(start, 0)]
        disc[start] = low[start] = timer; timer += 1
        while stack:
            u, i = stack[-1]
            if i < len(adj[u]):
                v, eid = adj[u][i]
                stack[-1] = (u, i + 1)
                if eid == parent_edge[u]:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer; timer += 1
                    parent_edge[v] = eid; parent[v] = u
                    stack.append((v, 0))
                else:
                    low[u] = min(low[u], disc[v])
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    low[p] = min(low[p], low[u])
                    sub_peak[p] += sub_peak[u]
                    if low[u] > disc[p]:
                        bridge_eids.add(parent_edge[u])
                        if 0 < sub_peak[u] < total_peak:
                            sep_bridge_eids.add(parent_edge[u])
    block = [-1] * n; nb = 0
    for s in range(n):
        if block[s] != -1:
            continue
        stack = [s]; block[s] = nb
        while stack:
            u = stack.pop()
            for v, eid in adj[u]:
                if eid in bridge_eids or block[v] != -1:
                    continue
                block[v] = nb; stack.append(v)
        nb += 1
    comp = [-1] * n; nc = 0
    for s in range(n):
        if comp[s] != -1 or not adj[s]:
            continue
        stack = [s]; comp[s] = nc
        while stack:
            u = stack.pop()
            for v, eid in adj[u]:
                if comp[v] == -1:
                    comp[v] = nc; stack.append(v)
        nc += 1
    return sep_bridge_eids, bridge_eids, block, comp


def peak_distances(n, sel_edges, E, n_peaks):
    rows, cols, ws = [], [], []
    for eid in sel_edges:
        u, v, L = E[eid]
        rows += [u, v]; cols += [v, u]; ws += [L, L]
    g = csr_matrix((ws, (rows, cols)), shape=(n, n))
    return dijkstra(g, indices=list(range(n_peaks)))


def detour_of(dist_pk, peaks):
    n = len(peaks)
    if n < 2:
        return 1.0
    d = dist_pk[:, :n]
    straight = np.hypot(peaks[:, None, 0] - peaks[None, :, 0],
                         peaks[:, None, 1] - peaks[None, :, 1])
    iu = np.triu_indices(n, 1)
    s = straight[iu]
    ok = s > 1e-9
    if not np.isfinite(d[iu][ok]).all():
        return float('inf')
    return float(np.mean(d[iu][ok] / s[ok]))


# ------------------------------------------------------------------ state
class State:
    def __init__(self, people, peaks, nodes, P):
        self.people = people; self.peaks = peaks
        self.nodes = np.asarray(nodes, float)
        self.n_peaks = len(peaks)
        self.w = people[:, 2]; self.total = self.w.sum()
        self.P = P
        self.E = []
        self.edge_id = {}
        self.selected = set()
        self.cover = np.zeros((len(people), 0), bool)
        self.cover_count = np.zeros(len(people), np.int32)
        self.covered_w = 0.0

    @property
    def n(self):
        return len(self.nodes)

    @property
    def elen(self):
        return np.array([e[2] for e in self.E]) if self.E else np.zeros(0)

    def ensure_edge(self, u, v):
        u, v = int(u), int(v)
        key = (min(u, v), max(u, v))
        if key in self.edge_id:
            return self.edge_id[key]
        L = float(np.hypot(self.nodes[u, 0] - self.nodes[v, 0],
                           self.nodes[u, 1] - self.nodes[v, 1]))
        eid = len(self.E)
        self.E.append((u, v, L)); self.edge_id[key] = eid
        col = seg_coverage(self.people[:, :2],
                           [(self.nodes[u], self.nodes[v])])
        self.cover = np.hstack([self.cover, col]) if self.cover.shape[1] else col
        return eid

    def add(self, eid):
        if eid in self.selected:
            return
        self.selected.add(eid)
        newly = self.cover[:, eid] & (self.cover_count == 0)
        self.cover_count += self.cover[:, eid]
        self.covered_w += float(self.w[newly].sum())

    def remove(self, eid):
        if eid not in self.selected:
            return
        self.selected.discard(eid)
        self.cover_count -= self.cover[:, eid]
        lost = self.cover[:, eid] & (self.cover_count == 0)
        self.covered_w -= float(self.w[lost].sum())

    def length(self):
        return float(sum(self.E[e][2] for e in self.selected))

    def metrics(self):
        sel = list(self.selected)
        dist = peak_distances(self.n, sel, self.E, self.n_peaks)
        sep, _, _, comp = bridges_and_blocks(self.n, sel, self.E, set(range(self.n_peaks)))
        L = self.length()
        return dict(length=L, cov=self.covered_w / self.total,
                    detour=detour_of(dist, self.peaks),
                    cut=sum(self.E[e][2] for e in sep) / L if L else 1.0,
                    edges=len(sel))


def connect_all(st, log):
    n, n_peaks = st.n, st.n_peaks
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for eid in st.selected:
        u, v, _ = st.E[eid]
        parent[find(u)] = find(v)
    must = set(range(n_peaks))
    for eid in st.selected:
        must.add(st.E[eid][0]); must.add(st.E[eid][1])
    comps = {}
    for m in must:
        comps.setdefault(find(m), []).append(m)
    comps = list(comps.values())
    if len(comps) <= 1:
        return
    rows, cols, ws = [], [], []
    for (u, v, L) in st.E:
        rows += [u, v]; cols += [v, u]; ws += [L, L]
    g = csr_matrix((ws, (rows, cols)), shape=(n, n))
    comp_dist, comp_pred, comp_src = [], [], []
    for nodes_c in comps:
        d, pred = dijkstra(g, indices=nodes_c, return_predecessors=True)
        if d.ndim == 1:
            d, pred = d[None], pred[None]
        best = np.argmin(d, axis=0)
        comp_dist.append(d[best, np.arange(n)])
        comp_pred.append(pred[best, np.arange(n)])
        comp_src.append(np.array(nodes_c)[best])
    pairs = []
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            dj = comp_dist[i][comps[j]]
            k = int(np.argmin(dj))
            if np.isfinite(dj[k]):
                pairs.append((float(dj[k]), i, j, comps[j][k]))
    pairs.sort()
    cparent = list(range(len(comps)))
    def cfind(x):
        while cparent[x] != x:
            cparent[x] = cparent[cparent[x]]; x = cparent[x]
        return x
    node_comp = {}
    for ci, nodes_c in enumerate(comps):
        for m in nodes_c:
            node_comp[m] = ci
    for dist_ij, i, j, target in pairs:
        if cfind(i) == cfind(j):
            continue
        path = [target]; cur = target
        while cur != comp_src[i][target]:
            cur = int(comp_pred[i][cur])
            if cur < 0:
                break
            path.append(cur)
        for a, b in zip(path, path[1:]):
            st.add(st.ensure_edge(a, b))
            for x in (a, b):
                if x in node_comp:
                    cparent[cfind(node_comp[x])] = cfind(i)
        cparent[cfind(j)] = cfind(i)
    # any peak still isolated (no candidate path): direct edge to nearest node
    _, _, _, comp = bridges_and_blocks(n, list(st.selected), st.E, set(range(n_peaks)))
    main = comp[0] if n_peaks else -1
    for p in range(n_peaks):
        if comp[p] != main:
            d = np.hypot(st.nodes[:, 0] - st.nodes[p, 0], st.nodes[:, 1] - st.nodes[p, 1])
            d[p] = np.inf
            # nearest node in main comp
            cand = [i for i in range(n) if comp[i] == main]
            q = min(cand, key=lambda i: d[i]) if cand else int(np.argmin(d))
            st.add(st.ensure_edge(p, q))
            _, _, _, comp = bridges_and_blocks(n, list(st.selected), st.E, set(range(n_peaks)))
            main = comp[0]


def eliminate_bridges(st, log):
    P = st.P; n = st.n; peak_set = set(range(st.n_peaks))
    for _ in range(600):
        sel = list(st.selected)
        sep, bridges, block, comp = bridges_and_blocks(n, sel, st.E, peak_set)
        cut_len = sum(st.E[e][2] for e in sep)
        tot = st.length()
        if cut_len <= P['cut_target'] * tot + 1e-9:
            return
        badj = {}
        for eid in bridges:
            u, v, L = st.E[eid]
            wt = L if eid in sep else 0.0
            badj.setdefault(block[u], []).append((block[v], wt))
            badj.setdefault(block[v], []).append((block[u], wt))
        root = block[0] if st.n_peaks else 0
        parent = {root: -1}; depth = {root: 0}; pref = {root: 0.0}
        stack = [root]
        while stack:
            b = stack.pop()
            for nb_, wt in badj.get(b, []):
                if nb_ not in parent:
                    parent[nb_] = b; depth[nb_] = depth[b] + 1
                    pref[nb_] = pref[b] + wt
                    stack.append(nb_)
        def path_gain(bu, bv):
            if bu not in parent or bv not in parent:
                return 0.0
            a, b = bu, bv
            while depth[a] > depth[b]:
                a = parent[a]
            while depth[b] > depth[a]:
                b = parent[b]
            while a != b:
                a = parent[a]; b = parent[b]
            return pref[bu] + pref[bv] - 2 * pref[a]
        best, best_ratio = None, 0.0
        # existing candidate edges
        for eid, (u, v, L) in enumerate(st.E):
            if eid in st.selected or block[u] == block[v]:
                continue
            g = path_gain(block[u], block[v])
            if L > 1e-9 and g > 0 and g / L > best_ratio:
                best_ratio, best = g / L, eid
        if best is None or best_ratio < 0.7:
            sel_nodes = sorted({st.E[e][0] for e in sel} | {st.E[e][1] for e in sel} | peak_set)
            tree = cKDTree(st.nodes[sel_nodes])
            for a, b in tree.query_pairs(16.0):
                u, v = sel_nodes[a], sel_nodes[b]
                if block[u] == block[v]:
                    continue
                g = path_gain(block[u], block[v])
                if g <= 0:
                    continue
                L = float(np.hypot(st.nodes[u, 0] - st.nodes[v, 0],
                                   st.nodes[u, 1] - st.nodes[v, 1]))
                if L > 1e-6 and g / L > best_ratio:
                    best_ratio, best = g / L, st.ensure_edge(u, v)
        if best is None:
            log("bridge elimination stuck")
            return
        st.add(best)


def detour_repair(st, log):
    P = st.P
    straight = np.hypot(st.peaks[:, None, 0] - st.peaks[None, :, 0],
                         st.peaks[:, None, 1] - st.peaks[None, :, 1])
    inv_s = np.where(straight > 1e-9, 1.0 / np.maximum(straight, 1e-9), 0.0)
    for _ in range(300):
        sel = list(st.selected)
        dist = peak_distances(st.n, sel, st.E, st.n_peaks)
        det = detour_of(dist, st.peaks)
        if det <= P['detour_target']:
            return det
        cand = [eid for eid in range(len(st.E)) if eid not in st.selected]
        if not cand:
            return det
        du = dist[:, [st.E[e][0] for e in cand]]
        dv = dist[:, [st.E[e][1] for e in cand]]
        LL = np.array([st.E[e][2] for e in cand])
        curd = dist[:, :st.n_peaks]
        best, best_ratio = None, 0.0
        for s0 in range(0, len(cand), 128):
            du_c, dv_c, L_c = du[:, s0:s0+128], dv[:, s0:s0+128], LL[s0:s0+128]
            alt = np.minimum(du_c[:, None, :] + L_c[None, None, :] + dv_c[None, :, :],
                             dv_c[:, None, :] + L_c[None, None, :] + du_c[None, :, :])
            gain = (np.maximum(curd[:, :, None] - alt, 0.0) * inv_s[:, :, None]).sum(axis=(0, 1)) / 2.0
            ratio = gain / L_c
            ci = int(np.argmax(ratio))
            if ratio[ci] > best_ratio:
                best_ratio, best = float(ratio[ci]), cand[s0 + ci]
        if best is None or best_ratio <= 0:
            return det
        st.add(best)
    return detour_of(peak_distances(st.n, list(st.selected), st.E, st.n_peaks), st.peaks)


def prune(st, log):
    P = st.P
    target_w = P['cov_target'] * st.total
    peak_set = set(range(st.n_peaks))
    w32 = st.w.astype(np.float32)
    for p in range(P['prune_passes']):
        sel0 = list(st.selected)
        sep0, _, _, _ = bridges_and_blocks(st.n, sel0, st.E, peak_set)
        sep_budget = max(0.85 * P['cut_target'] * st.length(),
                         sum(st.E[e][2] for e in sep0))
        det_budget = min(max(P['detour_target'],
                             detour_of(peak_distances(st.n, sel0, st.E, st.n_peaks), st.peaks)),
                         P['detour_target'] + 0.02)
        cover_f = st.cover.astype(np.float32)
        sole = st.cover_count == 1
        loss = (w32[sole] @ cover_f[sole]).astype(np.float64) if sole.any() else np.zeros(len(st.E))
        order = sorted(sel0, key=lambda e: -(st.E[e][2] / (loss[e] / st.total + 0.0004)))
        removed = 0
        for eid in order:
            if eid not in st.selected:
                continue
            exact_loss = float(st.w[st.cover[:, eid] & (st.cover_count == 1)].sum())
            if st.covered_w - exact_loss < target_w:
                continue
            trial = [e for e in st.selected if e != eid]
            sep, _, _, comp = bridges_and_blocks(st.n, trial, st.E, peak_set)
            if any(comp[st.E[e][0]] != comp[0] for e in trial):
                continue
            if sum(st.E[e][2] for e in sep) > sep_budget + 1e-9:
                continue
            if detour_of(peak_distances(st.n, trial, st.E, st.n_peaks), st.peaks) > det_budget + 1e-12:
                continue
            st.remove(eid)
            removed += 1
        m = st.metrics()
        log(f"prune {p}: removed={removed} len={m['length']:.1f} cov={m['cov']:.4f} "
            f"det={m['detour']:.4f} cut={m['cut']:.4f}")
        if removed == 0:
            break



def _restore(st, snap):
    st.selected = set(snap)
    if snap:
        st.cover_count = st.cover[:, sorted(snap)].sum(1).astype(np.int32)
    else:
        st.cover_count = np.zeros(len(st.people), np.int32)
    st.covered_w = float(st.w[st.cover_count > 0].sum())


def swap_search(st, log, deadline):
    """Add-a-chord + restricted re-prune local search. Accepts only net
    length reductions that keep cov/detour/cut within the budgets the
    pre-swap network already satisfies (or the targets, if stricter
    network already beats them)."""
    P = st.P
    peak_set = set(range(st.n_peaks))
    target_w = P['cov_target'] * st.total
    m0 = st.metrics()
    det_budget = min(max(P['detour_target'], m0['detour']), P['detour_target'] + 0.02)
    sep0, _, _, _ = bridges_and_blocks(st.n, list(st.selected), st.E, peak_set)
    sep_budget = max(P['cut_target'] * m0['length'],
                     sum(st.E[e][2] for e in sep0))
    cut_cap = max(P['cut_target'], m0['cut']) + 0.002
    straight = np.hypot(st.peaks[:, None, 0] - st.peaks[None, :, 0],
                         st.peaks[:, None, 1] - st.peaks[None, :, 1])
    inv_s = np.where(straight > 1e-9, 1.0 / np.maximum(straight, 1e-9), 0.0)
    accepts = 0
    for rnd in range(16):
        if time.time() > deadline:
            log("swap: deadline"); break
        sel = list(st.selected)
        dist = peak_distances(st.n, sel, st.E, st.n_peaks)
        cand = [e for e in range(len(st.E))
                 if e not in st.selected and 1.0 <= st.E[e][2] <= 14.0]
        if not cand:
            break
        du = dist[:, [st.E[e][0] for e in cand]]
        dv = dist[:, [st.E[e][1] for e in cand]]
        LL = np.array([st.E[e][2] for e in cand])
        curd = dist[:, :st.n_peaks]
        det_gain = np.zeros(len(cand))
        for s0 in range(0, len(cand), 64):
            du_c, dv_c, L_c = du[:, s0:s0+64], dv[:, s0:s0+64], LL[s0:s0+64]
            alt = np.minimum(du_c[:, None, :] + L_c[None, None, :] + dv_c[None, :, :],
                             dv_c[:, None, :] + L_c[None, None, :] + du_c[None, :, :])
            det_gain[s0:s0+64] = (np.maximum(curd[:, :, None] - alt, 0.0)
                                  * inv_s[:, :, None]).sum(axis=(0, 1)) / 2.0
        uncovered = st.cover_count == 0
        if uncovered.any():
            cov_gain = (st.w[uncovered].astype(np.float32)
                        @ st.cover[uncovered][:, cand].astype(np.float32)) / st.total
        else:
            cov_gain = np.zeros(len(cand))
        # nearby selected length (redundancy the chord could replace)
        sel_mid = np.array([(st.nodes[st.E[e][0]] + st.nodes[st.E[e][1]]) / 2
                            for e in sel])
        sel_len = np.array([st.E[e][2] for e in sel])
        tree = cKDTree(sel_mid)
        cand_mid = np.array([(st.nodes[st.E[e][0]] + st.nodes[st.E[e][1]]) / 2
                             for e in cand])
        near_len = np.zeros(len(cand))
        for i, idxs in enumerate(tree.query_ball_point(cand_mid, LL / 2 + 3.0)):
            if idxs:
                near_len[i] = sel_len[idxs].sum()
        potential = (det_gain * 30.0 + cov_gain * 8.0
                     + np.maximum(near_len - LL, 0.0) * 0.02) / LL
        order = np.argsort(-potential)[:24]
        improved = False
        for ci in order:
            if time.time() > deadline:
                break
            eid = cand[int(ci)]
            if eid in st.selected:
                continue
            snap = set(st.selected)
            before = st.length()
            st.add(eid)
            mid = cand_mid[int(ci)]
            rad = st.E[eid][2] / 2 + 5.0
            allowed = [e for e in list(st.selected) if e != eid
                       and np.hypot(*(((st.nodes[st.E[e][0]]
                                        + st.nodes[st.E[e][1]]) / 2) - mid)) <= rad]
            loss = {}
            for e in allowed:
                loss[e] = float(st.w[st.cover[:, e]
                                     & (st.cover_count == 1)].sum()) / st.total
            allowed.sort(key=lambda e: -(st.E[e][2] / (loss[e] + 0.0004)))
            for e in allowed:
                if e not in st.selected:
                    continue
                exact_loss = float(st.w[st.cover[:, e]
                                        & (st.cover_count == 1)].sum())
                if st.covered_w - exact_loss < target_w:
                    continue
                trial = [x for x in st.selected if x != e]
                sep, _, _, comp = bridges_and_blocks(st.n, trial, st.E, peak_set)
                if any(comp[st.E[x][0]] != comp[0] for x in trial):
                    continue
                if sum(st.E[x][2] for x in sep) > sep_budget + 1e-9:
                    continue
                if detour_of(peak_distances(st.n, trial, st.E, st.n_peaks),
                             st.peaks) > det_budget + 1e-12:
                    continue
                st.remove(e)
            m = st.metrics()
            if (st.length() < before - 0.3 and st.covered_w >= target_w
                    and m['detour'] <= det_budget + 1e-12
                    and m['cut'] <= cut_cap):
                accepts += 1
                improved = True
                log(f"swap accept {accepts}: len {before:.1f}->{st.length():.1f} "
                    f"cov={m['cov']:.4f} det={m['detour']:.4f} cut={m['cut']:.4f}")
                break
            _restore(st, snap)
        if not improved:
            break
    log(f"swap done accepts={accepts} len={st.length():.1f}")
    return accepts


def planarize(st):
    """Add intersection nodes where selected edges cross; return new State
    with same selected geometry split at crossings, plus kNN candidates."""
    sel = sorted(st.selected)
    segs = [(st.nodes[st.E[e][0]], st.nodes[st.E[e][1]]) for e in sel]
    # find crossings
    splits = {i: [] for i in range(len(sel))}  # seg idx -> list of (t, point)
    for i in range(len(sel)):
        a, b = segs[i]
        ab = b - a
        for j in range(i + 1, len(sel)):
            c, d = segs[j]
            # shared endpoint?
            if (np.allclose(a, c) or np.allclose(a, d) or
                    np.allclose(b, c) or np.allclose(b, d)):
                continue
            cd = d - c
            denom = ab[0] * cd[1] - ab[1] * cd[0]
            if abs(denom) < 1e-12:
                continue
            ac = c - a
            t = (ac[0] * cd[1] - ac[1] * cd[0]) / denom
            s = (ac[0] * ab[1] - ac[1] * ab[0]) / denom
            if 1e-9 < t < 1 - 1e-9 and 1e-9 < s < 1 - 1e-9:
                pt = a + t * ab
                splits[i].append((t, pt))
                splits[j].append((s, pt))
    # build new node list: peaks first (same coords), then segment endpoints
    # and crossing points, deduped by rounding
    node_map = {}
    nodes = []
    def node_id(pt, force_new=False):
        key = (round(float(pt[0]), 6), round(float(pt[1]), 6))
        if key in node_map and not force_new:
            return node_map[key]
        nid = len(nodes)
        nodes.append([float(pt[0]), float(pt[1])])
        node_map[key] = nid
        return nid
    peak_ids = [node_id(st.peaks[i]) for i in range(st.n_peaks)]
    # peaks must be first n_peaks nodes for State conventions: rebuild
    nodes = [[float(p[0]), float(p[1])] for p in st.peaks]
    node_map = {(round(float(p[0]), 6), round(float(p[1]), 6)): i
                for i, p in enumerate(st.peaks)}
    new = State(st.people, st.peaks, nodes, st.P)
    # we will append nodes as needed; State.nodes must grow: hack via list
    node_list = [list(p) for p in nodes]
    def nid_of(pt):
        key = (round(float(pt[0]), 6), round(float(pt[1]), 6))
        if key in node_map:
            return node_map[key]
        nid = len(node_list)
        node_list.append([float(pt[0]), float(pt[1])])
        node_map[key] = nid
        return nid
    pending = []  # (u,v) selected sub-edges, node ids into node_list
    for i, eid in enumerate(sel):
        u0, v0, _ = st.E[eid]
        pts = [(0.0, st.nodes[u0])] + sorted(splits[i]) + [(1.0, st.nodes[v0])]
        ids = []
        for t, pt in pts:
            if t == 0.0 and u0 < st.n_peaks:
                ids.append(u0)
            elif t == 1.0 and v0 < st.n_peaks:
                ids.append(v0)
            else:
                ids.append(nid_of(pt))
        for a, b in zip(ids, ids[1:]):
            if a != b:
                pending.append((a, b))
    new.nodes = np.array(node_list, float)
    for a, b in pending:
        new.add(new.ensure_edge(a, b))
    return new


def add_knn_candidates(st, k=10, max_dist=9.0):
    tree = cKDTree(st.nodes)
    kk = min(k + 1, st.n)
    dists, idx = tree.query(st.nodes, k=kk)
    for i in range(st.n):
        for d, j in zip(np.atleast_1d(dists[i]), np.atleast_1d(idx[i])):
            if j > i and d <= max_dist:
                st.ensure_edge(i, int(j))
    # peak-peak candidates
    for i in range(st.n_peaks):
        for j in range(i + 1, st.n_peaks):
            st.ensure_edge(i, j)


# ------------------------------------------------------------------ design
def design(people, peaks, P=None, log=print):
    t_start = time.time()
    P0 = P
    P = dict(PARAMS, **(P or {}))
    people = np.asarray(people, float); peaks = np.asarray(peaks, float)
    w = people[:, 2]; total = w.sum()
    if P['cov_target'] is None:
        # share of pop in cells whose smoothed density (pop within 2 km)
        # exceeds 4000/km2; practice cities: real coverage tracks this
        # share closely, so target it + 10 points, clamped.
        tree = cKDTree(people[:, :2])
        idx = tree.query_ball_point(people[:, :2], 2.0)
        dens = np.array([w[i].sum() if i else 0.0 for i in idx]) / (math.pi * 4)
        share = float(w[dens > 4000].sum() / total)
        P['cov_target'] = float(min(0.805, max(0.58, share + 0.10)))
        log(f"adaptive cov_target={P['cov_target']:.3f} (dense share {share:.3f})")
    if P['detour_target'] is None:
        # real detour falls with log population in practice cities
        # (fit ~1.673-0.188*log10(pop_M), worst residual -0.07);
        # target = prediction - 0.12, clamped for safety at both ends
        P['detour_target'] = float(min(1.46, max(1.36,
            1.553 - 0.188 * math.log10(max(total, 1.0) / 1e6))))
        log(f"adaptive detour_target={P['detour_target']:.3f} pop={total:.0f}")
    if P.get('cut_adaptive', True) and 'cut_target' not in (P0 or {}):
        P['cut_target'] = 0.030 if total < 3.5e6 else (0.024 if total < 7e6 else 0.020)
        log(f"adaptive cut_target={P['cut_target']:.3f}")
    cands, centroid = candidate_segments(people, peaks, P)
    cover, peaks_near = cand_coverage(people, peaks, cands)
    clen = np.array([c['length'] for c in cands])
    log(f"candidates={len(cands)} kinds=" +
        str({k: sum(1 for c in cands if c['kind'] == k) for k in ('line', 'ring', 'peakpair')}))

    # greedy selection
    cover_f = cover.astype(np.float32)
    w32 = w.astype(np.float32)
    gains = (w32 @ cover_f).astype(np.float64)
    peak_gain = peaks_near.sum(1).astype(np.float64)  # peaks near, updated below
    peak_covered = np.zeros(len(peaks), bool)
    selected_c = []
    cover_count = np.zeros(len(people), np.int32)
    covered_w = 0.0
    target_w = P['cov_target'] * total
    denom = clen + P['greedy_len_bias']
    while covered_w < target_w:
        bonus = P['peak_bonus_frac'] * total * peak_gain
        score = (gains + bonus) / denom
        if selected_c:
            score[selected_c] = -1
        ci = int(np.argmax(score))
        if gains[ci] + bonus[ci] <= 0:
            break
        selected_c.append(ci)
        newly = cover[:, ci] & (cover_count == 0)
        cover_count += cover[:, ci]
        covered_w += float(w[newly].sum())
        if newly.any():
            gains -= (w32[newly] @ cover_f[newly]).astype(np.float64)
        gains[ci] = 0
        new_peaks = peaks_near[ci] & ~peak_covered
        if new_peaks.any():
            peak_covered |= peaks_near[ci]
            peak_gain = peaks_near[:, ~peak_covered].sum(1).astype(np.float64) \
                if (~peak_covered).any() else np.zeros(len(cands))
    log(f"greedy segments={len(selected_c)} len={clen[selected_c].sum():.1f} "
        f"cov={covered_w/total:.4f} peaks_near={peak_covered.sum()}/{len(peaks)}")

    # build graph nodes: peaks + chain nodes along selected segments
    nodes = [[float(p[0]), float(p[1])] for p in peaks]
    node_map = {(round(float(p[0]), 6), round(float(p[1]), 6)): i for i, p in enumerate(peaks)}
    def get_node(pt):
        key = (round(float(pt[0]), 6), round(float(pt[1]), 6))
        if key in node_map:
            return node_map[key]
        nid = len(nodes)
        nodes.append([float(pt[0]), float(pt[1])])
        node_map[key] = nid
        return nid
    seg_node_ids = []
    for ci in selected_c:
        pts = [np.asarray(p, float) for p in cands[ci]['pts']]
        ids = []
        for a, b in zip(pts, pts[1:]):
            L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            steps = max(1, int(math.ceil(L / P['split_len'])))
            for s in range(steps):
                pt = a + (b - a) * (s / steps)
                ids.append(get_node(pt))
        ids.append(get_node(pts[-1]))
        seg_node_ids.append(ids)
    st = State(people, peaks, np.array(nodes, float), P)
    for ids in seg_node_ids:
        for a, b in zip(ids, ids[1:]):
            if a != b:
                st.add(st.ensure_edge(a, b))
    # peak connectors: only a single short one if a chain node is very near;
    # far peaks are connected via shared paths in connect_all
    chain_nodes = [i for i in range(st.n) if i >= len(peaks)]
    if chain_nodes:
        tree = cKDTree(st.nodes[chain_nodes])
        for p in range(len(peaks)):
            d, ii = tree.query(st.peaks[p], k=1)
            if 1e-6 < d <= 1.2:
                st.add(st.ensure_edge(p, chain_nodes[int(ii)]))
    add_knn_candidates(st)
    m = st.metrics(); log(f"built: len={m['length']:.1f} cov={m['cov']:.4f} det={m['detour']:.4f} cut={m['cut']:.4f} edges={m['edges']}")
    connect_all(st, log)
    m = st.metrics(); log(f"connected: len={m['length']:.1f} cov={m['cov']:.4f} det={m['detour']:.4f} cut={m['cut']:.4f}")
    eliminate_bridges(st, log)
    m = st.metrics(); log(f"bridges: len={m['length']:.1f} cov={m['cov']:.4f} det={m['detour']:.4f} cut={m['cut']:.4f}")
    detour_repair(st, log)
    m = st.metrics(); log(f"detour: len={m['length']:.1f} cov={m['cov']:.4f} det={m['detour']:.4f} cut={m['cut']:.4f}")
    prune(st, log)
    # planarize crossings, then repair+prune again on planar graph
    st2 = planarize(st)
    add_knn_candidates(st2)
    m = st2.metrics(); log(f"planarized: len={m['length']:.1f} cov={m['cov']:.4f} det={m['detour']:.4f} cut={m['cut']:.4f} nodes={st2.n}")
    connect_all(st2, log)
    eliminate_bridges(st2, log)
    detour_repair(st2, log)
    prune(st2, log)
    swap_search(st2, log, t_start + P.get('swap_deadline_s', 300))
    if time.time() - t_start < 400:
        prune(st2, log)
    else:
        log("skip final prune (time)")
    st = st2
    # drop edges outside peak component
    _, _, _, comp = bridges_and_blocks(st.n, list(st.selected), st.E, set(range(st.n_peaks)))
    for eid in list(st.selected):
        if comp[st.E[eid][0]] != comp[0]:
            st.remove(eid)
    m = st.metrics()
    log(f"FINAL len={m['length']:.1f} cov={m['cov']:.4f} det={m['detour']:.4f} cut={m['cut']:.4f} edges={m['edges']}")
    # output, dropping unused nodes
    sel = sorted(st.selected)
    used = sorted({st.E[e][0] for e in sel} | {st.E[e][1] for e in sel} | set(range(st.n_peaks)))
    remap = {old: i for i, old in enumerate(used)}
    # scorer requires every node inside the -30..30 box; candidate lines can
    # overshoot slightly, so clamp output coords (peaks are inside already)
    return dict(nodes=[[float(min(30.0, max(-30.0, st.nodes[i, 0]))),
                        float(min(30.0, max(-30.0, st.nodes[i, 1])))] for i in used],
                links=[[remap[st.E[e][0]], remap[st.E[e][1]]] for e in sel],
                peaks=[remap[i] for i in range(st.n_peaks)])


def main(argv):
    city = json.load(open(argv[1]))
    net = design(city['people'], city['peaks'])
    with open(argv[2], 'w') as f:
        json.dump(net, f)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
