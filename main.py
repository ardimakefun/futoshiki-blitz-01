"""Futoshiki solver: bitmask domains, queue propagation, hidden singles, MRV."""

import os, sys
sys.setrecursionlimit(10000)

# precomputed masks: BELOW[v] = bits for values < v (v is max bit index+1...)
# domain bit i (0-based) = value i+1. For inequality a<b:
# a must be < max(b): keep bits below highest bit of b
# b must be > min(a): keep bits above lowest bit of a
BELOW = [0]*9   # BELOW[k] = mask of bits < k
for k in range(9):
    BELOW[k] = (1 << k) - 1
ABOVE = [0]*9   # ABOVE[k] = mask of bits > k
for k in range(9):
    ABOVE[k] = 0xFF ^ ((1 << (k+1)) - 1)

_STRUCT = {}
for _n in range(4, 9):
    _peers = []
    for _r in range(_n):
        for _c in range(_n):
            _peers.append([_r*_n+cc for cc in range(_n) if cc != _c] + [rr*_n+_c for rr in range(_n) if rr != _r])
    _units = [[_r*_n+c for c in range(_n)] for _r in range(_n)] + [[r*_n+_c for r in range(_n)] for _c in range(_n)]
    _STRUCT[_n] = (_peers, _units)

def solve_one(n, grid, ineq):
    m = n*n
    full = (1 << n) - 1
    dom = [full]*m
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v-1)
    peers, units = _STRUCT[n]
    # inequality adjacency: for cell, list of (other, is_smaller)
    ineq_adj = [[] for _ in range(m)]
    for a, b in ineq:  # a < b
        ineq_adj[a].append((b, True))
        ineq_adj[b].append((a, False))

    def propagate(dom, queue):
        # queue: list of cells whose domain shrank (initially all singletons + ineq cells)
        inq = bytearray(m)
        q = []
        for cell in queue:
            if not inq[cell]:
                inq[cell] = 1; q.append(cell)
        head = 0
        while head < len(q):
            cell = q[head]; head += 1; inq[cell] = False
            d = dom[cell]
            if d == 0:
                return False
            if d & (d-1) == 0:  # singleton: remove from peers
                nd_mask = ~d
                for p in peers[cell]:
                    pd = dom[p]
                    if pd & d:
                        nd = pd & nd_mask
                        if nd == 0:
                            return False
                        dom[p] = nd
                        if not inq[p]:
                            inq[p] = 1; q.append(p)
            for other, is_smaller in ineq_adj[cell]:
                od = dom[other]
                if is_smaller:
                    # cell < other: other > min(cell)
                    low = (d & -d).bit_length() - 1
                    nd = od & ABOVE[low]
                else:
                    # other < cell: other < max(cell)
                    high = d.bit_length() - 1
                    nd = od & BELOW[high]
                if nd != od:
                    if nd == 0:
                        return False
                    dom[other] = nd
                    if not inq[other]:
                        inq[other] = 1; q.append(other)
        return True

    def hidden_singles(dom):
        # returns list of cells assigned, or None on contradiction
        changed = []
        for unit in units:
            # count per value
            once = 0; twice = 0
            for cell in unit:
                d = dom[cell]
                twice |= once & d
                once |= d
            singles = once & ~twice
            if singles:
                for cell in unit:
                    d = dom[cell]
                    hit = d & singles
                    if hit:
                        if hit & (hit-1):
                            return None  # two hidden singles in one cell: contradiction
                        if d != hit:
                            dom[cell] = hit
                            changed.append(cell)
            # every value must appear somewhere
            if once != full:
                return None
        return changed

    def search(dom):
        # propagate + hidden singles to fixpoint
        while True:
            hs = hidden_singles(dom)
            if hs is None:
                return None
            if not hs:
                break
            if not propagate(dom, hs):
                return None
        # MRV
        best = -1; best_cnt = 99
        for i, d in enumerate(dom):
            cnt = d.bit_count()
            if 1 < cnt < best_cnt:
                best_cnt = cnt; best = i
                if cnt == 2:
                    break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d; d ^= bit
            nd = dom[:]
            nd[best] = bit
            if propagate(nd, [best]):
                res = search(nd)
                if res is not None:
                    return res
        return None

    if not propagate(dom, list(range(m))):
        return None
    res = search(dom)
    if res is None:
        return None
    return [d.bit_length() for d in res]  # singleton bit i -> value i+1 = bit_length

def main():
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outp = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = os.listdir(inp)[0]
    data = open(os.path.join(inp, name), 'rb').read()
    nums = list(map(int, data.split()))
    it = iter(nums)
    t = next(it)
    out_lines = []
    for _ in range(t):
        n = next(it); k = next(it)
        grid = [next(it) for _ in range(n*n)]
        ineq = []
        for _ in range(k):
            r1 = next(it); c1 = next(it); r2 = next(it); c2 = next(it)
            ineq.append((r1*n+c1, r2*n+c2))
        sol = solve_one(n, grid, ineq)
        for r in range(n):
            out_lines.append(' '.join(str(sol[r*n+c]) for c in range(n)))
    os.makedirs(outp, exist_ok=True)
    with open(os.path.join(outp, name[:-3] + '.out' if name.endswith('.in') else name + '.out'), 'w') as f:
        f.write('\n'.join(out_lines) + '\n')

if __name__ == '__main__':
    main()
