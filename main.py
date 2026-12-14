"""Minimum vertex cover size for a batch of graphs (N <= 40).

Cover = N - (maximum independent set size), and a maximum independent
set of G is a maximum clique of the complement graph.  The clique search
is a bitmask Tomita/MCS branch-and-bound: candidates are a Python int
bitmask, each node greedily colours the candidates (colour classes are
bitmasks), and branches from the highest colour down, pruning whenever
depth + colour cannot beat the incumbent.

Two cheap adaptations, chosen by average degree, keep the colouring
bound strong across densities (measured on regular / sparse / dense /
tree / bipartite batches):
  * very sparse graphs: leaf/isolated reductions first (a leaf is in
    some maximum independent set, so take it and drop it with its
    neighbour), then search the remaining core;
  * sparse/medium graphs: relabel vertices by ascending degree so the
    greedy colouring picks high-complement-degree vertices first;
  * dense graphs: search as numbered (relabeling costs more than it
    saves when the complement is sparse).
The incumbent starts as a greedy independent set in ascending-degree
order.
"""

import os

BIT = [1 << i for i in range(40)]


def solve(n, adj):
    """Minimum vertex cover size of the graph with adjacency bitmasks adj."""
    total = n
    offset = 0  # independent-set vertices already taken by reductions
    deg = [a.bit_count() for a in adj]
    avg = sum(deg) / n

    if avg < 3.5:
        alive = (1 << n) - 1
        while alive:
            leaf = -1
            nb = 0
            mm = alive
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                mm ^= lsb
                if (adj[v] & alive).bit_count() <= 1:
                    leaf = v
                    nb = adj[v] & alive
                    break
            if leaf < 0:
                break
            offset += 1
            alive &= ~(nb | BIT[leaf])
        if not alive:
            return total - offset
        verts = []
        mm = alive
        while mm:
            lsb = mm & -mm
            verts.append(lsb.bit_length() - 1)
            mm ^= lsb
        pos = {v: i for i, v in enumerate(verts)}
        core = [0] * len(verts)
        for i, v in enumerate(verts):
            m = adj[v] & alive
            nm = 0
            while m:
                lsb = m & -m
                nm |= BIT[pos[lsb.bit_length() - 1]]
                m ^= lsb
            core[i] = nm
        adj = core
        n = len(verts)
        deg = [a.bit_count() for a in adj]
        avg = sum(deg) / n

    relabeled = False
    if avg <= 7:
        order = sorted(range(n), key=deg.__getitem__)
        pos = [0] * n
        for i, v in enumerate(order):
            pos[v] = i
        new_adj = [0] * n
        for i, v in enumerate(order):
            m = adj[v]
            nm = 0
            while m:
                lsb = m & -m
                nm |= BIT[pos[lsb.bit_length() - 1]]
                m ^= lsb
            new_adj[i] = nm
        adj = new_adj
        relabeled = True

    full = (1 << n) - 1
    cadj = [full ^ adj[v] ^ BIT[v] for v in range(n)]  # complement adjacency

    # Greedy independent-set incumbent, ascending degree.
    best = 0
    blocked = 0
    for v in range(n) if relabeled else sorted(range(n), key=deg.__getitem__):
        if not (blocked >> v) & 1:
            best += 1
            blocked |= adj[v] | BIT[v]

    ca = cadj

    def expand(cand, depth):
        nonlocal best
        # Greedy colouring of cand in the complement graph.
        classes = []
        append = classes.append
        m = cand
        while m:
            cls = 0
            avail = m
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                cls |= lsb
                m ^= lsb
                avail &= ~(lsb | ca[v])
            append(cls)
        for ci in range(len(classes) - 1, -1, -1):
            if depth + ci + 1 <= best:
                return
            cls = classes[ci]
            while cls:
                if depth + ci + 1 <= best:
                    return
                lsb = cls & -cls
                v = lsb.bit_length() - 1
                cls ^= lsb
                cand ^= lsb
                new = cand & ca[v]
                if new:
                    expand(new, depth + 1)
                elif depth + 1 > best:
                    best = depth + 1

    expand(full, 0)
    return total - offset - best


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(f for f in os.listdir(in_dir) if f.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))

    answers = []
    append = answers.append
    bit = BIT
    i = 1
    for _ in range(nums[0]):
        n, m = nums[i], nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[i], nums[i + 1]
            i += 2
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        append(str(solve(n, adj)))

    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
