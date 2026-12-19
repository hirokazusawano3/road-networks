"""32 Road Networks: multi-source Dijkstra, built for speed.

Each run handles one test file: /input/<id>.in holds T maps. A map is
'N M S', a line of S hub indices, then M directed edges 'u v w' with
non-negative w. For every map we print 'reachable_count distance_sum'
where distances are measured from the nearest hub.

Speed notes:
  * the whole file is tokenised in one map(int, data.split()) pass,
  * adjacency is stored as parallel flat lists (head offsets plus
    to/weight arrays) so Dijkstra touches plain lists, never objects,
  * one heapq run per map, seeded with every hub at distance 0.
Zero-weight roads are fine: Dijkstra only needs w >= 0.
"""

import heapq
import os
import sys


def solve(data):
    # One tokenisation pass into a list, then walk it by index: indexing
    # a list beats pulling an iterator for the ~800k tokens of a full
    # 32-map file, and the distances stay in ints (INF is a big int, not
    # a float) so heap comparisons never leave integer arithmetic.
    vals = list(map(int, data.split()))
    pos = 0
    t = vals[pos] if vals else 0
    pos += 1
    out_lines = []
    inf = 1 << 62
    for _ in range(t):
        n = vals[pos]; m = vals[pos + 1]; s = vals[pos + 2]
        pos += 3
        hubs = vals[pos:pos + s]
        pos += s
        # Flat CSR-style adjacency: one degree pass over the edge tokens,
        # one scatter pass, then Dijkstra walks plain lists — at 25,000
        # roads a map this beat per-node tuple lists by a clear margin.
        deg = [0] * n
        base = pos
        for i in range(m):
            deg[vals[base + 3 * i]] += 1
        start = [0] * (n + 1)
        for i in range(n):
            start[i + 1] = start[i] + deg[i]
        cursor = start[:-1]
        to_arr = [0] * m
        w_arr = [0] * m
        for i in range(m):
            u = vals[base]; v = vals[base + 1]; w = vals[base + 2]
            base += 3
            j = cursor[u]
            to_arr[j] = v
            w_arr[j] = w
            cursor[u] = j + 1
        pos = base
        dist = [inf] * n
        heap = []
        for h in hubs:
            if dist[h] != 0:
                dist[h] = 0
                heap.append((0, h))
        heapq.heapify(heap)
        push = heapq.heappush
        pop = heapq.heappop
        while heap:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            for j in range(start[u], start[u + 1]):
                nd = d + w_arr[j]
                v = to_arr[j]
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))
        count = 0
        total = 0
        for d in dist:
            if d != inf:
                count += 1
                total += d
        out_lines.append(f"{count} {total}")
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                result = solve(fh.read())
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
