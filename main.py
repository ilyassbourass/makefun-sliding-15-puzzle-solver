import base64
import heapq
import os
import zlib

# Exact optimal solver for the 4x4 sliding puzzle.
# Heuristic: disjoint (additive) pattern databases for the tile groups
#   (1,2,3,4,8) (5,6,7,9,10) (11,12,13,14,15), blank included in each table.
# For a group, the table value is the fewest moves of that group's tiles
# needed to bring them home in the abstraction where other tiles are
# indistinguishable fillers and moving the blank through a filler is free.
# That value is admissible for the group, so the sum over disjoint groups
# is admissible for the whole board (each real move moves one tile, hence
# is counted in at most one group).  Writing a value as MD_group + 2*extra,
# only "extra" (halved) is stored; the Manhattan part is maintained exactly.
# The same three tables also give a second admissible bound: transposing
# the board across its main diagonal (which fixes the solved board and the
# blank's home corner) relabels tiles and cells bijectively, so applying
# the same pattern-database sum to the transposed board is a bound for the
# original board too.  Search uses the maximum of the two bounds.
# Search: A* popping smallest g+h (ties: larger g, then board).  The
# heuristic is consistent, so the first time the goal board is popped its
# g is optimal: the search ends only after every board with a smaller
# bound was opened.

GROUPS = ((1, 2, 3, 4, 8), (5, 6, 7, 9, 10), (11, 12, 13, 14, 15))
PACKED_LEN = 2882880  # entries per table (5765760) packed two per byte
OFFS = (0, PACKED_LEN, 2 * PACKED_LEN)
SH4 = tuple(4 * _c for _c in range(16))
GOAL_INT = 0
for _c in range(15):
    GOAL_INT |= (_c + 1) << (4 * _c)

NEIGH = []
for _c in range(16):
    _r, _col = divmod(_c, 4)
    _nb = []
    if _r > 0:
        _nb.append(_c - 4)
    if _r < 3:
        _nb.append(_c + 4)
    if _col > 0:
        _nb.append(_c - 1)
    if _col < 3:
        _nb.append(_c + 1)
    NEIGH.append(tuple(_nb))
NEIGH = tuple(NEIGH)

# Transposed cell index: cell (r,c) -> (c,r).  TAU[t] is the tile whose
# home cell is the transpose of t's home cell.
TCELL = tuple((_c % 4) * 4 + (_c // 4) for _c in range(16))
TAU = [0] * 16
for _t in range(1, 16):
    TAU[_t] = TCELL[_t - 1] + 1
TAU = tuple(TAU)

# Per tile: group, nibble shift inside its group key, packed-key shifts for
# the plain and the transposed keys, extras-code shifts, Manhattan rows.
GX = [0] * 16
SH = [0] * 16
MDIST = [None] * 16
for _gi, _tiles in enumerate(GROUPS):
    for _idx, _t in enumerate(_tiles):
        GX[_t] = _gi
        SH[_t] = 4 * (5 - _idx)
        _gr, _gc = divmod(_t - 1, 4)
        MDIST[_t] = tuple(
            abs(_cell // 4 - _gr) + abs(_cell % 4 - _gc) for _cell in range(16)
        )
MDIST[0] = (0,) * 16
TK1S = [0] * 16
TK2S = [0] * 16
GOFF1 = [0] * 16
GOFF2 = [0] * 16
ESH1 = [0] * 16
ESH2 = [0] * 16
for _t in range(1, 16):
    _s = TAU[_t]
    TK1S[_t] = GX[_t] * 24 + SH[_t]
    TK2S[_t] = GX[_s] * 24 + SH[_s]
    GOFF1[_t] = GX[_t] * 24
    GOFF2[_t] = GX[_s] * 24
    ESH1[_t] = GX[_t] * 4
    ESH2[_t] = 12 + GX[_s] * 4
GX = tuple(GX)
SH = tuple(SH)
MDIST = tuple(MDIST)
TK1S = tuple(TK1S)
TK2S = tuple(TK2S)
GOFF1 = tuple(GOFF1)
GOFF2 = tuple(GOFF2)
ESH1 = tuple(ESH1)
ESH2 = tuple(ESH2)
OFF1 = tuple(OFFS[GX[_t]] for _t in range(16))
OFF2 = tuple(OFFS[GX[TAU[_t]]] for _t in range(16))

# Offset in the packed table of the first entry for each valid triple of
# the first three picks (a,b,c), in lexicographic order; blocks of 1716
# entries (completions of the remaining three picks) follow that order.
PREF_OFF = [0] * 4096
_ord = 0
for _code in range(4096):
    _a = _code >> 8
    _b = (_code >> 4) & 15
    _c = _code & 15
    if _a != _b and _a != _c and _b != _c:
        PREF_OFF[_code] = _ord * 1716
        _ord += 1
PREF_OFF = tuple(PREF_OFF)


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        return zlib.decompress(base64.b64decode(fh.read()))


def solve(board, packed):
    # board: bytes of length 16.  Board state in the search is the same
    # tiles packed as one nibble per cell into an int.
    board_int = 0
    pos = [0] * 16
    for cell, t in enumerate(board):
        pos[t] = cell
        board_int |= t << (4 * cell)
    if board_int == GOAL_INT:
        return 0
    blank = pos[0]
    md = 0
    tk_all = 0
    tk2_all = 0
    for t in range(1, 16):
        md += MDIST[t][pos[t]]
        tk_all |= pos[t] << TK1S[t]
        tk2_all |= TCELL[pos[t]] << TK2S[t]

    def extra_of(gx, tkx, bl):
        a = (tkx >> 20) & 15
        b = (tkx >> 16) & 15
        c = (tkx >> 12) & 15
        d = (tkx >> 8) & 15
        e = (tkx >> 4) & 15
        r = PREF_OFF[(a << 8) | (b << 4) | c] + (
            (d - (a < d) - (b < d) - (c < d)) * 132
            + (e - (a < e) - (b < e) - (c < e) - (d < e)) * 11
            + (bl - (a < bl) - (b < bl) - (c < bl) - (d < bl) - (e < bl))
        )
        by = packed[OFFS[gx] + (r >> 1)]
        return (by >> 4) if (r & 1) == 0 else (by & 15)

    sum1 = 0
    sum2 = 0
    ecodes = 0
    for gx in range(3):
        e1 = extra_of(gx, (tk_all >> (gx * 24)) & 16777200, blank)
        e2 = extra_of(gx, (tk2_all >> (gx * 24)) & 16777200, TCELL[blank])
        sum1 += e1
        sum2 += e2
        ecodes |= e1 << (gx * 4)
        ecodes |= e2 << (12 + gx * 4)
    h = md + ((sum1 if sum1 >= sum2 else sum2) << 1)

    best = {board_int: 0}
    cache = {}
    # heap item: (priority, board_int, state_code, aux, tk_all, tk2_all)
    #   priority   = ((g+h) << 7) - g   (smallest bound, then largest g)
    #   state_code = blank | (prev_blank+1) << 4 | g << 9
    #   aux        = md | sum1 << 8 | sum2 << 16 | ecodes << 24
    heap = [
        (
            (h << 7),
            board_int,
            blank | (0 << 4),
            md | (sum1 << 8) | (sum2 << 16) | (ecodes << 24),
            tk_all,
            tk2_all,
        )
    ]
    heappop = heapq.heappop
    heappush = heapq.heappush
    neigh = NEIGH
    gx_of = GX
    tk1s = TK1S
    tk2s = TK2S
    goff1 = GOFF1
    goff2 = GOFF2
    esh1 = ESH1
    esh2 = ESH2
    mdist = MDIST
    tcell = TCELL
    off1 = OFF1
    off2 = OFF2
    sh4 = SH4
    pref = PREF_OFF
    tau = TAU
    while heap:
        _pri, board_int, state_code, aux, tk_all, tk2_all = heappop(heap)
        g = state_code >> 9
        if best.get(board_int) != g:
            continue
        if board_int == GOAL_INT:
            return g
        blank = state_code & 15
        prev = ((state_code >> 4) & 31) - 1
        md = aux & 255
        sum1 = (aux >> 8) & 255
        sum2 = (aux >> 16) & 255
        ecodes = aux >> 24
        ng = g + 1
        tbl = tcell[blank]
        bshift = sh4[blank]
        for nb in neigh[blank]:
            if nb == prev:
                continue
            nshift = sh4[nb]
            tile = (board_int >> nshift) & 15
            nb_board = (board_int & ~(15 << nshift)) | (tile << bshift)
            old = best.get(nb_board)
            if old is not None and old <= ng:
                continue
            # --- plain bound: only the moved tile's group changes ---
            s1 = tk1s[tile]
            tk1_new = (tk_all & ~(15 << s1)) | (blank << s1)
            tkx = (tk1_new >> goff1[tile]) & 16777200
            ck = (gx_of[tile] << 24) | tkx | nb
            e1_new = cache.get(ck)
            if e1_new is None:
                a = (tkx >> 20) & 15
                b = (tkx >> 16) & 15
                c = (tkx >> 12) & 15
                d = (tkx >> 8) & 15
                e = (tkx >> 4) & 15
                r = pref[tkx >> 12] + (
                    (d - (a < d) - (b < d) - (c < d)) * 132
                    + (e - (a < e) - (b < e) - (c < e) - (d < e)) * 11
                    + (nb - (a < nb) - (b < nb) - (c < nb) - (d < nb) - (e < nb))
                )
                by = packed[off1[tile] + (r >> 1)]
                e1_new = (by >> 4) if (r & 1) == 0 else (by & 15)
                cache[ck] = e1_new
            # --- transposed bound: same tables, transposed picks ---
            s2 = tk2s[tile]
            tk2_new = (tk2_all & ~(15 << s2)) | (tbl << s2)
            tkx = (tk2_new >> goff2[tile]) & 16777200
            bl2 = tcell[nb]
            gx2 = gx_of[tau[tile]]
            ck = (gx2 << 24) | tkx | bl2
            e2_new = cache.get(ck)
            if e2_new is None:
                a = (tkx >> 20) & 15
                b = (tkx >> 16) & 15
                c = (tkx >> 12) & 15
                d = (tkx >> 8) & 15
                e = (tkx >> 4) & 15
                r = pref[tkx >> 12] + (
                    (d - (a < d) - (b < d) - (c < d)) * 132
                    + (e - (a < e) - (b < e) - (c < e) - (d < e)) * 11
                    + (bl2 - (a < bl2) - (b < bl2) - (c < bl2) - (d < bl2) - (e < bl2))
                )
                by = packed[off2[tile] + (r >> 1)]
                e2_new = (by >> 4) if (r & 1) == 0 else (by & 15)
                cache[ck] = e2_new
            # --- combine ---
            es1 = esh1[tile]
            es2 = esh2[tile]
            sum1_new = sum1 - ((ecodes >> es1) & 15) + e1_new
            sum2_new = sum2 - ((ecodes >> es2) & 15) + e2_new
            md_new = md + mdist[tile][blank] - mdist[tile][nb]
            se = sum1_new if sum1_new >= sum2_new else sum2_new
            h_new = md_new + (se << 1)
            best[nb_board] = ng
            ecodes_new = (
                (ecodes & ~(15 << es1) & ~(15 << es2))
                | (e1_new << es1)
                | (e2_new << es2)
            )
            heappush(
                heap,
                (
                    (((ng + h_new) << 7) - ng),
                    nb_board,
                    nb | ((blank + 1) << 4) | (ng << 9),
                    md_new
                    | (sum1_new << 8)
                    | (sum2_new << 16)
                    | (ecodes_new << 24),
                    tk1_new,
                    tk2_new,
                ),
            )
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    files = [n for n in os.listdir(in_dir) if os.path.isfile(os.path.join(in_dir, n))]
    files = sorted(files)
    name = files[0]
    stem = name[: name.rindex(".")] if "." in name else name
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    packed = load_tables()
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(bytes(nums[i : i + 16]), packed)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(answers))
        if answers:
            fh.write("\n")


if __name__ == "__main__":
    main()
