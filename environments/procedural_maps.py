"""Deterministic pure-Python procedural UDMF DOOM map generator (Categories A-E).

Generates valid ZDoom-namespace UDMF PWADs directly via `doom_env.wad.write_wad`
without external binaries or copyrighted assets (uses standard Freedoom2
textures/flats bundled with ViZDoom).

All generated maps are checked by grid-level reachability during generation so
every keycard and exit is guaranteed reachable and every level is solvable.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from doom_env.wad import Lump, write_wad

# Valid DoomEdNums supported by doom_env.sensors and freedoom2.wad
THING_TYPES: dict[str, int] = {
    "P": 1,     # Player 1 start
    "z": 3004,  # Zombieman (enemy_hitscan)
    "s": 9,     # ShotgunGuy (enemy_hitscan)
    "i": 3001,  # Imp (enemy_projectile)
    "d": 3002,  # Demon (enemy_melee)
    "c": 3005,  # Cacodemon (enemy_projectile)
    "h": 2011,  # Stimpack (health)
    "H": 2012,  # Medikit (health)
    "a": 2018,  # GreenArmor (armor)
    "w": 2001,  # Shotgun (weapon)
    "g": 2002,  # Chaingun (weapon)
    "m": 2007,  # Clip (ammo)
    "M": 2008,  # Shells (ammo)
    "k": 2035,  # ExplosiveBarrel (barrel)
    "r": 13,    # RedCard (key)
    "b": 5,     # BlueCard (key)
    "y": 6,     # YellowCard (key)
}

DOOR_LOCK_ARGS: dict[str, tuple[int, int, str]] = {
    "D": (12, 0, "BIGDOOR2"),      # Unlocked push door (Door_Raise)
    "R": (13, 129, "DOORRED"),     # Red keycard/skull locked door
    "B": (13, 130, "DOORBLU"),     # Blue keycard/skull locked door
    "Y": (13, 131, "DOORYEL"),     # Yellow keycard/skull locked door
}

THEMES = [
    {"wall": "STARTAN2", "floor": "FLOOR0_1", "ceil": "CEIL1_1", "light": 192},
    {"wall": "STONE2", "floor": "FLOOR4_8", "ceil": "CEIL1_1", "light": 184},
    {"wall": "BROWN1", "floor": "FLAT5_4", "ceil": "CEIL1_1", "light": 176},
    {"wall": "METAL", "floor": "RROCK14", "ceil": "CEIL1_1", "light": 192},
]


@dataclass(frozen=True)
class ProceduralMapSpec:
    category: str
    seed: int
    difficulty: int
    split: str
    cell_size: int
    grid: list[str]
    player_angle: int = 0
    theme_idx: int = 0
    metadata: dict | None = None


def compile_grid_to_udmf(
    grid: list[str],
    *,
    cell_size: int = 96,
    player_angle: int = 0,
    theme_idx: int = 0,
) -> str:
    """Compile a 2D ASCII map grid into a valid ZDoom UDMF TEXTMAP string.

    Grid symbols:
      `#` : solid wall
      `.` : open floor
      `D` : unlocked push door (special=12)
      `R`, `B`, `Y` : locked door requiring Red/Blue/Yellow key (special=13)
      `E` : walk-over exit sector (special=243)
      Thing chars (`P`, `z`, `s`, `i`, `d`, `c`, `h`, `H`, `a`, `w`, `g`, `m`, `M`, `k`, `r`, `b`, `y`)
      represent open floor with that thing placed at cell center.
    """
    rows = len(grid)
    cols = max(len(r) for r in grid)
    norm = [r.ljust(cols, "#") for r in grid]
    theme = THEMES[theme_idx % len(THEMES)]

    # Assign sector IDs:
    # - Connected open floor cells belong to contiguous room/region sectors (keeps sector count tiny).
    # - Each door ('D','R','B','Y') and exit ('E') cell gets its own sector.
    sector_of = [[-1] * cols for _ in range(rows)]
    sectors: list[dict] = []

    def is_open_floor(ch: str) -> bool:
        return ch != "#" and ch not in DOOR_LOCK_ARGS and ch != "E"

    for r in range(rows):
        for c in range(cols):
            ch = norm[r][c]
            if ch == "#" or sector_of[r][c] != -1:
                continue
            if ch in DOOR_LOCK_ARGS:
                sid = len(sectors)
                sectors.append(
                    {
                        "texturefloor": "FLAT5_4",
                        "textureceiling": theme["ceil"],
                        "heightfloor": 0,
                        "heightceiling": 0,
                        "lightlevel": theme["light"],
                        "kind": ch,
                    }
                )
                sector_of[r][c] = sid
            elif ch == "E":
                sid = len(sectors)
                sectors.append(
                    {
                        "texturefloor": "GATE3",
                        "textureceiling": theme["ceil"],
                        "heightfloor": 0,
                        "heightceiling": 128,
                        "lightlevel": 208,
                        "kind": "E",
                    }
                )
                sector_of[r][c] = sid
            else:
                # Flood fill connected open floor cells into one sector
                sid = len(sectors)
                sectors.append(
                    {
                        "texturefloor": theme["floor"],
                        "textureceiling": theme["ceil"],
                        "heightfloor": 0,
                        "heightceiling": 128,
                        "lightlevel": theme["light"],
                        "kind": "floor",
                    }
                )
                q = deque([(r, c)])
                sector_of[r][c] = sid
                while q:
                    cr, cc = q.popleft()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and sector_of[nr][nc] == -1:
                            if is_open_floor(norm[nr][nc]):
                                sector_of[nr][nc] = sid
                                q.append((nr, nc))

    # Vertex deduplicator (grid corner coordinates in Doom space: y increases north)
    verts: list[tuple[float, float]] = []
    vert_idx: dict[tuple[int, int], int] = {}

    def get_vert(gx: int, gy: int) -> int:
        key = (gx, gy)
        if key not in vert_idx:
            vert_idx[key] = len(verts)
            verts.append((float(gx * cell_size), float((rows - gy) * cell_size)))
        return vert_idx[key]

    sidedefs: list[str] = []
    linedefs: list[str] = []

    def add_side(sec: int, *, top: str = "-", mid: str = "-", bot: str = "-") -> int:
        idx = len(sidedefs)
        sidedefs.append(
            f'sidedef {{ sector = {sec}; texturetop = "{top}"; texturemiddle = "{mid}"; texturebottom = "{bot}"; }}'
        )
        return idx

    # Emit boundary edges between different sectors (or sector vs void '#').
    # In Doom coordinates (+x east, +y north), the RIGHT side of directed edge a->b
    # is the front side (`sidefront`).
    def emit_edge(v_start: int, v_end: int, s_right: int, s_left: int, k_right: str, k_left: str) -> None:
        if s_right == s_left:
            return
        if s_right == -1 and s_left == -1:
            return
        if s_left == -1:
            # Open sector s_right is on the RIGHT of v_start -> v_end
            tex = "DOORTRAK" if k_right in DOOR_LOCK_ARGS else theme["wall"]
            sf = add_side(s_right, mid=tex)
            linedefs.append(
                f"linedef {{ v1 = {v_start}; v2 = {v_end}; sidefront = {sf}; blocking = true; dontpegbottom = true; }}"
            )
        elif s_right == -1:
            # Open sector s_left is on the RIGHT of v_end -> v_start
            tex = "DOORTRAK" if k_left in DOOR_LOCK_ARGS else theme["wall"]
            sf = add_side(s_left, mid=tex)
            linedefs.append(
                f"linedef {{ v1 = {v_end}; v2 = {v_start}; sidefront = {sf}; blocking = true; dontpegbottom = true; }}"
            )
        else:
            # Two-sided boundary: keep `sidefront` on the RIGHT of a->b, and put Door/Exit on `sideback`
            if k_right in DOOR_LOCK_ARGS and k_left not in DOOR_LOCK_ARGS:
                front_s, back_s, door_k = s_left, s_right, k_right
                a, b = v_end, v_start
            elif k_left in DOOR_LOCK_ARGS:
                front_s, back_s, door_k = s_right, s_left, k_left
                a, b = v_start, v_end
            elif k_right == "E" and k_left != "E":
                front_s, back_s, door_k = s_left, s_right, "E"
                a, b = v_end, v_start
            elif k_left == "E":
                front_s, back_s, door_k = s_right, s_left, "E"
                a, b = v_start, v_end
            else:
                front_s, back_s, door_k = s_right, s_left, ""
                a, b = v_start, v_end

            if door_k in DOOR_LOCK_ARGS:
                special, lock_arg, dtex = DOOR_LOCK_ARGS[door_k]
                sf = add_side(front_s, top=dtex)
                sb = add_side(back_s)
                if special == 12:
                    linedefs.append(
                        f"linedef {{ v1 = {a}; v2 = {b}; sidefront = {sf}; sideback = {sb}; "
                        f"twosided = true; special = 12; arg0 = 0; arg1 = 16; arg2 = 150; "
                        f"playeruse = true; monsteruse = false; repeatspecial = true; }}"
                    )
                else:
                    linedefs.append(
                        f"linedef {{ v1 = {a}; v2 = {b}; sidefront = {sf}; sideback = {sb}; "
                        f"twosided = true; special = 13; arg0 = 0; arg1 = 16; arg2 = 0; arg3 = {lock_arg}; "
                        f"playeruse = true; monsteruse = false; repeatspecial = true; }}"
                    )
            elif door_k == "E":
                sf = add_side(front_s)
                sb = add_side(back_s)
                linedefs.append(
                    f"linedef {{ v1 = {a}; v2 = {b}; sidefront = {sf}; sideback = {sb}; "
                    f"twosided = true; special = 243; playercross = true; }}"
                )
            else:
                sf = add_side(front_s)
                sb = add_side(back_s)
                linedefs.append(
                    f"linedef {{ v1 = {a}; v2 = {b}; sidefront = {sf}; sideback = {sb}; twosided = true; }}"
                )

    def cell_sec_kind(rr: int, cc: int) -> tuple[int, str]:
        if 0 <= rr < rows and 0 <= cc < cols:
            sid = sector_of[rr][cc]
            return sid, (sectors[sid]["kind"] if sid >= 0 else "#")
        return -1, "#"

    # Horizontal boundaries: v_west=(c,r) -> v_east=(c+1,r) points EAST; RIGHT is SOUTH (r), LEFT is NORTH (r-1)
    for r in range(rows + 1):
        for c in range(cols):
            s_up, k_up = cell_sec_kind(r - 1, c)
            s_dn, k_dn = cell_sec_kind(r, c)
            if s_up != s_dn:
                v_west = get_vert(c, r)
                v_east = get_vert(c + 1, r)
                emit_edge(v_west, v_east, s_dn, s_up, k_dn, k_up)

    # Vertical boundaries: v_north=(c,r) -> v_south=(c,r+1) points SOUTH; RIGHT is WEST (c-1), LEFT is EAST (c)
    for r in range(rows):
        for c in range(cols + 1):
            s_lt, k_lt = cell_sec_kind(r, c - 1)
            s_rt, k_rt = cell_sec_kind(r, c)
            if s_lt != s_rt:
                v_north = get_vert(c, r)
                v_south = get_vert(c, r + 1)
                emit_edge(v_north, v_south, s_lt, s_rt, k_lt, k_rt)

    things: list[str] = []
    for r in range(rows):
        for c in range(cols):
            ch = norm[r][c]
            if ch in THING_TYPES:
                x = (c + 0.5) * cell_size
                y = (rows - r - 0.5) * cell_size
                ang = player_angle if ch == "P" else 180
                things.append(
                    f"thing {{ x = {x:.1f}; y = {y:.1f}; angle = {ang}; type = {THING_TYPES[ch]}; "
                    f"skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}"
                )

    lines = ['namespace = "zdoom";']
    lines.extend(f"vertex {{ x = {x:.1f}; y = {y:.1f}; }}" for x, y in verts)
    for sec in sectors:
        lines.append(
            f'sector {{ texturefloor = "{sec["texturefloor"]}"; textureceiling = "{sec["textureceiling"]}"; '
            f'heightfloor = {sec["heightfloor"]}; heightceiling = {sec["heightceiling"]}; lightlevel = {sec["lightlevel"]}; }}'
        )
    lines.extend(sidedefs)
    lines.extend(linedefs)
    lines.extend(things)
    return "\n".join(lines) + "\n"


def write_grid_wad(
    output_path: str | Path,
    grid: list[str],
    *,
    cell_size: int = 96,
    player_angle: int = 0,
    theme_idx: int = 0,
    map_name: str = "MAP01",
) -> Path:
    """Compile an ASCII grid and write a PWAD file."""
    textmap = compile_grid_to_udmf(
        grid, cell_size=cell_size, player_angle=player_angle, theme_idx=theme_idx
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_wad(
        out,
        [
            Lump(map_name.upper(), b""),
            Lump("TEXTMAP", textmap.encode("utf-8")),
            Lump("ENDMAP", b""),
        ],
    )
    return out


def verify_grid_solvable(grid: list[str]) -> bool:
    """BFS check during map generation to verify player can reach required keys and exit."""
    rows, cols = len(grid), len(grid[0])
    start = None
    exits = set()
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "P":
                start = (r, c)
            elif grid[r][c] == "E":
                exits.add((r, c))
    if start is None or not exits:
        return False

    key_map = {"r": "R", "b": "B", "y": "Y"}
    held: frozenset[str] = frozenset()
    visited = {(start[0], start[1], held)}
    q = deque([(start[0], start[1], held)])
    while q:
        r, c, keys = q.popleft()
        if (r, c) in exits:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            ch = grid[nr][nc]
            if ch == "#":
                continue
            if ch in ("R", "B", "Y") and ch not in keys:
                continue
            nkeys = keys | {key_map[ch]} if ch in key_map else keys
            state = (nr, nc, nkeys)
            if state not in visited:
                visited.add(state)
                q.append(state)
    return False


# ------------------------------------------------------------------ Category generators

def _make_blank(rows: int, cols: int) -> list[list[str]]:
    return [["#"] * cols for _ in range(rows)]


def _carve_rect(g: list[list[str]], r0: int, c0: int, r1: int, c1: int, ch: str = ".") -> None:
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            g[r][c] = ch


def _carve_corridor(g: list[list[str]], r0: int, c0: int, r1: int, c1: int, horizontal_first: bool = True) -> None:
    r, c = r0, c0
    g[r][c] = "."
    if horizontal_first:
        while c != c1:
            c += 1 if c1 > c else -1
            g[r][c] = "."
        while r != r1:
            r += 1 if r1 > r else -1
            g[r][c] = "."
    else:
        while r != r1:
            r += 1 if r1 > r else -1
            g[r][c] = "."
        while c != c1:
            c += 1 if c1 > c else -1
            g[r][c] = "."


def generate_combat_map(seed: int, difficulty: int, split: str) -> ProceduralMapSpec:
    rng = np.random.default_rng(seed)
    rows = int(rng.integers(9, 13))
    cols = int(rng.integers(11, 15))
    g = _make_blank(rows, cols)
    _carve_rect(g, 1, 1, rows - 2, cols - 2, ".")

    # Add tactical pillars for cover
    num_pillars = min(difficulty, int(rng.integers(1, 5)))
    for _ in range(num_pillars):
        pr = int(rng.integers(2, rows - 2))
        pc = int(rng.integers(3, cols - 3))
        g[pr][pc] = "#"

    # Place player on left side, exit on far right
    pr = int(rng.integers(2, rows - 2))
    er = int(rng.integers(2, rows - 2))
    g[pr][1] = "P"
    g[er][cols - 2] = "E"

    # Enemy roster scaled by difficulty
    pool = ["z"] * 3 + ["i"] * 2 + (["s", "d"] if difficulty >= 2 else []) + (["c"] if difficulty >= 4 else [])
    n_enemies = 2 + difficulty + int(rng.integers(0, 2))
    candidates = [
        (r, c)
        for r in range(1, rows - 1)
        for c in range(4, cols - 2)
        if g[r][c] == "."
    ]
    rng.shuffle(candidates)
    for r, c in candidates[:n_enemies]:
        g[r][c] = str(rng.choice(pool))

    # Supplies
    supply_candidates = [
        (r, c)
        for r in range(1, rows - 1)
        for c in range(2, cols - 2)
        if g[r][c] == "."
    ]
    rng.shuffle(supply_candidates)
    supplies = ["w", "M", "h"] + (["a", "H"] if difficulty >= 3 else ["m"])
    for ch, (r, c) in zip(supplies, supply_candidates):
        g[r][c] = ch

    grid = ["".join(row) for row in g]
    if not verify_grid_solvable(grid):
        # Clear blocking pillars if accidental blockage occurred
        g = _make_blank(rows, cols)
        _carve_rect(g, 1, 1, rows - 2, cols - 2, ".")
        g[pr][1] = "P"
        g[er][cols - 2] = "E"
        grid = ["".join(row) for row in g]

    return ProceduralMapSpec(
        category="combat",
        seed=seed,
        difficulty=difficulty,
        split=split,
        cell_size=int(rng.choice([96, 112, 128])),
        grid=grid,
        player_angle=0,
        theme_idx=int(seed % len(THEMES)),
        metadata={"n_enemies": n_enemies, "pillars": num_pillars},
    )


def generate_navigation_map(seed: int, difficulty: int, split: str) -> ProceduralMapSpec:
    rng = np.random.default_rng(seed)
    rows = 11 + 2 * min(difficulty, 3)
    cols = 13 + 2 * min(difficulty, 3)
    g = _make_blank(rows, cols)

    # Randomized DFS maze on odd coordinates
    sr, sc = 1, 1
    g[sr][sc] = "."
    stack = [(sr, sc)]
    farthest = (sr, sc, 0)
    while stack:
        r, c = stack[-1]
        dirs = [(0, 2), (2, 0), (0, -2), (-2, 0)]
        rng.shuffle(dirs)
        moved = False
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 1 <= nr < rows - 1 and 1 <= nc < cols - 1 and g[nr][nc] == "#":
                g[r + dr // 2][c + dc // 2] = "."
                g[nr][nc] = "."
                depth = len(stack)
                if depth > farthest[2]:
                    farthest = (nr, nc, depth)
                stack.append((nr, nc))
                moved = True
                break
        if not moved:
            stack.pop()

    # Add a few extra loops on lower difficulty so navigation has choices
    open_walls = [
        (r, c)
        for r in range(2, rows - 2)
        for c in range(2, cols - 2)
        if g[r][c] == "#" and ((g[r - 1][c] == "." and g[r + 1][c] == ".") or (g[r][c - 1] == "." and g[r][c + 1] == "."))
    ]
    rng.shuffle(open_walls)
    for r, c in open_walls[: max(1, 5 - difficulty)]:
        g[r][c] = "."

    g[sr][sc] = "P"
    er, ec, _ = farthest
    g[er][ec] = "E"

    # Place breadcrumb items and occasional guard on higher difficulty
    empties = [(r, c) for r in range(1, rows - 1) for c in range(1, cols - 1) if g[r][c] == "."]
    rng.shuffle(empties)
    for r, c in empties[:3]:
        g[r][c] = str(rng.choice(["h", "m", "a"]))
    if difficulty >= 3 and len(empties) > 5:
        for r, c in empties[3 : 3 + min(2, difficulty - 2)]:
            g[r][c] = "z"

    # Face player toward an open neighbor
    angle = 0 if g[sr][sc + 1] != "#" else 270
    grid = ["".join(row) for row in g]
    assert verify_grid_solvable(grid)
    return ProceduralMapSpec(
        category="navigation",
        seed=seed,
        difficulty=difficulty,
        split=split,
        cell_size=int(rng.choice([80, 96])),
        grid=grid,
        player_angle=angle,
        theme_idx=int(seed % len(THEMES)),
        metadata={"maze_rows": rows, "maze_cols": cols},
    )


def _build_multi_room_layout(
    rng: np.random.Generator,
    num_rooms: int,
    *,
    rows: int,
    cols: int,
) -> tuple[list[list[str]], list[tuple[int, int, int, int]]]:
    """Create non-overlapping rectangular rooms connected by corridors."""
    g = _make_blank(rows, cols)
    rooms: list[tuple[int, int, int, int]] = []
    attempts = 0
    while len(rooms) < num_rooms and attempts < 200:
        attempts += 1
        rh = int(rng.integers(3, 5))
        rw = int(rng.integers(3, 6))
        r0 = int(rng.integers(1, rows - rh - 1))
        c0 = int(rng.integers(1, cols - rw - 1))
        r1, c1 = r0 + rh - 1, c0 + rw - 1
        # Keep >= 2-cell wall margin between rooms so corridors/doors sit cleanly
        if any(not (r1 + 2 < ar0 or ar1 + 2 < r0 or c1 + 2 < ac0 or ac1 + 2 < c0) for ar0, ac0, ar1, ac1 in rooms):
            continue
        _carve_rect(g, r0, c0, r1, c1, ".")
        rooms.append((r0, c0, r1, c1))

    # Connect rooms via spanning tree + optional loop
    for i in range(1, len(rooms)):
        j = int(rng.integers(0, i))
        ar0, ac0, ar1, ac1 = rooms[j]
        br0, bc0, br1, bc1 = rooms[i]
        _carve_corridor(
            g,
            (ar0 + ar1) // 2,
            (ac0 + ac1) // 2,
            (br0 + br1) // 2,
            (bc0 + bc1) // 2,
            horizontal_first=bool(rng.integers(0, 2)),
        )
    return g, rooms


def _place_door_on_corridor(g: list[list[str]], room: tuple[int, int, int, int], door_char: str) -> bool:
    """Find a 1-wide corridor mouth touching `room` and turn that cell into `door_char`."""
    r0, c0, r1, c1 = room
    rows, cols = len(g), len(g[0])
    # Check 1-cell border outside room for a corridor cell flanked by walls on perpendicular sides
    candidates = []
    for c in range(c0, c1 + 1):
        for rr in (r0 - 1, r1 + 1):
            if 1 <= rr < rows - 1 and g[rr][c] == "." and g[rr][c - 1] == "#" and g[rr][c + 1] == "#":
                candidates.append((rr, c))
    for r in range(r0, r1 + 1):
        for cc in (c0 - 1, c1 + 1):
            if 1 <= cc < cols - 1 and g[r][cc] == "." and g[r - 1][cc] == "#" and g[r + 1][cc] == "#":
                candidates.append((r, cc))
    if not candidates:
        return False
    dr, dc = candidates[0]
    g[dr][dc] = door_char
    return True


def generate_exploration_map(seed: int, difficulty: int, split: str) -> ProceduralMapSpec:
    rng = np.random.default_rng(seed)
    for retry in range(20):
        sub_rng = np.random.default_rng(seed * 31 + retry)
        num_rooms = 4 + min(difficulty, 3)
        g, rooms = _build_multi_room_layout(sub_rng, num_rooms, rows=19, cols=23)
        if len(rooms) < 3:
            continue
        r0, c0, r1, c1 = rooms[0]
        g[(r0 + r1) // 2][(c0 + c1) // 2] = "P"
        er0, ec0, er1, ec1 = rooms[-1]
        g[(er0 + er1) // 2][(ec0 + ec1) // 2] = "E"

        # Place unlocked doors on intermediate rooms
        for rm in rooms[1:]:
            _place_door_on_corridor(g, rm, "D")

        # Populate middle rooms with enemies and items
        for idx, (rr0, cc0, rr1, cc1) in enumerate(rooms[1:], start=1):
            cells = [(r, c) for r in range(rr0, rr1 + 1) for c in range(cc0, cc1 + 1) if g[r][c] == "."]
            sub_rng.shuffle(cells)
            if cells and idx <= difficulty + 1:
                g[cells[0][0]][cells[0][1]] = str(sub_rng.choice(["z", "i", "s"]))
            if len(cells) > 1:
                g[cells[1][0]][cells[1][1]] = str(sub_rng.choice(["h", "m", "M", "a"]))

        grid = ["".join(row) for row in g]
        if verify_grid_solvable(grid):
            return ProceduralMapSpec(
                category="exploration",
                seed=seed,
                difficulty=difficulty,
                split=split,
                cell_size=96,
                grid=grid,
                player_angle=0,
                theme_idx=int(seed % len(THEMES)),
                metadata={"num_rooms": len(rooms)},
            )
    raise RuntimeError(f"Failed to generate solvable exploration map for seed={seed}")


def generate_progression_map(seed: int, difficulty: int, split: str) -> ProceduralMapSpec:
    """Generate a guaranteed-solvable branching keycard + locked-door backtracking map."""
    rng = np.random.default_rng(seed)
    key_choice = [("r", "R"), ("b", "B"), ("y", "Y")][int(seed % 3)]
    key_ch, door_ch = key_choice

    # Structured 4-room hub-and-spoke layout with randomized wing orientations & sizes
    rows, cols = 17, 21
    g = _make_blank(rows, cols)
    # Hub room in center
    hub = (6, 8, 10, 12)
    _carve_rect(g, *hub, ".")
    # Start room (west)
    start_rm = (6, 1, 10, 4)
    _carve_rect(g, *start_rm, ".")
    # Key room (north or south randomly)
    key_north = bool(rng.integers(0, 2))
    key_rm = (1, 7, 3, 13) if key_north else (13, 7, 15, 13)
    side_rm = (13, 7, 15, 13) if key_north else (1, 7, 3, 13)
    _carve_rect(g, *key_rm, ".")
    _carve_rect(g, *side_rm, ".")
    # Exit room (east)
    exit_rm = (6, 16, 10, 19)
    _carve_rect(g, *exit_rm, ".")

    # Corridors connecting to hub
    _carve_corridor(g, 8, 4, 8, 8)
    _carve_corridor(g, 8, 12, 8, 16)
    _carve_corridor(g, 3 if key_north else 13, 10, 8, 10, horizontal_first=False)
    _carve_corridor(g, 13 if key_north else 3, 10, 8, 10, horizontal_first=False)

    # Doors: unlocked door into start/side/key wing, LOCKED door into exit wing
    g[8][6] = "D"
    g[8][14] = door_ch
    g[4 if key_north else 12][10] = "D"
    g[12 if key_north else 4][10] = "D"

    # Place player, keycard, exit
    g[8][2] = "P"
    kr = 2 if key_north else 14
    g[kr][10] = key_ch
    g[8][18] = "E"

    # Add enemies & pickups according to difficulty
    g[8][10] = "z" if difficulty == 1 else str(rng.choice(["z", "s", "i"]))
    g[kr][8] = str(rng.choice(["i", "z"]))
    if difficulty >= 2:
        g[kr][12] = "s"
    g[14 if key_north else 2][10] = "w"  # shotgun in alternate branch rewards exploration
    g[14 if key_north else 2][8] = "H"
    if difficulty >= 3:
        g[8][17] = str(rng.choice(["d", "i", "s"]))
        g[8][3] = "M"
    else:
        g[8][3] = "h"

    grid = ["".join(row) for row in g]
    assert verify_grid_solvable(grid)
    return ProceduralMapSpec(
        category="progression",
        seed=seed,
        difficulty=difficulty,
        split=split,
        cell_size=int(rng.choice([88, 96, 104])),
        grid=grid,
        player_angle=0,
        theme_idx=int(seed % len(THEMES)),
        metadata={"key": key_ch, "locked_door": door_ch, "key_north": key_north},
    )


def generate_gauntlet_map(seed: int, difficulty: int, split: str) -> ProceduralMapSpec:
    """Generate a full multi-key, multi-room gauntlet with combat, exploration & backtracking."""
    rng = np.random.default_rng(seed)
    rows, cols = 21, 25
    g = _make_blank(rows, cols)

    # West entry -> Central arena -> North wing (Red key) -> South wing (Blue key behind Red door) -> East Vault (Exit behind Blue door)
    _carve_rect(g, 8, 1, 12, 4, ".")     # Start room
    _carve_rect(g, 7, 7, 13, 13, ".")    # Central arena
    _carve_rect(g, 1, 7, 4, 13, ".")     # North wing (Red key)
    _carve_rect(g, 16, 7, 19, 13, ".")   # South wing (Blue key behind Red door)
    _carve_rect(g, 8, 17, 12, 23, ".")   # East vault (Exit behind Blue door)

    # Pillars in central arena and east vault
    g[8][9] = "#"
    g[12][11] = "#"
    if difficulty >= 3:
        g[10][20] = "#"

    # Corridors & doors
    _carve_corridor(g, 10, 4, 10, 7)
    g[10][5] = "D"

    _carve_corridor(g, 4, 10, 7, 10, horizontal_first=False)
    g[5][10] = "D"

    _carve_corridor(g, 13, 10, 16, 10, horizontal_first=False)
    g[14][10] = "R"

    _carve_corridor(g, 10, 13, 10, 17)
    g[10][15] = "B"

    # Optionally flip north/south wings on odd seeds for layout diversity
    if seed % 2 == 1:
        g = [row[:] for row in reversed(g)]

    # Place P, keys, E cleanly by locating carved room coordinates
    g[10][2] = "P"
    north_r = 17 if seed % 2 == 1 else 2
    south_r = 2 if seed % 2 == 1 else 17
    g[north_r][10] = "r"
    g[south_r][10] = "b"
    g[10][22] = "E"

    # Supplies and weapons
    g[9][2] = "w"
    g[11][2] = "a"
    g[north_r][8] = "H"
    g[south_r][12] = "M"
    g[10][19] = "H"

    # Enemies scaled by difficulty
    enemy_spots = [(9, 11, "z"), (11, 9, "i"), (north_r, 12, "s"), (south_r, 8, "d"), (9, 21, "s")]
    if difficulty >= 3:
        enemy_spots.extend([(11, 21, "c"), (10, 12, "i")])
    for r, c, ech in enemy_spots[: 3 + difficulty]:
        if g[r][c] == ".":
            g[r][c] = str(rng.choice([ech, "i", "s", "z"]))

    grid = ["".join(row) for row in g]
    assert verify_grid_solvable(grid)
    return ProceduralMapSpec(
        category="gauntlet",
        seed=seed,
        difficulty=difficulty,
        split=split,
        cell_size=96,
        grid=grid,
        player_angle=0,
        theme_idx=int(seed % len(THEMES)),
        metadata={"keys": ["RedCard", "BlueCard"], "flipped": bool(seed % 2 == 1)},
    )


GENERATORS = {
    "combat": generate_combat_map,
    "navigation": generate_navigation_map,
    "exploration": generate_exploration_map,
    "progression": generate_progression_map,
    "gauntlet": generate_gauntlet_map,
}


def generate_map_spec(category: str, seed: int, difficulty: int, split: str) -> ProceduralMapSpec:
    if category not in GENERATORS:
        raise ValueError(f"Unknown category {category!r}; expected one of {sorted(GENERATORS)}")
    return GENERATORS[category](seed=seed, difficulty=difficulty, split=split)
