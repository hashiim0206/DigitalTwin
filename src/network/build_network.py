"""
build_network.py
Builds configs/intersection.net.xml from geometry measured on the drone video
(outputs/background_median.png), in the same coordinate frame as
configs/video_transform.yaml, so the network lines up with the video.

Layout (from the video):
  * Raised medians on all four legs (separate carriageways, no crossovers).
  * Channelized right-turn slip lanes at the NE (east -> north),
    SE (south -> east) and SW (west -> south) corners.
  * North approach: curb right-turn lane, 3 through, 2 left (no slip lane).
  * South / East / West approaches: 3 through, 2 left at the signal,
    plus the slip lane that splits off upstream.
  * 3 exit lanes per leg (slip lanes add a lane where they merge).

Edge names used by the code:
  approach (queue) edges at the signal : N, S, E, W
  upstream edges before a slip split   : S_up, E_up, W_up
  slip lanes                            : S_slip, E_slip, W_slip
  exits                                 : NN, SS, EE, WW  (final exit edges)
  exits before a slip merge             : NN_j, SS_j, EE_j

Usage: python src/network/build_network.py
"""

import os
import subprocess
import tempfile

import yaml

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
with open(os.path.join(base_dir, 'configs', 'video_transform.yaml')) as f:
    T = yaml.safe_load(f)['transform']

LANE_W = 3.3
SPEED = 20.12  # 45 mph; median tracked speed is 17.7 m/s, 85th percentile 25.5 m/s
SLIP_SPEED = 11.18  # 25 mph on the curved slip lanes


def m(px, py):
    """Video pixels -> SUMO meters."""
    return (px - T['ox']) / T['sx'], (py - T['oy']) / T['sy']


def shape(*pts):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in (m(*p) for p in pts))


# ---------------------------------------------------------------- nodes (px)
NODES = {
    # center junction; custom shape follows the stop lines and crosswalks,
    # with corners cut so the channelizing islands stay outside
    'C': dict(p=(430, 250), type='traffic_light',
              shape=[(295, 79), (540, 79), (605, 140), (605, 365), (540, 422),
                     (330, 422), (241, 352), (241, 128)]),
    # far ends (beyond the frame so vehicles have room upstream)
    'nN': dict(p=(377, -260)), 'nNN': dict(p=(510, -260)),
    'nS': dict(p=(471, 740)), 'nSS': dict(p=(362, 740)),
    'nE': dict(p=(1100, 196)), 'nEE': dict(p=(1100, 330)),
    'nW': dict(p=(-260, 300)), 'nWW': dict(p=(-260, 178)),
    # slip diverge / merge points
    'dS': dict(p=(478, 520)), 'mE': dict(p=(700, 330)),
    'dE': dict(p=(730, 200)), 'mN': dict(p=(512, -10)),
    'dW': dict(p=(170, 300)), 'mS': dict(p=(362, 520)),
}

# --------------------------------------------------------------- edges (px)
# id: (from, to, lanes, shape points or None)
EDGES = {
    # north leg: no slip lane
    'N':      ('nN', 'C', 6, [(377, -260), (377, 79)]),
    'NN_j':   ('C', 'mN', 3, [(500, 79), (500, -10)]),
    'NN':     ('mN', 'nNN', 4, [(507, -10), (507, -260)]),
    # south leg: slip south -> east
    'S_up':   ('nS', 'dS', 6, [(478, 740), (478, 520)]),
    'S':      ('dS', 'C', 5, [(471, 520), (471, 422)]),
    'S_slip': ('dS', 'mE', 1, [(548, 520), (560, 455), (590, 400), (640, 360), (700, 352)]),
    'SS_j':   ('C', 'mS', 3, [(368, 422), (368, 520)]),
    'SS':     ('mS', 'nSS', 4, [(362, 520), (362, 740)]),
    # east leg: slip east -> north
    'E_up':   ('nE', 'dE', 6, [(1100, 200), (730, 200)]),
    'E':      ('dE', 'C', 5, [(730, 208), (605, 208)]),
    'E_slip': ('dE', 'mN', 1, [(730, 133), (680, 125), (630, 100), (590, 55), (548, -10)]),
    'EE_j':   ('C', 'mE', 3, [(605, 321), (700, 321)]),
    'EE':     ('mE', 'nEE', 4, [(700, 327), (1100, 327)]),
    # west leg: slip west -> south
    'W_up':   ('nW', 'dW', 6, [(-260, 300), (170, 300)]),
    'W':      ('dW', 'C', 5, [(170, 289), (241, 289)]),
    'W_slip': ('dW', 'mS', 1, [(170, 366), (215, 372), (260, 395), (290, 430), (318, 520)]),
    'WW':     ('C', 'nWW', 3, [(241, 178), (-260, 178)]),
}

# ------------------------------------------------- lane-to-lane connections
# lane 0 is the rightmost lane in the direction of travel
CONNECTIONS = []


def con(a, la, b, lb):
    CONNECTIONS.append((a, la, b, lb))


# North: 0 right -> WW, 1-3 through -> SS_j, 4-5 left -> EE_j
con('N', 0, 'WW', 0)
for i, j in zip([1, 2, 3], [0, 1, 2]):
    con('N', i, 'SS_j', j)
con('N', 4, 'EE_j', 1); con('N', 5, 'EE_j', 2)
# South: 0-2 through -> NN_j, 3-4 left -> WW
for i in range(3):
    con('S', i, 'NN_j', i)
con('S', 3, 'WW', 1); con('S', 4, 'WW', 2)
# East: 0-2 through -> WW, 3-4 left -> SS_j
for i in range(3):
    con('E', i, 'WW', i)
con('E', 3, 'SS_j', 1); con('E', 4, 'SS_j', 2)
# West: 0-2 through -> EE_j, 3-4 left -> NN_j
for i in range(3):
    con('W', i, 'EE_j', i)
con('W', 3, 'NN_j', 1); con('W', 4, 'NN_j', 2)
# Upstream splits: lane 0 -> slip, lanes 1-5 -> main lanes 0-4
for up, main, slip in [('S_up', 'S', 'S_slip'), ('E_up', 'E', 'E_slip'), ('W_up', 'W', 'W_slip')]:
    con(up, 0, slip, 0)
    for i in range(5):
        con(up, i + 1, main, i)
# Merges: slip -> lane 0 of the exit, main exit lanes shift by one
for j_edge, slip, out in [('NN_j', 'E_slip', 'NN'), ('EE_j', 'S_slip', 'EE'), ('SS_j', 'W_slip', 'SS')]:
    con(slip, 0, out, 0)
    for i in range(3):
        con(j_edge, i, out, i + 1)


def write_inputs(d):
    with open(os.path.join(d, 'n.nod.xml'), 'w') as f:
        f.write('<nodes>\n')
        for nid, n in NODES.items():
            x, y = m(*n['p'])
            extra = f' type="{n.get("type", "priority")}"'
            if 'shape' in n:
                extra += f' shape="{shape(*n["shape"])}"'
            f.write(f'  <node id="{nid}" x="{x:.2f}" y="{y:.2f}"{extra}/>\n')
        f.write('</nodes>\n')
    with open(os.path.join(d, 'n.edg.xml'), 'w') as f:
        f.write('<edges>\n')
        for eid, (a, b, n, pts) in EDGES.items():
            sp = SLIP_SPEED if eid.endswith('_slip') else SPEED
            f.write(f'  <edge id="{eid}" from="{a}" to="{b}" numLanes="{n}" speed="{sp}" '
                    f'width="{LANE_W}" spreadType="center" shape="{shape(*pts)}"/>\n')
        f.write('</edges>\n')
    with open(os.path.join(d, 'n.con.xml'), 'w') as f:
        f.write('<connections>\n')
        for a, la, b, lb in CONNECTIONS:
            f.write(f'  <connection from="{a}" to="{b}" fromLane="{la}" toLane="{lb}"/>\n')
        f.write('</connections>\n')


def main():
    out = os.path.join(base_dir, 'configs', 'intersection.net.xml')
    with tempfile.TemporaryDirectory() as d:
        write_inputs(d)
        cmd = ['netconvert',
               '-n', os.path.join(d, 'n.nod.xml'),
               '-e', os.path.join(d, 'n.edg.xml'),
               '-x', os.path.join(d, 'n.con.xml'),
               '--tls.default-type', 'static',
               '--no-turnarounds', 'true',
               '--junctions.corner-detail', '5',
               '--offset.disable-normalization', 'true',
               '-o', out]
        subprocess.run(cmd, check=True)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
