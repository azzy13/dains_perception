"""Experiment 21: does the depth relation's reference point matter?

``_depth_relation`` compares BOX CENTRES (cy = y + h/2).  But "lower in the
frame is nearer" is a ground-plane argument, exact only at the point where the
object meets the road.  ``motion_classifier`` already uses the ground-contact
point (bottom-centre) for exactly this reason.

In rmot3 the mismatch is systematic: the anchor is a bus in all ten sequences
and every candidate is a tesla.model3, so the bus's centre floats ~0.9 m higher
above the road than the sedan's.  That lifts the bus in the frame and biases dy
toward "behind" regardless of the true relation.

Sweeps cy = y + alpha*h for both candidate and anchor.  alpha=0.5 is today's
box centre, alpha=1.0 the ground-contact point.  Same GT boxes, same visibility
filter and same threshold as exp14; no GMC, since the viewer-centric branch
never uses a heading.

RESULT (2026-09-13) — the hypothesis is WRONG, twice over.

  cy = y + alpha*h     correct   wrong   abstain
  alpha=0.5 (centre)     98.1%    0.8%      1.1%   <- current, and the best
  alpha=0.8              97.5%    1.0%      1.5%
  alpha=1.0 (contact)    97.0%    1.2%      1.8%

Accuracy degrades monotonically toward the ground-contact point, and the
predicted behind/front asymmetry does not appear (behind 98.3 -> 96.9, front
97.8 -> 97.2; same direction).  The likely reason is that a bus is ~12 m long,
so the bottom edge of its 2-D box is set by whichever end is nearer and swings
with viewing angle, while the centre averages over the extent.  cfg02_behind,
the sequence with the widest yaw span (171 deg), degrades most: 100.0 -> 93.7.
Box centre stays.

SECOND RESULT, more useful: at alpha=0.5 every wrong decision in the suite is
cfg08_behind (35 of 35), whose meta.unambiguous_frac is 0.000 -- the prompt
never has a unique answer there, so 50% is the ceiling by construction.  The
other nine sequences record ZERO wrong decisions; their only imperfection is
abstention (47 pairs, mostly cfg01_front).  The viewer-centric rule does not
mis-order a pair on any sequence where the prompt is well posed.

  seq                 pairs    ok  WRONG  abstain  unambig_frac
  cfg00_behind          430   428      0        2    1.000
  cfg01_front           450   414      0       36    1.000
  cfg02_behind          522   522      0        0    0.447
  cfg03_front           396   396      0        0    1.000
  cfg04_behind          590   590      0        0    1.000
  cfg05_front           252   252      0        0    0.433
  cfg06_behind          534   525      0        9    0.127
  cfg08_behind           70    35     35        0    0.000
  cfg13_front           566   566      0        0    1.000
  cfg14_behind          600   600      0        0    1.000
  TOTAL                4410  4328     35       47

Pair set differs from exp14 (no GMC/history filter), so the headline here is
98.1% on 4410 pairs where exp14 reports 97.3% on its own set.
"""
import json, glob, os, collections, sys

R = '/isis/home/hasana3/vlmtest/GroundingDINO'
ASPECT = 1080.0 / 1920.0
TH = 0.02
WANT = {'behind': 'behind', 'in_front_of': 'in-front-of'}
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def viewer(dy):
    d = dy * ASPECT
    if d > TH:  return 'behind'
    if d < -TH: return 'in-front-of'
    return None


def cy_n(a, alpha):
    x, y, w, h = a['bbox_xywh']
    return (y + alpha * h) / 1080.0


agg = {a: collections.Counter() for a in ALPHAS}
per = {a: collections.defaultdict(collections.Counter) for a in ALPHAS}
kind = {}

for d in sorted(glob.glob(f'{R}/dataset/rmot3/cfg*')):
    seq = os.path.basename(d)
    gt = json.load(open(os.path.join(d, 'gt.json')))
    want = WANT[gt['meta']['relation']]
    kind[seq] = gt['meta']['relation']
    byfr = collections.defaultdict(dict)
    for a in gt['annotations']:
        if a['role'] in ('target', 'confuser', 'bus'):
            byfr[a['image_id']][a['role']] = a

    for f in sorted(byfr):
        v = byfr[f]
        if not all(k in v for k in ('bus', 'target', 'confuser')):
            continue
        if any((v[k].get('visibility') or 0) < 0.2 for k in ('bus', 'target', 'confuser')):
            continue
        for alpha in ALPHAS:
            bus_cy = cy_n(v['bus'], alpha)
            for role in ('target', 'confuser'):
                dy = cy_n(v[role], alpha) - bus_cy
                truth = want if role == 'target' else (
                    'behind' if want == 'in-front-of' else 'in-front-of')
                got = viewer(dy)
                k = 'ok' if got == truth else ('none' if got is None else 'WRONG')
                agg[alpha][k] += 1
                per[alpha][seq][k] += 1

tot = sum(agg[0.5].values())
print(f"pairs={tot}\n")
print(f"{'cy = y + alpha*h':>18} {'correct':>9} {'wrong':>7} {'abstain':>8}")
for a in ALPHAS:
    c = agg[a]; t = sum(c.values()) or 1
    tag = '  <- box centre (current)' if a == 0.5 else ('  <- ground contact' if a == 1.0 else '')
    print(f"{'alpha=%.1f' % a:>18} {c['ok']/t*100:8.1f}% {c['WRONG']/t*100:6.1f}% "
          f"{c['none']/t*100:7.1f}%{tag}")

print(f"\nsplit by prompt type (correct %):")
print(f"{'':18} " + " ".join(f"a={a:.1f}" for a in ALPHAS))
for rel in ('behind', 'in_front_of'):
    seqs = [s for s in kind if kind[s] == rel]
    row = []
    for a in ALPHAS:
        o = sum(per[a][s]['ok'] for s in seqs)
        t = sum(sum(per[a][s].values()) for s in seqs) or 1
        row.append(f"{o/t*100:5.1f}")
    print(f"{rel:>18} " + " ".join(row))

print(f"\nper-sequence (correct %):")
print(f"{'':18} " + " ".join(f"a={a:.1f}" for a in ALPHAS))
for s in sorted(kind):
    row = []
    for a in ALPHAS:
        t = sum(per[a][s].values()) or 1
        row.append(f"{per[a][s]['ok']/t*100:5.1f}")
    print(f"{s:>18} " + " ".join(row))
