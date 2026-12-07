"""Experiment 23 (RQ4): the full ground-plane rule with no GT yaw.

Anchor heading comes from the bus's own projected ground track (centre_h2
reference point, GT camera pose), as a least-squares velocity over a trailing
window -- a constant-velocity fit.  Reports heading error against GT yaw and
relation accuracy on the target/confuser pairs, next to the GT-yaw bound.

Run from repo root:  python eval/experiments/rq4/exp23_ground_heading.py
"""
import collections, glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ground_plane import Camera, ground_point  # noqa: E402

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WANT = {"behind": "behind", "in_front_of": "in-front-of"}
TH = 0.5
FPS = 10.0


def rel_vec(t, b, h):
    d = (t[0] - b[0]) * h[0] + (t[1] - b[1]) * h[1]
    return "in-front-of" if d > TH else ("behind" if d < -TH else None)


def cv_heading(track, f, win, min_speed):
    """Unit heading from a LSQ constant-velocity fit over frames (f-win, f]."""
    pts = [(g, track[g]) for g in range(f - win + 1, f + 1) if g in track]
    if len(pts) < max(3, win // 2):
        return None
    t = np.array([g for g, _ in pts], float) / FPS
    P = np.array([p for _, p in pts])
    A = np.vstack([t, np.ones_like(t)]).T
    v = np.linalg.lstsq(A, P, rcond=None)[0][0]
    s = np.hypot(*v)
    return None if s < min_speed else v / s


def main(wins=(5, 10, 20), min_speed=1.0):
    for win in wins:
        acc = collections.Counter(); herr = []; n = 0
        for seqdir in sorted(glob.glob(f"{R}/dataset/rmot3/cfg*")):
            gt = json.load(open(os.path.join(seqdir, "gt.json")))
            want = WANT[gt["meta"]["relation"]]
            cams = {im["id"]: Camera(im["camera"], im["width"], im["height"]) for im in gt["images"]}
            byfr = collections.defaultdict(dict)
            for a in gt["annotations"]:
                if a["role"] in ("bus", "target", "confuser") and not a.get("truncated") \
                        and (a.get("visibility") or 0) >= 0.2:
                    byfr[a["image_id"]][a["role"]] = a
            bus_track = {f: ground_point(cams[f], d["bus"]["bbox_xywh"], "bus", "centre_h2")
                         for f, d in byfr.items() if "bus" in d}
            bus_track = {f: p for f, p in bus_track.items() if p is not None}
            for f, d in sorted(byfr.items()):
                if not all(k in d for k in ("bus", "target", "confuser")):
                    continue
                yaw = math.radians(d["bus"]["world_position"]["yaw"])
                h_gt = (math.cos(yaw), math.sin(yaw))
                h = cv_heading(bus_track, f, win, min_speed)
                if h is not None:
                    herr.append(math.degrees(math.acos(max(-1, min(1, h[0] * h_gt[0] + h[1] * h_gt[1])))))
                pb = bus_track.get(f)
                for role in ("target", "confuser"):
                    truth = want if role == "target" else ("behind" if want == "in-front-of" else "in-front-of")
                    n += 1
                    pt = ground_point(cams[f], d[role]["bbox_xywh"], "car", "centre_h2")
                    for tag, hh in (("gt_yaw", h_gt), ("cv", h)):
                        got = None if hh is None or pt is None or pb is None else rel_vec(pt, pb, hh)
                        acc[(tag, "ok" if got == truth else ("none" if got is None else "wrong"))] += 1
        he = np.array(herr)
        print(f"window {win} frames ({win / FPS:.1f}s), min speed {min_speed} m/s: heading err median "
              f"{np.median(he):.1f} deg, p90 {np.percentile(he, 90):.1f}, >60deg {np.mean(he > 60) * 100:.1f}%")
        for tag, label in (("gt_yaw", "ground plane + GT yaw (bound)"), ("cv", "ground plane + CV heading")):
            print(f"   {label:32s} correct {acc[(tag, 'ok')] / n * 100:5.1f}%  wrong "
                  f"{acc[(tag, 'wrong')] / n * 100:5.1f}%  abstain {acc[(tag, 'none')] / n * 100:5.1f}%   (n={n})")


if __name__ == "__main__":
    main()
