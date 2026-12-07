#!/usr/bin/env python3
"""Scene-graph video: the graph alone, filling the frame (default), or paired
with the tracking view.

The JSONL a run writes is not readable by eye, and the per-frame PNGs from
visualize_scene_graph.py draw the graph *on* the image, where the edges pile up
in the middle. This renders the graph as an actual graph (via scene_graph_dot ->
graphviz) and encodes it as one MP4, so the structure can be watched evolving.

``--layout graph`` (the default) gives the whole canvas to the graph. The RGB
tracking view is already written separately by ``eval_carla.py --save_video``
(``results/<seq>.mp4``), so pairing them here only shrinks the graph — the old
side-by-side gave it barely a third of the frame. ``--layout side`` restores it.

``--fit frame`` (the default) scales every frame to fill the canvas, so a quiet
frame is drawn as large as it can be.  Scales are quantised to QUANTUM steps, so
the layout holds still across runs of equal node count instead of twitching every
frame.  ``--fit sequence`` instead picks one scale for the whole clip, from the
95th-percentile graph size; it never moves, but a sequence with a varying node
count then draws its quiet frames small -- rmot3 cfg03_front is median 6 nodes
against a p95 of 10, and its 4-node frames end up at a quarter scale.

    # graph only, the readable default
    python eval/scene_graph_video.py \
        --run outputs/rmot3_fresh_grounded --seq cfg06_behind

    # every sequence in a run
    python eval/scene_graph_video.py --run outputs/rmot3_fresh_grounded --all

    # the old side-by-side, if you want the tracking view alongside
    python eval/scene_graph_video.py --run outputs/... --all --layout side

Needs the `dot` binary (graphviz) and ffmpeg on PATH.
"""
import argparse, json, os, subprocess, sys, tempfile, shutil
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_graph_dot import frame_graph_to_dot, render_dot

ROLE_COLOR = {"target_candidate": (0, 255, 0), "anchor": (0, 165, 255)}

#: Rendering DPI for the graphviz PNG.  Higher than the graphviz default (96) so
#: that a small graph upscaled to fill the canvas stays crisp rather than going
#: blocky.
GRAPH_DPI = 192


def _even(v: int) -> int:
    """libx264 with yuv420p needs both dimensions even."""
    return int(v) - (int(v) % 2)


def _draw_boxes(img, fg):
    """Boxes for this frame's graph nodes, coloured by role."""
    out = img.copy()
    for n in fg.get("nodes", []):
        x, y, w, h = n["bbox_tlwh"]
        c = ROLE_COLOR.get(n.get("role"), (200, 200, 200))
        p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
        cv2.rectangle(out, p1, p2, c, 2)
        cv2.putText(out, f"{n.get('role','?')[:6]} {n['track_id']}",
                    (p1[0], max(12, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    return out


def _render_graph(fg, rankdir="LR"):
    """Graphviz render of one frame graph as a BGR array, or None."""
    try:
        dot = frame_graph_to_dot(fg, rankdir=rankdir)
        # Inject the DPI without touching scene_graph_dot's own attribute block.
        dot = dot.replace("digraph scene_graph {",
                          f"digraph scene_graph {{\n  graph [dpi={GRAPH_DPI}];", 1)
        arr = cv2.imdecode(np.frombuffer(render_dot(dot, fmt="png"), np.uint8),
                           cv2.IMREAD_COLOR)
        return arr if (arr is not None and arr.size) else None
    except Exception:
        return None


def _place(arr, w, h, scale):
    """Letterbox ``arr`` onto a white (h, w) canvas at a fixed ``scale``."""
    canvas = np.full((h, w, 3), 255, np.uint8)
    if arr is None:
        cv2.putText(canvas, "no graph", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 0), 2)
        return canvas
    tw, th = max(1, int(arr.shape[1] * scale)), max(1, int(arr.shape[0] * scale))
    if tw > w or th > h:                       # guard against rounding overflow
        s2 = min(w / tw, h / th)
        tw, th = max(1, int(tw * s2)), max(1, int(th * s2))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    arr = cv2.resize(arr, (tw, th), interpolation=interp)
    y0, x0 = (h - th) // 2, (w - tw) // 2
    canvas[y0:y0 + th, x0:x0 + tw] = arr
    return canvas


#: Widest canvas we will auto-size to, as a multiple of the height.  An LR graph
#: can be very wide; past this we stop widening and accept vertical margin
#: rather than emit a 4000-pixel-wide video.
MAX_ASPECT = 3.0

#: Percentile of per-frame graph dimensions used to choose the CANVAS aspect
#: (and, under ``--fit sequence``, the one scale).  Fitting the MAXIMUM makes one
#: busy frame shrink the whole sequence -- measured on rmot3 cfg03_front, whose
#: node count is median 6 but peaks at 12 in 2 frames of 300.
FIT_PERCENTILE = 95

#: Scales are rounded down to a multiple of this.  Node count is piecewise
#: constant, so quantising makes the graph hold a fixed size for as long as the
#: node count holds, rather than resizing on every frame.
QUANTUM = 0.05


def _pct(values, q):
    """``q``-th percentile of ``values`` by nearest rank (no numpy dependency
    on empty input)."""
    if not values:
        return 1
    vs = sorted(values)
    return vs[min(len(vs) - 1, int(len(vs) * q / 100.0))]


def build(jsonl, images_dir, out_mp4, fps=10, height=720, width=None,
          limit=None, layout="graph", rankdir="LR", fit="frame"):
    frames = [json.loads(l) for l in open(jsonl)]
    if limit:
        frames = frames[:limit]
    if not frames:
        print(f"  no frames in {jsonl}"); return False

    tmp = tempfile.mkdtemp(prefix="sgvid_")
    try:
        # ---- pass 1: render every graph, remember every size ---------------
        kept, widths, heights = [], [], []
        for fg in frames:
            fid = fg["frame_id"]
            img = None
            if layout == "side":
                img = cv2.imread(os.path.join(images_dir, f"{fid:06d}.png"))
                if img is None:
                    continue          # no tracking frame to pair the graph with
            arr = _render_graph(fg, rankdir)
            path = None
            if arr is not None:
                path = os.path.join(tmp, f"g{len(kept):06d}.png")
                cv2.imwrite(path, arr)
                widths.append(arr.shape[1]); heights.append(arr.shape[0])
            kept.append((fg, path, img is not None))

        if not kept:
            print("  no frames rendered"); return False

        # ---- canvas size ---------------------------------------------------
        # Fit the 95th-percentile graph, not the largest -- see FIT_PERCENTILE.
        fit_w = _pct(widths, FIT_PERCENTILE)
        fit_h = _pct(heights, FIT_PERCENTILE)
        gh = _even(height)
        if width is not None:
            canvas_w = _even(width)
        else:
            aspect = min(fit_w / fit_h, MAX_ASPECT)
            canvas_w = _even(max(gh, gh * aspect))
        gw = _even(canvas_w // 2) if layout == "side" else canvas_w

        def _q(v):
            """Round a scale down to a QUANTUM step (never to zero)."""
            return max(QUANTUM, (int(v / QUANTUM)) * QUANTUM)

        seq_scale = _q(min(gw / fit_w, gh / fit_h))
        over = sum(1 for w, h in zip(widths, heights)
                   if w * seq_scale > gw or h * seq_scale > gh) if fit == "sequence" else 0

        # ---- pass 2: compose ---------------------------------------------
        n = 0
        for fg, gpath, _ in kept:
            arr = cv2.imread(gpath) if gpath else None
            if fit == "frame" and arr is not None:
                fscale = _q(min(gw / arr.shape[1], gh / arr.shape[0]))
            else:
                fscale = seq_scale
            panel = _place(arr, gw, gh, fscale)

            if layout == "side":
                fid = fg["frame_id"]
                img = cv2.imread(os.path.join(images_dir, f"{fid:06d}.png"))
                if img is None:
                    continue
                s = gh / img.shape[0]
                left = cv2.resize(_draw_boxes(img, fg),
                                  (_even(img.shape[1] * s), gh))
                frame = np.hstack([left, panel])
            else:
                frame = panel

            cv2.putText(frame, f"frame {fg['frame_id']}   "
                               f"nodes={fg.get('num_tracks',0)} "
                               f"cand={fg.get('num_target_candidates',0)} "
                               f"anchor={fg.get('num_anchors',0)}",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(tmp, f"f{n:06d}.png"), frame)
            n += 1

        if n == 0:
            print("  no frames rendered"); return False
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                        "-i", os.path.join(tmp, "f%06d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4], check=True)
        if fit == "frame":
            note = "per-frame fit"
        else:
            note = f"x{seq_scale:.2f}" + (f", {over} oversized shrunk" if over else "")
        print(f"  {out_mp4}  ({n} frames, {gw}x{gh}, {note})")
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="Run dir containing results/*.jsonl")
    ap.add_argument("--seq", help="Sequence name; omit with --all")
    ap.add_argument("--all", action="store_true", help="Every sequence in the run")
    ap.add_argument("--layout", choices=["graph", "side"], default="graph",
                    help="graph: the graph fills the frame (default). "
                         "side: tracking view on the left, graph on the right — "
                         "the graph then gets about a third of the width.")
    ap.add_argument("--images", help="Images dir (single --seq); --layout side only")
    ap.add_argument("--dataset", default="dataset/rmot3",
                    help="Dataset root, used with --all to find <seq>/images")
    ap.add_argument("--outdir", default=None, help="Default: <run>/graph_videos")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--width", type=int, default=None,
                    help="Canvas width. Default: sized to the widest graph in "
                         f"the sequence, capped at {MAX_ASPECT:g}x the height. "
                         "With --layout side the graph gets half of it.")
    ap.add_argument("--fit", choices=["frame", "sequence"], default="frame",
                    help="frame: every frame fills the canvas (default), "
                         "quantised so the size holds steady while the node "
                         "count does. sequence: one scale for the whole clip — "
                         "never moves, but draws quiet frames small.")
    ap.add_argument("--rankdir", default="LR", choices=["LR", "TB", "RL", "BT"],
                    help="Graphviz layout direction. TB gives a squarer graph "
                         "that wastes less canvas than the default LR.")
    ap.add_argument("--limit", type=int, default=None, help="First N frames only")
    a = ap.parse_args()

    res = os.path.join(a.run, "results")
    outdir = a.outdir or os.path.join(a.run, "graph_videos")
    os.makedirs(outdir, exist_ok=True)

    if a.all:
        seqs = sorted(f[:-len("_scene_graphs.jsonl")] for f in os.listdir(res)
                      if f.endswith("_scene_graphs.jsonl"))
    else:
        if not a.seq:
            ap.error("--seq is required unless --all is given")
        seqs = [a.seq]

    for s in seqs:
        jsonl = os.path.join(res, f"{s}_scene_graphs.jsonl")
        images = a.images if (a.seq and a.images) else os.path.join(a.dataset, s, "images")
        if not os.path.isfile(jsonl):
            print(f"  skip {s}: no {jsonl}"); continue
        print(f"{s}:")
        build(jsonl, images, os.path.join(outdir, f"{s}_graph.mp4"),
              fps=a.fps, height=a.height, width=a.width, limit=a.limit,
              layout=a.layout, rankdir=a.rankdir, fit=a.fit)


if __name__ == "__main__":
    main()
