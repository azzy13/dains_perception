#!/usr/bin/env python3
"""Paper figures: one scene graph and its source frame, as a matched pair.

For a given sequence and frame, writes

    <name>_graph.{pdf,png,svg}   the graph  (via scene_graph_dot -> graphviz)
    <name>_frame.{pdf,png}       the RGB frame with each graph node's box drawn

Boxes are labelled with the same ``T<track_id>`` the graph nodes carry and use
the graph's own role colours, so a reader can map one figure onto the other
without a legend.  Vector formats are for LaTeX; the PNGs are for previewing.

    python eval/scene_graph_figure.py \
        --run outputs/rmot3_fresh_grounded --seq cfg14_behind --frame 23 \
        --name A_behind_canonical --out docs/figures/scene_graph_examples

Needs the `dot` binary (graphviz).  ``--frame`` is the JSONL position, which for
a run that starts at frame 0 is the frame id.
"""
import argparse, json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_graph_dot import frame_graph_to_dot, render_dot

# BGR equivalents of scene_graph_dot's node border colours, so the box around an
# object matches the border of its node in the graph.
ROLE_BGR = {
    "target_candidate": (176, 111, 47),    # #2f6fb0
    "anchor":           (26, 121, 200),    # #c8791a
}
UNKNOWN_BGR = (119, 119, 119)


def draw_frame(img, fg, thickness=3, font_scale=0.9):
    """Boxes for every graph node, labelled T<id>, coloured by role."""
    out = img.copy()
    for n in fg.get("nodes", []):
        x, y, w, h = n["bbox_tlwh"]
        c = ROLE_BGR.get(n.get("role"), UNKNOWN_BGR)
        p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
        cv2.rectangle(out, p1, p2, c, thickness)
        label = f"T{n['track_id']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      font_scale, thickness)
        # Label above the box, or inside it when the box is against the top edge.
        ty = p1[1] - 8 if p1[1] - th - 12 > 0 else p1[1] + th + 10
        cv2.rectangle(out, (p1[0], ty - th - 6), (p1[0] + tw + 10, ty + 6), c, -1)
        cv2.putText(out, label, (p1[0] + 5, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="Run dir containing results/*.jsonl")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", required=True, type=int, help="Position in the JSONL")
    ap.add_argument("--name", required=True, help="Output basename")
    ap.add_argument("--out", default="docs/figures/scene_graph_examples")
    ap.add_argument("--dataset", default="dataset/rmot3")
    ap.add_argument("--rankdir", default="LR", choices=["LR", "TB", "RL", "BT"])
    ap.add_argument("--crop_pad", type=int, default=None,
                    help="Crop the frame to the nodes' bounding box plus this "
                         "many pixels. Omit to keep the full frame.")
    a = ap.parse_args()

    jsonl = os.path.join(a.run, "results", f"{a.seq}_scene_graphs.jsonl")
    graphs = [json.loads(l) for l in open(jsonl) if l.strip()]
    fg = graphs[a.frame]
    os.makedirs(a.out, exist_ok=True)

    # ---- the graph -------------------------------------------------------
    for fmt in ("pdf", "png", "svg"):
        render_dot(frame_graph_to_dot(fg, rankdir=a.rankdir),
                   os.path.join(a.out, f"{a.name}_graph.{fmt}"), fmt=fmt)

    # ---- the frame -------------------------------------------------------
    fid = fg["frame_id"]
    ip = os.path.join(a.dataset, a.seq, "images", f"{fid:06d}.png")
    img = cv2.imread(ip)
    if img is None:
        print(f"  no image at {ip} — graph written, frame skipped")
        return
    out = draw_frame(img, fg)

    if a.crop_pad is not None and fg.get("nodes"):
        xs = [n["bbox_tlwh"][0] for n in fg["nodes"]]
        ys = [n["bbox_tlwh"][1] for n in fg["nodes"]]
        xe = [n["bbox_tlwh"][0] + n["bbox_tlwh"][2] for n in fg["nodes"]]
        ye = [n["bbox_tlwh"][1] + n["bbox_tlwh"][3] for n in fg["nodes"]]
        x0 = max(0, int(min(xs)) - a.crop_pad)
        y0 = max(0, int(min(ys)) - a.crop_pad)
        x1 = min(out.shape[1], int(max(xe)) + a.crop_pad)
        y1 = min(out.shape[0], int(max(ye)) + a.crop_pad)
        if x1 > x0 and y1 > y0:
            out = out[y0:y1, x0:x1]

    png = os.path.join(a.out, f"{a.name}_frame.png")
    cv2.imwrite(png, out)
    # A PDF alongside it so the pair drops into LaTeX as two figures.  PIL keeps
    # this dependency-free; ImageMagick is not assumed to be installed.
    pdf = os.path.join(a.out, f"{a.name}_frame.pdf")
    try:
        from PIL import Image
        Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).save(pdf, "PDF",
                                                                  resolution=150)
    except Exception as exc:
        print(f"     (frame PDF skipped: {exc})")
        pdf = None

    print(f"  {a.name}: frame {fid}, {len(fg['nodes'])} nodes, "
          f"{len(fg['edges'])} edges -> {a.out}/")
    for n in fg["nodes"]:
        print(f"     T{n['track_id']:<5} {n['role']:16s} color={n.get('color')}")


if __name__ == "__main__":
    main()
