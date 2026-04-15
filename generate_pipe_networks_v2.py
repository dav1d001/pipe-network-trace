#!/usr/bin/env python3
"""Generate synthetic pipe network diagrams for the pipe-network-trace task.

Generator v3 — incorporates all parsewave feedback:
  v2: DOT output, minimal OCR, fixed seed, unambiguous crossover convention
  v3: Wong colorblind-safe palette (deuteranopia/protanopia/tritanopia safe),
      wider crossover gap (24px), blue/vermillion valve colors,
      clarified undirected semantics

This script is NOT included in the task environment. It generates:
  - 5 PNG diagrams (environment/data/)
  - Golden DOT files (tests/solution/net_XX.dot)
  - Golden reachability JSON (tests/solution/reachability.json)

License: CC0 (public domain)
Seed: 42 (fixed)
"""
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# === Layout constants ===
IMG_SIZE = 950
GRID_STEP = 85
MARGIN = 65
PIPE_WIDTH = 7
NODE_RADIUS = 24
VALVE_SIZE = 14
ARROW_SIZE = 9
CROSSOVER_GAP = 24   # wide gap for unambiguous crossover vs. connection

# Fluid colors — Wong colorblind-safe palette
# Distinguishable under deuteranopia, protanopia, and tritanopia
FLUID_COLORS = {
    "steam":    (213, 94, 0),       # vermillion
    "water":    (0, 114, 178),      # blue
    "coolant":  (0, 158, 115),      # bluish green (teal)
    "fuel":     (230, 159, 0),      # orange
    "chemical": (204, 121, 167),    # reddish purple (pink)
    "gas":      (240, 228, 66),     # yellow
}

# Distinct shape fills for node types — NO text needed inside
NODE_FILL = {
    "tank":  ((220, 235, 255), (40, 70, 130)),    # fill, outline
    "pump":  ((255, 230, 220), (160, 60, 30)),
    "drain": ((230, 255, 230), (40, 120, 50)),
    "mixer": ((245, 230, 255), (100, 40, 150)),
}

BG_COLOR = (248, 246, 242)
GRID_COLOR = (228, 225, 218)
LABEL_COLOR = (30, 30, 30)
VALVE_OPEN_FILL = (255, 255, 255)
VALVE_OPEN_OUTLINE = (0, 114, 178)       # blue — accessible "go"
VALVE_CLOSED_FILL = (213, 94, 0)         # vermillion — accessible "stop"
VALVE_CLOSED_OUTLINE = (170, 70, 0)
LEGEND_BG = (255, 255, 252)


@dataclass
class Node:
    node_id: str       # display label shown on diagram (e.g., "T1")
    node_type: str
    grid_x: int
    grid_y: int

    @property
    def canonical_id(self):
        """Text-free canonical ID derived from visual properties only."""
        return f"{self.node_type}_{self.grid_x}_{self.grid_y}"

    @property
    def px(self):
        return MARGIN + self.grid_x * GRID_STEP

    @property
    def py(self):
        return MARGIN + self.grid_y * GRID_STEP


@dataclass
class Valve:
    valve_id: str
    state: str  # "open" or "closed"
    position: float  # 0-1 along the pipe


@dataclass
class PipeSegment:
    seg_id: str
    from_node: str
    to_node: str
    fluid: str
    waypoints: list
    valves: list = field(default_factory=list)


@dataclass
class Crossover:
    cross_id: str
    over_seg: str
    under_seg: str
    grid_x: int
    grid_y: int


@dataclass
class Diagram:
    diagram_id: str
    nodes: list
    pipes: list
    crossovers: list = field(default_factory=list)


def grid_to_px(gx, gy):
    return (MARGIN + gx * GRID_STEP, MARGIN + gy * GRID_STEP)


def draw_grid(draw):
    for i in range(11):
        x = MARGIN + i * GRID_STEP
        draw.line([(x, MARGIN), (x, MARGIN + 9 * GRID_STEP)], fill=GRID_COLOR, width=1)
    for j in range(10):
        y = MARGIN + j * GRID_STEP
        draw.line([(MARGIN, y), (MARGIN + 10 * GRID_STEP, y)], fill=GRID_COLOR, width=1)


def draw_node(draw, node: Node, font, font_sm):
    cx, cy = node.px, node.py
    r = NODE_RADIUS
    fill_c, outline_c = NODE_FILL[node.node_type]

    if node.node_type == "tank":
        # Rectangle with rounded feel (double border)
        draw.rounded_rectangle([cx-r, cy-r, cx+r, cy+r], radius=6,
                               fill=fill_c, outline=outline_c, width=3)
        # Horizontal waves inside — unmistakable tank symbol
        for dy in [-7, 0, 7]:
            pts = [(cx - 12 + i * 6, cy + dy + int(3 * math.sin(i * 1.3))) for i in range(5)]
            draw.line(pts, fill=outline_c, width=2)

    elif node.node_type == "pump":
        # Circle with filled triangle arrow
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=fill_c, outline=outline_c, width=3)
        tri = [(cx - 10, cy - 10), (cx - 10, cy + 10), (cx + 14, cy)]
        draw.polygon(tri, fill=outline_c)

    elif node.node_type == "drain":
        # Inverted triangle
        tri = [(cx - r, cy - r + 4), (cx + r, cy - r + 4), (cx, cy + r)]
        draw.polygon(tri, fill=fill_c, outline=outline_c, width=3)
        # Horizontal drain grating lines
        for dy in range(8, r * 2 - 8, 6):
            y = cy - r + 4 + dy
            half_w = max(2, int(r * (1 - dy / (r * 2 - 4))))
            draw.line([(cx - half_w, y), (cx + half_w, y)], fill=outline_c, width=2)

    elif node.node_type == "mixer":
        # Hexagon
        pts = []
        for a in range(6):
            angle = math.radians(60 * a - 30)
            pts.append((cx + int(r * math.cos(angle)), cy + int(r * math.sin(angle))))
        draw.polygon(pts, fill=fill_c, outline=outline_c, width=3)
        # X inside
        draw.line([(cx - 10, cy - 10), (cx + 10, cy + 10)], fill=outline_c, width=3)
        draw.line([(cx + 10, cy - 10), (cx - 10, cy + 10)], fill=outline_c, width=3)

    # Label — place below if too close to top edge
    label = node.node_id
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    lx = cx - tw // 2
    if cy - r - th - 8 < 35:
        ly = cy + r + 5
    else:
        ly = cy - r - th - 8
    draw.rectangle([lx - 4, ly - 2, lx + tw + 4, ly + th + 2], fill=(255, 255, 255))
    draw.text((lx, ly), label, fill=LABEL_COLOR, font=font)


def get_segment_points(seg, nodes_dict):
    fn = nodes_dict[seg.from_node]
    tn = nodes_dict[seg.to_node]
    all_grid = [(fn.grid_x, fn.grid_y)]
    all_grid.extend(seg.waypoints)
    all_grid.append((tn.grid_x, tn.grid_y))
    return [grid_to_px(gx, gy) for gx, gy in all_grid]


def _point_on_segment(px, py, p1, p2, tol=30):
    x1, y1 = p1
    x2, y2 = p2
    if not (min(x1, x2) - tol <= px <= max(x1, x2) + tol and
            min(y1, y2) - tol <= py <= max(y1, y2) + tol):
        return False
    dx, dy = x2 - x1, y2 - y1
    length = math.sqrt(dx * dx + dy * dy)
    if length < 1:
        return False
    dist = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / length
    return dist < tol


def draw_pipe_with_gaps(draw, points, color, gap_centers, width=PIPE_WIDTH):
    """Draw pipe, leaving gaps at crossover points (for the UNDER pipe)."""
    for i in range(len(points) - 1):
        p1, p2 = points[i], points[i + 1]
        drawn = False
        for gcx, gcy in gap_centers:
            if _point_on_segment(gcx, gcy, p1, p2, tol=GRID_STEP // 2):
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                length = math.sqrt(dx * dx + dy * dy)
                if length < 1:
                    continue
                if abs(dx) > abs(dy):
                    t = (gcx - p1[0]) / dx
                else:
                    t = (gcy - p1[1]) / dy
                t = max(0, min(1, t))
                gap_half = CROSSOVER_GAP / length
                t1 = max(0, t - gap_half)
                t2 = min(1, t + gap_half)
                mid1 = (int(p1[0] + t1 * dx), int(p1[1] + t1 * dy))
                mid2 = (int(p1[0] + t2 * dx), int(p1[1] + t2 * dy))
                if t1 > 0.01:
                    draw.line([p1, mid1], fill=color, width=width)
                if t2 < 0.99:
                    draw.line([mid2, p2], fill=color, width=width)
                drawn = True
                break
        if not drawn:
            draw.line([p1, p2], fill=color, width=width)


def draw_crossover_bridge(draw, over_points, cross_px, color, width=PIPE_WIDTH):
    """Draw a small arc/bump for the OVER pipe at the crossover point."""
    cx, cy = cross_px
    for i in range(len(over_points) - 1):
        p1, p2 = over_points[i], over_points[i + 1]
        if _point_on_segment(cx, cy, p1, p2, tol=GRID_STEP // 2):
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = math.sqrt(dx * dx + dy * dy)
            if length < 1:
                continue
            ux, uy = dx / length, dy / length
            nx, ny = -uy, ux  # normal
            if abs(dx) > abs(dy):
                t = (cx - p1[0]) / dx if dx != 0 else 0.5
            else:
                t = (cy - p1[1]) / dy if dy != 0 else 0.5
            gap_half = CROSSOVER_GAP / length
            t1 = max(0, t - gap_half)
            t2 = min(1, t + gap_half)
            pt_before = (int(p1[0] + t1 * dx), int(p1[1] + t1 * dy))
            pt_after = (int(p1[0] + t2 * dx), int(p1[1] + t2 * dy))
            pt_mid = (int(cx + nx * 16), int(cy + ny * 16))
            draw.line([pt_before, pt_mid], fill=color, width=width)
            draw.line([pt_mid, pt_after], fill=color, width=width)
            break


def draw_flow_arrow(draw, p1, p2, color, t=0.65):
    x1, y1 = p1
    x2, y2 = p2
    mx = x1 + t * (x2 - x1)
    my = y1 + t * (y2 - y1)
    dx, dy = x2 - x1, y2 - y1
    length = math.sqrt(dx * dx + dy * dy)
    if length < 1:
        return
    ux, uy = dx / length, dy / length
    s = ARROW_SIZE
    tip = (mx + ux * s, my + uy * s)
    left = (mx - ux * s * 0.3 - uy * s * 0.65, my - uy * s * 0.3 + ux * s * 0.65)
    right = (mx - ux * s * 0.3 + uy * s * 0.65, my - uy * s * 0.3 - ux * s * 0.65)
    draw.polygon([tip, left, right], fill=color)


def draw_valve(draw, pos, state):
    """Draw valve as shape+color ONLY. No text — minimizes OCR reliance.
    Open: hollow green diamond (white fill, green border)
    Closed: solid red diamond (red fill, dark red border)
    """
    x, y = pos
    s = VALVE_SIZE
    pts = [(x, y - s), (x + s, y), (x, y + s), (x - s, y)]
    if state == "open":
        draw.polygon(pts, fill=VALVE_OPEN_FILL, outline=VALVE_OPEN_OUTLINE, width=3)
    else:
        draw.polygon(pts, fill=VALVE_CLOSED_FILL, outline=VALVE_CLOSED_OUTLINE, width=3)


def draw_legend(draw, fluids_used, font, font_sm):
    lx = IMG_SIZE - 210
    ly = IMG_SIZE - 95 - len(fluids_used) * 26
    lw, lh = 200, len(fluids_used) * 26 + 84

    draw.rectangle([lx, ly, lx + lw, ly + lh], fill=LEGEND_BG, outline=(100, 100, 100), width=2)
    draw.text((lx + 10, ly + 6), "FLUID LEGEND", fill=LABEL_COLOR, font=font_sm)
    draw.line([(lx + 5, ly + 22), (lx + lw - 5, ly + 22)], fill=(160, 160, 160), width=1)

    for i, fluid in enumerate(sorted(fluids_used)):
        row_y = ly + 28 + i * 26
        color = FLUID_COLORS[fluid]
        draw.rectangle([lx + 10, row_y + 2, lx + 44, row_y + 16], fill=color, outline=(60, 60, 60))
        draw.text((lx + 52, row_y), fluid.upper(), fill=LABEL_COLOR, font=font_sm)

    # Valve key
    vky = ly + 28 + len(fluids_used) * 26 + 6
    draw.line([(lx + 5, vky - 4), (lx + lw - 5, vky - 4)], fill=(160, 160, 160), width=1)
    draw.text((lx + 10, vky), "VALVE KEY", fill=LABEL_COLOR, font=font_sm)
    # Open valve symbol
    vy1 = vky + 20
    s = 8
    pts_o = [(lx + 20, vy1 - s), (lx + 20 + s, vy1), (lx + 20, vy1 + s), (lx + 20 - s, vy1)]
    draw.polygon(pts_o, fill=VALVE_OPEN_FILL, outline=VALVE_OPEN_OUTLINE, width=2)
    draw.text((lx + 36, vy1 - 7), "= OPEN", fill=LABEL_COLOR, font=font_sm)
    # Closed valve symbol
    vy2 = vy1 + 22
    pts_c = [(lx + 20, vy2 - s), (lx + 20 + s, vy2), (lx + 20, vy2 + s), (lx + 20 - s, vy2)]
    draw.polygon(pts_c, fill=VALVE_CLOSED_FILL, outline=VALVE_CLOSED_OUTLINE, width=2)
    draw.text((lx + 36, vy2 - 7), "= CLOSED", fill=LABEL_COLOR, font=font_sm)


def render_diagram(diagram, output_path):
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), BG_COLOR)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except:
        font = ImageFont.load_default()
        font_sm = font
        font_title = font

    draw_grid(draw)

    # Title centered
    title = f"PIPE NETWORK \u2014 {diagram.diagram_id.upper()}"
    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((IMG_SIZE - tb[2] + tb[0]) // 2, 12), title, fill=LABEL_COLOR, font=font_title)

    nodes_dict = {n.node_id: n for n in diagram.nodes}

    # Build crossover lookup
    under_gaps = {}  # seg_id -> [(px, py)]
    over_info = {}
    for co in diagram.crossovers:
        px, py = grid_to_px(co.grid_x, co.grid_y)
        under_gaps.setdefault(co.under_seg, []).append((px, py))
        over_info.setdefault(co.over_seg, []).append((px, py))

    over_segs = set(co.over_seg for co in diagram.crossovers)

    # Pass 1: draw non-over pipes (and under pipes with gaps)
    for seg in diagram.pipes:
        if seg.seg_id in over_segs:
            continue
        points = get_segment_points(seg, nodes_dict)
        color = FLUID_COLORS[seg.fluid]
        gaps = under_gaps.get(seg.seg_id, [])
        if gaps:
            draw_pipe_with_gaps(draw, points, color, gaps)
        else:
            for i in range(len(points) - 1):
                draw.line([points[i], points[i + 1]], fill=color, width=PIPE_WIDTH)
        # Flow arrows
        for i in range(len(points) - 1):
            dist = math.sqrt((points[i+1][0]-points[i][0])**2 + (points[i+1][1]-points[i][1])**2)
            if dist > GRID_STEP * 0.8:
                draw_flow_arrow(draw, points[i], points[i + 1], color)

    # Pass 2: draw over pipes + bridges
    for seg in diagram.pipes:
        if seg.seg_id not in over_segs:
            continue
        points = get_segment_points(seg, nodes_dict)
        color = FLUID_COLORS[seg.fluid]
        for i in range(len(points) - 1):
            draw.line([points[i], points[i + 1]], fill=color, width=PIPE_WIDTH)
        for co_px in over_info.get(seg.seg_id, []):
            draw_crossover_bridge(draw, points, co_px, color)
        for i in range(len(points) - 1):
            dist = math.sqrt((points[i+1][0]-points[i][0])**2 + (points[i+1][1]-points[i][1])**2)
            if dist > GRID_STEP * 0.8:
                draw_flow_arrow(draw, points[i], points[i + 1], color)

    # Draw valves (shape+color only, no text)
    for seg in diagram.pipes:
        points = get_segment_points(seg, nodes_dict)
        for valve in seg.valves:
            total_len = 0
            seg_lens = []
            for i in range(len(points) - 1):
                d = math.sqrt((points[i+1][0]-points[i][0])**2 + (points[i+1][1]-points[i][1])**2)
                seg_lens.append(d)
                total_len += d
            target = valve.position * total_len
            accum = 0
            for i, sl in enumerate(seg_lens):
                if accum + sl >= target:
                    t = (target - accum) / sl if sl > 0 else 0
                    vx = int(points[i][0] + t * (points[i+1][0] - points[i][0]))
                    vy = int(points[i][1] + t * (points[i+1][1] - points[i][1]))
                    draw_valve(draw, (vx, vy), valve.state)
                    break
                accum += sl

    # Draw nodes on top
    for node in diagram.nodes:
        draw_node(draw, node, font, font_sm)

    # Legend
    fluids_used = set(seg.fluid for seg in diagram.pipes)
    draw_legend(draw, fluids_used, font, font_sm)

    # Subtle noise for realism
    arr = np.array(img)
    noise = np.random.RandomState(hash(diagram.diagram_id) % 2**31).randint(-2, 3, arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    img.save(output_path, quality=95)


# ============================================================
# DIAGRAM DEFINITIONS (fixed seed, deterministic)
# ============================================================

def make_diagram_01():
    """Simple: 4 nodes, 3 pipes, 3 valves, 0 crossovers."""
    nodes = [
        Node("T1", "tank", 1, 2),
        Node("P1", "pump", 4, 2),
        Node("M1", "mixer", 7, 2),
        Node("D1", "drain", 7, 6),
    ]
    pipes = [
        PipeSegment("S01", "T1", "P1", "water", [],
                     [Valve("V01", "open", 0.5)]),
        PipeSegment("S02", "P1", "M1", "water", [],
                     [Valve("V02", "open", 0.5)]),
        PipeSegment("S03", "M1", "D1", "coolant", [],
                     [Valve("V03", "closed", 0.5)]),
    ]
    return Diagram("net_01", nodes, pipes)


def make_diagram_02():
    """Medium: 6 nodes, 5 pipes, 4 valves, 0 crossovers."""
    nodes = [
        Node("T1", "tank", 1, 1),
        Node("T2", "tank", 1, 5),
        Node("P1", "pump", 4, 1),
        Node("M1", "mixer", 4, 5),
        Node("P2", "pump", 7, 3),
        Node("D1", "drain", 8, 7),
    ]
    pipes = [
        PipeSegment("S01", "T1", "P1", "water", [],
                     [Valve("V01", "open", 0.5)]),
        PipeSegment("S02", "P1", "P2", "water", [(7, 1)],
                     [Valve("V02", "open", 0.4)]),
        PipeSegment("S03", "T2", "M1", "steam", [],
                     [Valve("V03", "open", 0.5)]),
        PipeSegment("S04", "M1", "P2", "steam", [(4, 3)],
                     [Valve("V04", "closed", 0.5)]),
        PipeSegment("S05", "P2", "D1", "coolant", [(8, 3)], []),
    ]
    return Diagram("net_02", nodes, pipes)


def make_diagram_03():
    """Complex: 6 nodes, 4 pipes, 5 valves, 2 crossovers."""
    nodes = [
        Node("T1", "tank", 1, 1),
        Node("T2", "tank", 8, 1),
        Node("P1", "pump", 1, 7),
        Node("M1", "mixer", 8, 7),
        Node("T3", "tank", 5, 1),
        Node("D1", "drain", 5, 7),
    ]
    pipes = [
        PipeSegment("S01", "T1", "M1", "water", [(1, 4), (8, 4)],
                     [Valve("V01", "open", 0.25)]),
        PipeSegment("S02", "T3", "D1", "fuel", [],
                     [Valve("V02", "closed", 0.45)]),
        PipeSegment("S03", "T2", "P1", "steam", [(8, 2), (1, 2)],
                     [Valve("V03", "open", 0.4), Valve("V04", "closed", 0.7)]),
        PipeSegment("S04", "P1", "D1", "coolant", [],
                     [Valve("V05", "open", 0.5)]),
    ]
    crossovers = [
        Crossover("X01", "S01", "S02", 5, 4),
        Crossover("X02", "S03", "S02", 5, 2),
    ]
    return Diagram("net_03", nodes, pipes, crossovers)


def make_diagram_04():
    """Dense: 8 nodes, 9 pipes, 8 valves, 1 crossover. All 6 fluid types."""
    nodes = [
        Node("T1", "tank", 0, 0),
        Node("T2", "tank", 4, 0),
        Node("T3", "tank", 8, 0),
        Node("P1", "pump", 0, 4),
        Node("M1", "mixer", 4, 4),
        Node("P2", "pump", 8, 4),
        Node("D1", "drain", 2, 8),
        Node("D2", "drain", 6, 8),
    ]
    pipes = [
        PipeSegment("S01", "T1", "P1", "water", [],
                     [Valve("V01", "open", 0.5)]),
        PipeSegment("S02", "T2", "M1", "fuel", [],
                     [Valve("V02", "open", 0.5)]),
        PipeSegment("S03", "T3", "P2", "steam", [],
                     [Valve("V03", "closed", 0.5)]),
        PipeSegment("S04", "P1", "M1", "water", [],
                     [Valve("V04", "open", 0.5)]),
        PipeSegment("S05", "M1", "P2", "chemical", [],
                     [Valve("V05", "open", 0.5)]),
        PipeSegment("S06", "P1", "D2", "coolant", [(0, 8)], []),
        PipeSegment("S07", "P2", "D1", "gas", [(8, 8)],
                     [Valve("V06", "closed", 0.3)]),
        PipeSegment("S08", "M1", "D1", "fuel", [(4, 8)],
                     [Valve("V07", "open", 0.4)]),
        PipeSegment("S09", "T2", "D2", "chemical", [(4, 6), (6, 6)],
                     [Valve("V08", "closed", 0.2)]),
    ]
    crossovers = [
        Crossover("X01", "S06", "S08", 4, 8),
    ]
    return Diagram("net_04", nodes, pipes, crossovers)


def make_diagram_05():
    """Expert: 9 nodes, 10 pipes, 9 valves, 2 crossovers."""
    nodes = [
        Node("T1", "tank", 1, 0),
        Node("T2", "tank", 5, 0),
        Node("T3", "tank", 9, 0),
        Node("P1", "pump", 0, 3),
        Node("M1", "mixer", 3, 3),
        Node("M2", "mixer", 6, 3),
        Node("P2", "pump", 9, 3),
        Node("D1", "drain", 2, 7),
        Node("D2", "drain", 7, 7),
    ]
    pipes = [
        PipeSegment("S01", "T1", "M1", "water", [(1, 3)],
                     [Valve("V01", "open", 0.4)]),
        PipeSegment("S02", "T2", "M1", "fuel", [(5, 3)],
                     [Valve("V02", "open", 0.4)]),
        PipeSegment("S03", "T2", "M2", "fuel", [(5, 2), (6, 2)],
                     [Valve("V03", "closed", 0.5)]),
        PipeSegment("S04", "T3", "P2", "steam", [(9, 3)],
                     [Valve("V04", "open", 0.5)]),
        PipeSegment("S05", "P1", "M1", "coolant", [],
                     [Valve("V05", "open", 0.5)]),
        PipeSegment("S06", "M1", "M2", "chemical", [],
                     [Valve("V06", "open", 0.5)]),
        PipeSegment("S07", "M2", "P2", "gas", [],
                     [Valve("V07", "closed", 0.5)]),
        PipeSegment("S08", "M1", "D1", "water", [(3, 7)], []),
        PipeSegment("S09", "M2", "D2", "chemical", [(6, 7)],
                     [Valve("V08", "open", 0.5)]),
        PipeSegment("S10", "P1", "D2", "steam", [(0, 5), (7, 5)],
                     [Valve("V09", "closed", 0.6)]),
    ]
    crossovers = [
        Crossover("X01", "S10", "S08", 3, 5),
        Crossover("X02", "S10", "S09", 6, 5),
    ]
    return Diagram("net_05", nodes, pipes, crossovers)


# ============================================================
# GOLDEN OUTPUT GENERATORS
# ============================================================

def compute_reachable(diagram):
    """BFS reachability through open-valve segments only. Uses canonical node IDs."""
    cmap = {n.node_id: n.canonical_id for n in diagram.nodes}

    adj = {}
    for seg in diagram.pipes:
        if all(v.state == "open" for v in seg.valves):
            cf = cmap[seg.from_node]
            ct = cmap[seg.to_node]
            adj.setdefault(cf, set()).add(ct)
            adj.setdefault(ct, set()).add(cf)

    reachable = {}
    for node in diagram.nodes:
        cid = node.canonical_id
        visited = set()
        queue = [cid]
        while queue:
            cur = queue.pop(0)
            if cur in visited:
                continue
            visited.add(cur)
            for nb in adj.get(cur, []):
                if nb not in visited:
                    queue.append(nb)
        visited.discard(cid)
        reachable[cid] = sorted(visited)
    return reachable


def generate_dot(diagram):
    """Generate DOT format graph representation using canonical node IDs."""
    # Build mapping from display ID → canonical ID
    cmap = {n.node_id: n.canonical_id for n in diagram.nodes}

    lines = [f'graph {diagram.diagram_id} {{']
    lines.append('  // Node declarations (canonical ID = type_gridX_gridY)')
    for n in diagram.nodes:
        lines.append(f'  {n.canonical_id} [type="{n.node_type}", grid_x={n.grid_x}, grid_y={n.grid_y}];')
    lines.append('')
    lines.append('  // Pipe segments (edges)')
    for seg in diagram.pipes:
        valve_str = ",".join(f"{v.valve_id}:{v.state}" for v in seg.valves) if seg.valves else "none"
        passable = "true" if all(v.state == "open" for v in seg.valves) else "false"
        lines.append(f'  {cmap[seg.from_node]} -- {cmap[seg.to_node]} [id="{seg.seg_id}", '
                     f'fluid="{seg.fluid}", valves="{valve_str}", passable={passable}];')
    if diagram.crossovers:
        lines.append('')
        lines.append('  // Crossovers (visual crossings, NOT connections)')
        for co in diagram.crossovers:
            lines.append(f'  // {co.cross_id}: {co.over_seg} passes OVER {co.under_seg} '
                        f'at grid ({co.grid_x},{co.grid_y})')
    lines.append('}')
    return '\n'.join(lines)


def build_golden(diagrams):
    """Build golden DOT files and reachability JSON."""
    dot_files = {}
    reach_data = {"networks": []}

    for diag in diagrams:
        dot_files[diag.diagram_id] = generate_dot(diag)

        reachable = compute_reachable(diag)
        fluid_summary = {}
        for seg in diag.pipes:
            fluid_summary[seg.fluid] = fluid_summary.get(seg.fluid, 0) + 1

        cmap = {n.node_id: n.canonical_id for n in diag.nodes}

        open_adj = {}
        for seg in diag.pipes:
            if all(v.state == "open" for v in seg.valves):
                open_adj.setdefault(cmap[seg.from_node], []).append(cmap[seg.to_node])
                open_adj.setdefault(cmap[seg.to_node], []).append(cmap[seg.from_node])
        isolated = sorted(n.canonical_id for n in diag.nodes if n.canonical_id not in open_adj)

        open_count = sum(1 for seg in diag.pipes for v in seg.valves if v.state == "open")
        closed_count = sum(1 for seg in diag.pipes for v in seg.valves if v.state == "closed")

        reach_data["networks"].append({
            "network_id": diag.diagram_id,
            "node_count": len(diag.nodes),
            "pipe_count": len(diag.pipes),
            "valve_count": sum(len(seg.valves) for seg in diag.pipes),
            "crossover_count": len(diag.crossovers),
            "open_valve_count": open_count,
            "closed_valve_count": closed_count,
            "fluid_summary": fluid_summary,
            "reachability": reachable,
            "isolated_nodes": isolated,
        })

    return dot_files, reach_data


def main():
    data_dir = Path("/home/claude/pipe-network-trace/environment/data")
    sol_dir = Path("/home/claude/pipe-network-trace/tests/solution")

    diagrams = [
        make_diagram_01(),
        make_diagram_02(),
        make_diagram_03(),
        make_diagram_04(),
        make_diagram_05(),
    ]

    # Generate images
    for diag in diagrams:
        out = data_dir / f"{diag.diagram_id}.png"
        print(f"Rendering {diag.diagram_id}...")
        render_diagram(diag, str(out))

    # Generate golden outputs
    dot_files, reach_data = build_golden(diagrams)

    for name, dot_content in dot_files.items():
        dot_path = sol_dir / f"{name}.dot"
        dot_path.write_text(dot_content)
        print(f"DOT: {dot_path}")

    reach_path = sol_dir / "reachability.json"
    reach_path.write_text(json.dumps(reach_data, indent=2))
    print(f"Reachability: {reach_path}")

    # Summary
    for net in reach_data["networks"]:
        print(f"\n{net['network_id']}: {net['node_count']}N {net['pipe_count']}P "
              f"{net['valve_count']}V {net['crossover_count']}X | "
              f"open={net['open_valve_count']} closed={net['closed_valve_count']} | "
              f"isolated={net['isolated_nodes']}")


if __name__ == "__main__":
    main()
