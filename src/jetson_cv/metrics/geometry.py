"""Geometric primitives: box IoU and (convex) polygon IoU.

Polygon IoU uses Sutherland-Hodgman clipping; exact for convex polygons and
for rectangles expressed as polygons (the golden-test case). Non-convex
inputs raise ValueError rather than returning a silently wrong value.
"""

from __future__ import annotations


def box_iou(a, b):
    """a, b: (x1, y1, x2, y2). Golden: (0,0,2,2)x(1,1,3,3) -> 1/7... see tests."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        raise ValueError("degenerate box")
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _signed_area(poly):
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def polygon_area(poly):
    if len(poly) < 3:
        raise ValueError("polygon needs >= 3 vertices")
    return abs(_signed_area(poly))


def _is_convex(poly):
    n = len(poly)
    sign = 0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        x3, y3 = poly[(i + 2) % n]
        cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        if cross != 0:
            cur = 1 if cross > 0 else -1
            if sign == 0:
                sign = cur
            elif sign != cur:
                return False
    return True


def _clip(poly, edge_a, edge_b):
    """Clip polygon against half-plane left of directed edge a->b (CCW subject)."""
    if not poly:
        return []
    out = []
    ex, ey = edge_b[0] - edge_a[0], edge_b[1] - edge_a[1]

    def inside(p):
        return ex * (p[1] - edge_a[1]) - ey * (p[0] - edge_a[0]) >= -1e-9

    def intersect(p1, p2):
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        denom = ex * dy - ey * dx
        if abs(denom) < 1e-12:
            return p1
        t = (ex * (p1[1] - edge_a[1]) - ey * (p1[0] - edge_a[0])) / denom
        return (p1[0] - t * dx, p1[1] - t * dy)

    prev = poly[-1]
    prev_in = inside(prev)
    for cur in poly:
        cur_in = inside(cur)
        if cur_in:
            if not prev_in:
                out.append(intersect(prev, cur))
            out.append(cur)
        elif prev_in:
            out.append(intersect(prev, cur))
        prev, prev_in = cur, cur_in
    return out


def polygon_iou(poly_a, poly_b):
    """IoU of two convex polygons (CCW or CW accepted)."""
    for name, p in (("A", poly_a), ("B", poly_b)):
        if len(p) < 3:
            raise ValueError("polygon %s needs >= 3 vertices" % name)
        if not _is_convex(p):
            raise ValueError("polygon %s is non-convex: NOT COMPARABLE" % name)
    a = list(poly_a)
    b = list(poly_b)
    if _signed_area(a) < 0:
        a = a[::-1]
    if _signed_area(b) < 0:
        b = b[::-1]
    inter_poly = list(a)
    for i in range(len(b)):
        inter_poly = _clip(inter_poly, b[i], b[(i + 1) % len(b)])
        if not inter_poly:
            break
    inter = abs(_signed_area(inter_poly)) if len(inter_poly) >= 3 else 0.0
    union = polygon_area(a) + polygon_area(b) - inter
    return inter / union if union > 0 else 0.0
