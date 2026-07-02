#!/usr/bin/env python3
"""Render the poly avatar to a PNG without launching the GUI.

Usage: uv run python render_poly.py [output.png] [yaw_degrees]
"""
import math
import sys
from PIL import Image, ImageDraw


def shade_hex(hex_color: str, brightness: float) -> tuple:
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = min(255, int(r * brightness))
    g = min(255, int(g * brightness))
    b = min(255, int(b * brightness))
    return (r, g, b)


def build_mesh():
    """Build the low-poly head mesh via shared module."""
    from cohost.mesh import build_poly_mesh
    V, F, idx = build_poly_mesh()
    return V, F, idx.get('clip_faces', set()), idx.get('face_layers', {})


# Feature faces get a sort bias per draw layer so they always paint above
# the head shell beneath them (mesh units; must match gui.py).
LAYER_SORT_EPS = 2.5

# Directional light (towards the light): upper-left-front, normalized.
_L = (-0.35, -0.5, 0.79)


def render(outpath="poly_preview.png", yaw_deg=0, pitch_deg=0, size=400):
    V, F, clip_faces, face_layers = build_mesh()
    img = Image.new("RGB", (size, size), (0x1a, 0x1a, 0x2a))
    draw = ImageDraw.Draw(img)

    # Background polys
    S = size
    draw.polygon([(0, 0), (S, 0), (S, S * 0.6)], fill=(0x2a, 0x2a, 0x3a))
    draw.polygon([(0, 0), (S, S * 0.6), (0, S * 0.45)], fill=(0x25, 0x25, 0x35))
    draw.polygon([(0, S * 0.45), (S, S * 0.6), (S, S)], fill=(0x1e, 0x1e, 0x30))
    draw.polygon([(0, S * 0.45), (S, S), (0, S)], fill=(0x1a, 0x1a, 0x2a))

    cx = size // 2
    cy = size // 2 + 5

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)

    rotated = []
    for x, y, z in V:
        rx = x * cos_y + z * sin_y
        rz = -x * sin_y + z * cos_y
        ry = y * cos_p - rz * sin_p
        rz2 = y * sin_p + rz * cos_p
        rotated.append((rx, ry, rz2))

    fov = 300.0
    projected = []
    for x, y, z in rotated:
        s = fov / (fov - z)
        projected.append((cx + x * s, cy + y * s))

    draw_list = []
    for fi, (indices, color) in enumerate(F):
        avg_z = sum(rotated[i][2] for i in indices) / len(indices)
        v0, v1, v2 = rotated[indices[0]], rotated[indices[1]], rotated[indices[2]]
        ex1 = v1[0] - v0[0]; ey1 = v1[1] - v0[1]; ez1 = v1[2] - v0[2]
        ex2 = v2[0] - v0[0]; ey2 = v2[1] - v0[1]; ez2 = v2[2] - v0[2]
        nx = ey1 * ez2 - ez1 * ey2
        ny = ez1 * ex2 - ex1 * ez2
        nz = ex1 * ey2 - ey1 * ex2
        nm = math.sqrt(nx * nx + ny * ny + nz * nz)
        nz_n = nz / nm if nm > 0 else 0
        diffuse = 0.0
        if nm > 0:
            diffuse = max(0.0, (nx * _L[0] + ny * _L[1] + nz * _L[2]) / nm)
        sort_z = avg_z + LAYER_SORT_EPS * face_layers.get(fi, 0)
        draw_list.append((sort_z, indices, color, nz_n, diffuse, fi))

    draw_list.sort(key=lambda f: f[0])

    for _, indices, color, nz_n, diffuse, fi in draw_list:
        if nz_n < 0:
            continue  # backface cull
        # Edge-clip surface features near the head silhouette
        if fi in clip_faces:
            cx_r = sum(rotated[i][0] for i in indices) / len(indices)
            cz_r = sum(rotated[i][2] for i in indices) / len(indices)
            d_xz = math.sqrt(cx_r * cx_r + cz_r * cz_r)
            if d_xz > 1 and cz_r / d_xz < 0.25:
                continue
        pts = [projected[i] for i in indices]
        if len(pts) < 3:
            continue
        bright = 0.45 + 0.62 * diffuse
        bright += ((fi * 7 + 3) % 13 - 6) * 0.01
        bright = max(0.2, min(1.0, bright))
        fill = shade_hex(color, bright)
        draw.polygon(pts, fill=fill, outline=fill)

    img.save(outpath)
    print(f"Saved {outpath} ({size}x{size})")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "poly_preview.png"
    yaw = float(sys.argv[2]) if len(sys.argv) > 2 else 0
    pitch = float(sys.argv[3]) if len(sys.argv) > 3 else 0
    render(out, yaw, pitch)
