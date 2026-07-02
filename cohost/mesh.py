"""Shared low-poly 3D head mesh builder (no GUI dependencies)."""
import math


def _interp_radius(ring_ys, ring_rs, y_unscaled):
    """Interpolate head radius at an unscaled y coordinate."""
    if y_unscaled <= ring_ys[0]:
        return ring_rs[0]
    if y_unscaled >= ring_ys[-1]:
        return ring_rs[-1]
    for i in range(len(ring_ys) - 1):
        if ring_ys[i] <= y_unscaled <= ring_ys[i + 1]:
            t = (y_unscaled - ring_ys[i]) / (ring_ys[i + 1] - ring_ys[i])
            return ring_rs[i] + t * (ring_rs[i + 1] - ring_rs[i])
    return ring_rs[-1]


def _surface_point(ring_ys, ring_rs, S, x, y, offset=0):
    """Project (x, y) onto head surface and offset along surface normal.

    The offset is applied radially outward (along the xz-plane normal),
    so features at the side of the head push sideways, not forward.
    Returns (x_out, y, z_out).
    """
    r = _interp_radius(ring_ys, ring_rs, y / S)
    sr = S * r
    x_c = max(-sr * 0.97, min(sr * 0.97, x))
    z = math.sqrt(max(0, sr * sr - x_c * x_c))
    if offset != 0:
        norm = math.sqrt(x_c * x_c + z * z)
        if norm > 0:
            x_c += offset * x_c / norm
            z += offset * z / norm
    return x_c, y, z


def _add_surface_quad(V, F, ring_ys, ring_rs, S,
                      cx, cy, hw, hh, offset, color):
    """Add a single quad following head curvature. Returns (start, 4)."""
    start = len(V)
    for x, y in [(cx - hw, cy - hh), (cx + hw, cy - hh),
                  (cx + hw, cy + hh), (cx - hw, cy + hh)]:
        xo, yo, zo = _surface_point(ring_ys, ring_rs, S, x, y, offset)
        V.append([xo, yo, zo])
    F.append(([start, start + 1, start + 3], color))
    F.append(([start + 1, start + 2, start + 3], color))
    return start, 4


def _add_surface_grid(V, F, ring_ys, ring_rs, S,
                      cx, cy, hw, hh, offset, color, nx=3, ny=3):
    """Add a subdivided quad following head curvature.

    Offset is along the surface normal. Each sub-quad sorts
    independently in painter's algorithm.
    Returns (start_vertex_index, total_vertex_count).
    """
    start = len(V)
    for iy in range(ny + 1):
        y = cy - hh + 2 * hh * iy / ny
        for ix in range(nx + 1):
            x = cx - hw + 2 * hw * ix / nx
            xo, yo, zo = _surface_point(ring_ys, ring_rs, S, x, y, offset)
            V.append([xo, yo, zo])
    stride = nx + 1
    for iy in range(ny):
        for ix in range(nx):
            tl = start + iy * stride + ix
            tr = tl + 1
            bl = tl + stride
            br = bl + 1
            F.append(([tl, tr, bl], color))
            F.append(([tr, br, bl], color))
    return start, (nx + 1) * (ny + 1)


def build_poly_mesh():
    """Build the low-poly 3D head mesh with baseball cap.

    Returns (verts, faces, anim_indices) where:
      verts: list of [x, y, z]
      faces: list of ([idx...], color_hex)
      anim_indices: dict with eye_starts, pupil_starts,
                    highlight_starts, mouth_start, eye_y,
                    and *_vcounts for subdivided features
    """
    V = []   # [x, y, z]
    F = []   # ([indices], color_hex)
    S = 1.4

    # Softer, warmer palette
    SKIN = "#f2cba8"
    SKIN_SIDE = "#e4b898"
    CAP = "#3366cc"
    CAP_DARK = "#2855aa"
    CAP_BRIM = "#1e4890"
    SCLERA = "#f5f5ff"
    PUPIL = "#1a1a2e"
    MOUTH = "#c06068"
    COLLAR = "#5a5a6a"
    HAIR = "#3a2a3e"
    HAIR_HI = "#4d3854"
    N = 12

    # --- Head rings ---
    ring_ys = [-26, -16, -6, 4, 14, 22, 28]
    ring_rs = [30,   40,  44, 44, 40, 32, 16]
    starts = []
    for y, r in zip(ring_ys, ring_rs):
        starts.append(len(V))
        for i in range(N):
            a = 2 * math.pi * i / N
            V.append([S * r * math.sin(a), S * y, S * r * math.cos(a)])

    # Nose peak — subtle forward bump in mesh
    nose_peak = len(V)
    V.append([0, S * 6, S * 46])
    nose_ring = 3
    nose_front = {0, N - 1}

    for ri in range(len(ring_ys) - 1):
        s1, s2 = starts[ri], starts[ri + 1]
        for i in range(N):
            front = i in (0, 1, N - 2, N - 1)
            side = i in (2, 3, N - 4, N - 3)
            back = i in range(4, N - 3)
            if ri == 0:
                color = SKIN if front else (HAIR if back else HAIR_HI)
            elif back:
                color = SKIN_SIDE
            elif ri >= 5:
                color = SKIN_SIDE if side else SKIN
            elif side:
                color = SKIN_SIDE
            else:
                color = SKIN

            a = s1 + i
            b = s1 + (i + 1) % N
            c_ = s2 + (i + 1) % N
            d = s2 + i

            if ri == nose_ring and i in nose_front:
                F.append(([a, b, nose_peak], SKIN))
                F.append(([b, c_, nose_peak], SKIN))
                F.append(([c_, d, nose_peak], SKIN))
            else:
                F.append(([a, b, d], color))
                F.append(([b, c_, d], color))

    # Chin cap
    chin = len(V)
    V.append([0, S * (ring_ys[-1] + 4), 0])
    for i in range(N):
        front = i in (0, 1, N - 2, N - 1)
        color = SKIN if front else SKIN_SIDE
        F.append(([chin, starts[-1] + (i + 1) % N, starts[-1] + i], color))

    # --- Baseball cap dome ---
    cap_ys = [-54, -50, -45, -40, -35, -30, -26]
    cap_rs = [8,   18,  28,  34,  38,  42,  38]
    cap_starts = []
    for y, r in zip(cap_ys, cap_rs):
        cap_starts.append(len(V))
        for i in range(N):
            a = 2 * math.pi * i / N
            V.append([S * r * math.sin(a), S * y, S * r * math.cos(a)])

    cap_tc = len(V)
    V.append([0, S * (cap_ys[0] - 3), 0])
    for i in range(N):
        F.append(([cap_tc, cap_starts[0] + i,
                    cap_starts[0] + (i + 1) % N], CAP))

    for ri in range(len(cap_ys) - 1):
        s1, s2 = cap_starts[ri], cap_starts[ri + 1]
        for i in range(N):
            a = s1 + i; b = s1 + (i + 1) % N
            c_ = s2 + (i + 1) % N; d = s2 + i
            F.append(([a, b, d], CAP))
            F.append(([b, c_, d], CAP))

    s1, s2 = cap_starts[-1], starts[0]
    for i in range(N):
        a = s1 + i; b = s1 + (i + 1) % N
        c_ = s2 + (i + 1) % N; d = s2 + i
        F.append(([a, b, d], CAP_DARK))
        F.append(([b, c_, d], CAP_DARK))

    # --- Brim ---
    last_cap = cap_starts[-1]
    brim_anchor_is = [N - 2, N - 1, 0, 1, 2]
    brim_anchors = [last_cap + i for i in brim_anchor_is]
    cap_r_last = cap_rs[-1]
    brim_xs = []
    for ai in brim_anchor_is:
        a = 2 * math.pi * ai / N
        brim_xs.append(cap_r_last * math.sin(a))
    brim_mid = []
    brim_outer = []
    n_brim = len(brim_xs)
    for idx, x in enumerate(brim_xs):
        t = 1.0 - abs(idx - n_brim // 2) / (n_brim // 2)
        z_mid = 38 + 14 * t
        z_outer = 48 + 18 * t
        brim_mid.append(len(V))
        V.append([S * x, S * -28, S * z_mid])
        brim_outer.append(len(V))
        V.append([S * x * 0.65, S * -32, S * z_outer])
    for j in range(4):
        F.append(([brim_anchors[j], brim_mid[j], brim_mid[j + 1]], CAP))
        F.append(([brim_anchors[j], brim_mid[j + 1], brim_anchors[j + 1]], CAP))
    for j in range(4):
        F.append(([brim_mid[j], brim_outer[j], brim_outer[j + 1]], CAP_DARK))
        F.append(([brim_mid[j], brim_outer[j + 1], brim_mid[j + 1]], CAP_DARK))
    for j in range(4):
        F.append(([brim_anchors[j], brim_mid[j + 1], brim_mid[j]], CAP_BRIM))
        F.append(([brim_anchors[j], brim_anchors[j + 1], brim_mid[j + 1]], CAP_BRIM))
    for j in range(4):
        F.append(([brim_mid[j], brim_outer[j + 1], brim_outer[j]], CAP_BRIM))
        F.append(([brim_mid[j], brim_mid[j + 1], brim_outer[j + 1]], CAP_BRIM))

    # =================================================================
    # Facial features — subdivided grids on the head surface.
    # Tiny offsets avoid coplanar noise; the renderers sort features
    # into explicit draw layers (face_layers) so they never scramble
    # with the head mesh, and angle-based culling (clip_faces) hides
    # them near the head silhouette at steep viewing angles.
    # =================================================================
    clip_faces = set()   # face indices to edge-clip in renderers
    face_layers = {}     # face index -> draw layer (0 = head shell)

    def _set_layer(fi0, layer):
        for fi in range(fi0, len(F)):
            face_layers[fi] = layer


    ey = S * 2   # eye center y
    eye_starts = []
    eye_vcounts = []
    pupil_starts = []
    pupil_vcounts = []
    highlight_starts = []
    highlight_vcounts = []

    for ex in (S * -15, S * 15):
        # Sclera — 5x4 grid, very small offset
        fi0 = len(F)
        es, en = _add_surface_grid(V, F, ring_ys, ring_rs, S,
                                   ex, ey, S * 9, S * 7, 0.3,
                                   SCLERA, nx=5, ny=4)
        clip_faces.update(range(fi0, len(F)))
        _set_layer(fi0, 1)
        eye_starts.append(es)
        eye_vcounts.append(en)

        # Pupil — 3x3 grid
        fi0 = len(F)
        ps, pn = _add_surface_grid(V, F, ring_ys, ring_rs, S,
                                   ex, ey, S * 4, S * 4, 0.5,
                                   PUPIL, nx=3, ny=3)
        clip_faces.update(range(fi0, len(F)))
        _set_layer(fi0, 2)
        pupil_starts.append(ps)
        pupil_vcounts.append(pn)

        # Main highlight — single quad (small enough)
        fi0 = len(F)
        hs, hn = _add_surface_quad(V, F, ring_ys, ring_rs, S,
                                   ex + S * 3.75, ey - S * 2.75,
                                   S * 2.25, S * 1.75, 0.7, "#ffffff")
        clip_faces.update(range(fi0, len(F)))
        _set_layer(fi0, 3)
        highlight_starts.append(hs)
        highlight_vcounts.append(hn)

        # Secondary sparkle — single quad (tiny)
        fi0 = len(F)
        ss, sn = _add_surface_quad(V, F, ring_ys, ring_rs, S,
                                   ex - S * 3, ey + S * 2,
                                   S * 1, S * 1, 0.7, "#ffffff")
        clip_faces.update(range(fi0, len(F)))
        _set_layer(fi0, 3)
        highlight_starts.append(ss)
        highlight_vcounts.append(sn)

    # --- Eyebrows — thick, slightly angled ---
    BROW = "#4a3a4e"
    for side in (-1, 1):
        fi0 = len(F)
        bs = len(V)
        corners = [(S * side * 23, S * -9), (S * side * 7, S * -12),
                   (S * side * 7, S * -7), (S * side * 23, S * -5)]
        if side > 0:
            corners.reverse()  # keep screen-clockwise winding when mirrored
        for x, y in corners:
            xo, yo, zo = _surface_point(ring_ys, ring_rs, S, x, y, 0.4)
            V.append([xo, yo, zo])
        F.append(([bs, bs + 1, bs + 3], BROW))
        F.append(([bs + 1, bs + 2, bs + 3], BROW))
        clip_faces.update(range(fi0, len(F)))
        _set_layer(fi0, 1)

    # --- Mouth (single quad — animation needs specific vert indices) ---
    fi0 = len(F)
    ms = len(V)
    for x, y in [(S * -8, S * 16), (S * 8, S * 16),
                  (S * 6, S * 20), (S * -6, S * 20)]:
        xo, yo, zo = _surface_point(ring_ys, ring_rs, S, x, y, 0.4)
        V.append([xo, yo, zo])
    F.append(([ms, ms + 1, ms + 3], MOUTH))
    F.append(([ms + 1, ms + 2, ms + 3], MOUTH))
    clip_faces.update(range(fi0, len(F)))
    _set_layer(fi0, 1)

    # Small nose bump
    fi0 = len(F)
    ns = len(V)
    for x, y in [(S * -3, S * 8), (S * 3, S * 8), (0, S * 5)]:
        xo, yo, zo = _surface_point(ring_ys, ring_rs, S, x, y, 1.0)
        V.append([xo, yo, zo])
    F.append(([ns, ns + 1, ns + 2], SKIN))
    F.append(([ns, ns + 2, ns + 1], SKIN_SIDE))
    _set_layer(fi0, 1)

    # Rosy cheek blush
    BLUSH = "#e89898"
    for side in (-1, 1):
        fi0 = len(F)
        _add_surface_quad(V, F, ring_ys, ring_rs, S,
                          S * side * 20, S * 12,
                          S * 5, S * 3, 0.3, BLUSH)
        clip_faces.update(range(fi0, len(F)))
        _set_layer(fi0, 1)

    # --- Neck ---
    nk = len(V)
    V.append([S * -12, S * 28, S * 14])
    V.append([S * 12,  S * 28, S * 14])
    V.append([S * 12,  S * 42, S * 14])
    V.append([S * -12, S * 42, S * 14])
    F.append(([nk, nk + 1, nk + 3], SKIN_SIDE))
    F.append(([nk + 1, nk + 2, nk + 3], SKIN_SIDE))

    # --- Collar ---
    cl = len(V)
    V.append([S * -24, S * 38, S * 13])
    V.append([0,        S * 46, S * 13])
    V.append([S * 24,  S * 38, S * 13])
    V.append([S * 24,  S * 48, S * 13])
    V.append([S * -24, S * 48, S * 13])
    F.append(([cl, cl + 1, cl + 4], COLLAR))
    F.append(([cl + 1, cl + 2, cl + 3], COLLAR))

    anim_indices = {
        'eye_starts': eye_starts,
        'eye_vcounts': eye_vcounts,
        'pupil_starts': pupil_starts,
        'pupil_vcounts': pupil_vcounts,
        'highlight_starts': highlight_starts,
        'highlight_vcounts': highlight_vcounts,
        'mouth_start': ms,
        'eye_y': ey,
        'clip_faces': clip_faces,
        'face_layers': face_layers,
    }
    return V, F, anim_indices
