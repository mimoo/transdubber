"""Floating push-to-talk window using CustomTkinter."""
import asyncio
import math
import threading
import tkinter as tk

import customtkinter as ctk


# Color palette — high contrast dark theme
_BG = "#1e1e2e"          # window background (dark charcoal)
_SURFACE = "#313244"      # cards / raised areas (visible gray)
_SURFACE_ALT = "#45475a"  # dropdowns / interactive elements
_PRIMARY = "#f38ba8"      # talk button (soft pink-red)
_PRIMARY_HOVER = "#e06080"
_PRIMARY_DISABLED = "#6b4a5a" # talk button when inactive
_STOP_BG = "#585b70"      # stop button (clearly visible medium gray)
_STOP_HOVER = "#6c7086"
_STOP_DISABLED = "#3b3d4f" # stop button when inactive
_GREEN = "#a6e3a1"
_ORANGE = "#fab387"
_RED = "#f38ba8"
_CYAN = "#89dceb"
_TEXT = "#cdd6f4"         # main text (bright lavender-white)
_DIM = "#a6adc8"          # secondary text
_CHAT_BG = "#11111b"      # chat area (darker for contrast)


class _LevelBar(ctk.CTkCanvas):
    """Audio level meter."""

    def __init__(self, master, **kwargs):
        super().__init__(master, height=10, bg=_SURFACE, highlightthickness=0, **kwargs)
        self._level = 0.0

    def set_level(self, value: float):
        self._level = max(0.0, min(1.0, value))
        self._draw()

    def _draw(self):
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        self.create_rectangle(0, 0, w, h, fill="#181825", outline="")
        if self._level > 0.01:
            fw = int(w * self._level)
            if self._level > 0.8:
                color = _RED
            elif self._level > 0.5:
                color = _ORANGE
            else:
                color = _GREEN
            self.create_rectangle(0, 0, fw, h, fill=color, outline="")


_AVATAR_STYLES = ("simple", "anime", "poly")

# Poly renderer constants — must match render_poly.py
_LAYER_SORT_EPS = 2.5                # sort bias per feature draw layer
_LIGHT = (-0.35, -0.5, 0.79)         # directional light (upper-left-front)


class AvatarWindow(ctk.CTkToplevel):
    """Separate avatar face window for OBS window-capture.

    Supports multiple drawing styles — right-click to cycle.
    """

    _SIZE = 200
    _FACE = _CYAN
    _BG_COLOR = "#000000"

    def __init__(self, master, style: str = "anime"):
        super().__init__(master)
        self.title("Co-Host Avatar")
        self.geometry(f"{self._SIZE}x{self._SIZE}")
        self.resizable(False, False)
        self.attributes("-topmost", True)
        self.configure(fg_color=self._BG_COLOR)

        self._style = style if style in _AVATAR_STYLES else "anime"

        self._canvas = tk.Canvas(
            self, width=self._SIZE, height=self._SIZE,
            bg=self._BG_COLOR, highlightthickness=0,
        )
        self._canvas.pack()

        self._state = "idle"
        self._tick = 0
        self._mouth_open = 0.0    # eased value actually drawn
        self._mouth_target = 0.0  # raw target set from the audio callback
        self._poly_data = None    # lazy-built 3D mesh

        # Eased motion state — smoothed each frame toward its target
        self._gaze_sx = 0.0   # smoothed mouse gaze (-1..1, 0 when outside)
        self._gaze_sy = 0.0
        self._yaw_s = 0.0     # smoothed head rotation (poly style)
        self._pitch_s = 0.0

        # Idle fidget state — random blinks, glances, head bobs
        self._idle_blink = 0       # >0 means currently blinking (counts down)
        self._idle_glance = 0.0    # horizontal eye offset for glances
        self._idle_bob = 0.0       # vertical head offset for head bobs
        self._idle_next_event = 30 # ticks until next random idle event

        # Listening state — nod timer
        self._listen_nod = 0.0

        # Mouse tracking — only when cursor is inside the avatar window
        self._mouse_gaze_x = None  # normalized -1..1 or None
        self._mouse_gaze_y = None

        self._draw()
        self._animate()

        # Remove title bar after window is mapped (macOS needs the delay)
        def _hide_titlebar():
            try:
                self.overrideredirect(True)
                self.attributes("-topmost", True)
            except Exception:
                pass  # keep title bar as fallback
        self.after(100, _hide_titlebar)

        # Dragging support for the borderless window
        self._drag_x = 0
        self._drag_y = 0
        self._canvas.bind("<Button-1>", self._start_drag)
        self._canvas.bind("<B1-Motion>", self._do_drag)
        self._canvas.bind("<ButtonRelease-1>", self._release_focus)
        # Right-click to cycle avatar style
        self._canvas.bind("<Button-2>", self._cycle_style)
        self._canvas.bind("<Button-3>", self._cycle_style)
        self._canvas.bind("<ButtonRelease-2>", self._release_focus)
        self._canvas.bind("<ButtonRelease-3>", self._release_focus)
        # Head tracking — only when cursor is inside the avatar window
        self._canvas.bind("<Motion>", self._on_mouse_move)
        self._canvas.bind("<Leave>", self._on_mouse_leave)

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_drag(self, event):
        x = self.winfo_x() + event.x - self._drag_x
        y = self.winfo_y() + event.y - self._drag_y
        self.geometry(f"+{x}+{y}")

    def _release_focus(self, _event=None):
        """Push focus back to the parent so other windows stay clickable.

        Delayed slightly so mouse motion events still fire while hovering.
        """
        def _do():
            try:
                self.master.focus_force()
            except Exception:
                pass
        self.after(150, _do)

    def _on_mouse_move(self, event):
        cx = self._SIZE / 2
        cy = self._SIZE / 2
        self._mouse_gaze_x = max(-1.0, min(1.0, (event.x - cx) / cx))
        self._mouse_gaze_y = max(-1.0, min(1.0, (event.y - cy) / cy))

    def _on_mouse_leave(self, _event):
        self._mouse_gaze_x = None
        self._mouse_gaze_y = None

    def _cycle_style(self, _event=None):
        idx = _AVATAR_STYLES.index(self._style)
        self._style = _AVATAR_STYLES[(idx + 1) % len(_AVATAR_STYLES)]

    def set_style(self, style: str):
        """Change avatar drawing style."""
        if style in _AVATAR_STYLES:
            self._style = style
            self._poly_data = None  # rebuild mesh if switching back to poly

    def set_state(self, state: str):
        """Set avatar state: 'idle', 'thinking', 'speaking', or 'listening'."""
        if state != self._state:
            # Reset fidget state on transition
            self._idle_blink = 0
            self._idle_glance = 0.0
            self._idle_bob = 0.0
            self._listen_nod = 0.0
        self._state = state

    def set_mouth_open(self, value: float):
        """Set mouth openness target (0.0 closed – 1.0 open). Thread-safe.

        The drawn value eases toward this target each frame (fast attack,
        slower release) so lip-sync doesn't flicker.
        """
        self._mouth_target = max(0.0, min(1.0, value))

    # -- dispatch -----------------------------------------------------------

    def _draw(self):
        if self._style == "poly":
            self._draw_poly()
        elif self._style == "anime":
            self._draw_anime()
        else:
            self._draw_simple()

    # -- simple (cyan wireframe) --------------------------------------------

    def _draw_simple(self):
        c = self._canvas
        c.delete("all")
        cx, cy = self._SIZE // 2, self._SIZE // 2
        r = 80

        # Head offset — idle bobs, listening nods, and mouse-gaze tilt
        bob = int(self._idle_bob) if self._state == "idle" else 0
        if self._state == "listening":
            bob = int(self._listen_nod)
        head_dx = int(self._gaze_sx * 6)
        bob += int(self._gaze_sy * 4)

        c.create_oval(cx - r + head_dx, cy - r + bob,
                       cx + r + head_dx, cy + r + bob,
                       outline=self._FACE, width=3, fill="")

        eye_y = cy - 18 + bob
        eye_lx, eye_rx = cx - 25 + head_dx, cx + 25 + head_dx
        eye_r = 7
        blinking = False

        # Eyes follow mouse (eased; recenters when cursor leaves)
        eye_shift = int(self._gaze_sx * 8)
        eye_lx += eye_shift
        eye_rx += eye_shift

        # State-specific eye overrides
        if self._state == "thinking":
            shift = int(6 * math.sin(self._tick * 0.15))
            eye_lx += shift
            eye_rx += shift
            if self._tick % 40 < 3:
                eye_r = 2
        elif self._state == "idle":
            if self._idle_blink > 0:
                blinking = True
        elif self._state == "listening":
            eye_r = 8

        if blinking:
            c.create_line(eye_lx - 7, eye_y, eye_lx + 7, eye_y,
                           fill=self._FACE, width=2)
            c.create_line(eye_rx - 7, eye_y, eye_rx + 7, eye_y,
                           fill=self._FACE, width=2)
        else:
            c.create_oval(eye_lx - eye_r, eye_y - eye_r,
                           eye_lx + eye_r, eye_y + eye_r,
                           fill=self._FACE, outline="")
            c.create_oval(eye_rx - eye_r, eye_y - eye_r,
                           eye_rx + eye_r, eye_y + eye_r,
                           fill=self._FACE, outline="")

        mcx = cx + head_dx
        mouth_y = cy + 22 + bob
        if self._state == "speaking":
            mo = self._mouth_open
            if mo < 0.05:
                c.create_line(mcx - 18, mouth_y, mcx + 18, mouth_y,
                               fill=self._FACE, width=2)
            else:
                h = int(3 + mo * 12)
                w = int(10 + mo * 8)
                c.create_oval(mcx - w, mouth_y - h, mcx + w, mouth_y + h,
                               outline=self._FACE, width=2, fill="")
        elif self._state == "thinking":
            c.create_oval(mcx - 8, mouth_y - 6, mcx + 8, mouth_y + 6,
                           outline=self._FACE, width=2, fill="")
        elif self._state == "listening":
            c.create_arc(mcx - 18, mouth_y - 10, mcx + 18, mouth_y + 10,
                          start=205, extent=130,
                          outline=self._FACE, width=2, style="arc")
        else:
            c.create_arc(mcx - 20, mouth_y - 12, mcx + 20, mouth_y + 12,
                          start=200, extent=140,
                          outline=self._FACE, width=2, style="arc")

    # -- anime style --------------------------------------------------------

    def _draw_anime(self):
        c = self._canvas
        c.delete("all")
        cx = self._SIZE // 2  # 100

        skin = "#c0b8b0"
        hair_c = "#1a1a1a"
        white = "#ffffff"
        dark = "#222222"
        nose_c = "#7a7068"

        # Head offset — idle bobs, listening nods, and head-gaze tilt
        bob = 0
        hdx = 0
        if self._state == "idle":
            bob = int(self._idle_bob)
        elif self._state == "listening":
            bob = int(self._listen_nod)
        hdx = int(self._gaze_sx * 6)
        bob += int(self._gaze_sy * 4)

        # -- Face oval + ears -----------------------------------------------
        c.create_oval(38 + hdx, 42 + bob, 162 + hdx, 178 + bob,
                       fill=skin, outline=skin)
        c.create_oval(30 + hdx, 92 + bob, 48 + hdx, 122 + bob, fill=skin,
                       outline="#a09890", width=1)
        c.create_oval(152 + hdx, 92 + bob, 170 + hdx, 122 + bob, fill=skin,
                       outline="#a09890", width=1)

        # -- Hair (spiky polygon) -------------------------------------------
        hair_pts = [
            36 + hdx, 98 + bob,  34 + hdx, 72 + bob,  36 + hdx, 52 + bob,
            46 + hdx, 30 + bob,  40 + hdx, 8 + bob,
            56 + hdx, 32 + bob,  64 + hdx, 4 + bob,
            78 + hdx, 30 + bob,  86 + hdx, 0 + bob,
            96 + hdx, 26 + bob,  100 + hdx, 2 + bob,  104 + hdx, 26 + bob,
            114 + hdx, 0 + bob,  122 + hdx, 30 + bob,
            136 + hdx, 4 + bob,  144 + hdx, 32 + bob,
            160 + hdx, 8 + bob,  154 + hdx, 30 + bob,
            164 + hdx, 52 + bob,  166 + hdx, 72 + bob,  164 + hdx, 98 + bob,
            158 + hdx, 86 + bob,  148 + hdx, 78 + bob,  135 + hdx, 82 + bob,
            120 + hdx, 80 + bob,
            cx + hdx, 76 + bob,
            80 + hdx, 80 + bob,  65 + hdx, 82 + bob,  52 + hdx, 78 + bob,
            42 + hdx, 86 + bob,
            36 + hdx, 98 + bob,
        ]
        c.create_polygon(hair_pts, fill=hair_c, outline=hair_c, smooth=False)

        # Side-hair tufts
        c.create_polygon(36 + hdx, 98 + bob, 44 + hdx, 82 + bob,
                          54 + hdx, 100 + bob,
                          50 + hdx, 112 + bob, 40 + hdx, 108 + bob,
                          fill=hair_c, outline=hair_c)
        c.create_polygon(164 + hdx, 98 + bob, 156 + hdx, 82 + bob,
                          146 + hdx, 100 + bob,
                          150 + hdx, 112 + bob, 160 + hdx, 108 + bob,
                          fill=hair_c, outline=hair_c)

        # -- Eyes -----------------------------------------------------------
        eye_y = 106 + bob
        leye, reye = 74 + hdx, 126 + hdx
        blinking = False
        eye_widen = 0

        # Eyes follow mouse (eased; recenters when cursor leaves)
        pupil_shift = int(self._gaze_sx * 8)

        # State-specific overrides
        if self._state == "thinking":
            pupil_shift += int(5 * math.sin(self._tick * 0.15))
            if self._tick % 40 < 3:
                blinking = True
        elif self._state == "idle":
            if self._idle_blink > 0:
                blinking = True
        elif self._state == "listening":
            eye_widen = 2

        # Sclera
        c.create_oval(leye - 17, eye_y - 13 - eye_widen,
                       leye + 17, eye_y + 11 + eye_widen,
                       fill=white, outline=dark, width=1)
        c.create_oval(reye - 17, eye_y - 13 - eye_widen,
                       reye + 17, eye_y + 11 + eye_widen,
                       fill=white, outline=dark, width=1)

        if blinking:
            c.create_line(leye - 15, eye_y, leye + 15, eye_y,
                           fill=dark, width=2)
            c.create_line(reye - 15, eye_y, reye + 15, eye_y,
                           fill=dark, width=2)
        else:
            ir = 8 + eye_widen // 2
            for ex in (leye, reye):
                c.create_oval(ex - ir + pupil_shift, eye_y - ir,
                               ex + ir + pupil_shift, eye_y + ir - 2,
                               fill=dark, outline="")
                c.create_oval(ex - 1 + pupil_shift, eye_y - 7,
                               ex + 5 + pupil_shift, eye_y - 2,
                               fill=white, outline="")

        # Eyebrows
        brow_raise = 0
        if self._state == "thinking":
            brow_raise = -3
        elif self._state == "listening":
            brow_raise = -2  # slightly raised = attentive
        c.create_line(leye - 18, eye_y - 20 + brow_raise,
                       leye + 14, eye_y - 15,
                       fill=dark, width=4, capstyle="round")
        c.create_line(reye + 18, eye_y - 20 + brow_raise,
                       reye - 14, eye_y - 15,
                       fill=dark, width=4, capstyle="round")

        # -- Nose -----------------------------------------------------------
        fcx = cx + hdx  # face center x
        ny = 130 + bob
        c.create_polygon(fcx, ny - 5, fcx - 5, ny + 5, fcx + 5, ny + 5,
                          fill=nose_c, outline="")

        # -- Mouth ----------------------------------------------------------
        my = 148 + bob
        if self._state == "speaking":
            mo = self._mouth_open
            if mo < 0.05:
                c.create_line(fcx - 11, my, fcx + 11, my, fill=dark, width=2)
            else:
                h = int(2 + mo * 10)
                w = int(6 + mo * 5)
                c.create_oval(fcx - w, my - h, fcx + w, my + h,
                               fill=dark, outline=dark)
        elif self._state == "thinking":
            c.create_oval(fcx - 5, my - 3, fcx + 5, my + 4,
                           fill=dark, outline=dark)
        elif self._state == "listening":
            c.create_arc(fcx - 12, my - 8, fcx + 12, my + 8,
                          start=210, extent=120,
                          outline=dark, width=2, style="arc")
        else:
            c.create_line(fcx - 11, my, fcx + 11, my, fill=dark, width=2)

        # -- Neck / collar ---------------------------------------------------
        c.create_rectangle(fcx - 16, 174 + bob, fcx + 16, 200,
                            fill=skin, outline="")
        c.create_polygon(fcx - 32, 188 + bob, fcx, 200, fcx + 32, 188 + bob,
                          fcx + 36, 200, fcx - 36, 200,
                          fill="#444444", outline="")

    # -- low-poly 3D style ---------------------------------------------------

    def _build_poly_mesh(self):
        """Build a low-poly 3D head with curved baseball cap."""
        from cohost.mesh import build_poly_mesh
        V, F, idx = build_poly_mesh()
        return {'verts': V, 'faces': F, **idx}

    def _draw_poly(self):
        """Draw the low-poly 3D face with rotation and flat shading."""
        if self._poly_data is None:
            self._poly_data = self._build_poly_mesh()

        c = self._canvas
        c.delete("all")
        S = self._SIZE
        cx = S // 2
        cy = S // 2 + 5

        # Low-poly background — a few large triangles
        c.create_polygon(0, 0, S, 0, S, S * 0.6,
                          fill="#2a2a3a", outline="#2a2a3a")
        c.create_polygon(0, 0, S, S * 0.6, 0, S * 0.45,
                          fill="#252535", outline="#252535")
        c.create_polygon(0, S * 0.45, S, S * 0.6, S, S,
                          fill="#1e1e30", outline="#1e1e30")
        c.create_polygon(0, S * 0.45, S, S, 0, S,
                          fill="#1a1a2a", outline="#1a1a2a")

        d = self._poly_data
        verts = [v[:] for v in d['verts']]
        faces = d['faces']

        # --- Animation parameters ---
        # Head turns toward mouse (eased gaze; 0 when cursor is outside)
        yaw = self._gaze_sx * 0.6
        pitch = self._gaze_sy * 0.35
        blinking = False

        # State-specific animations (additive to head gaze)
        if self._state == "idle":
            if self._mouse_gaze_x is None:
                yaw += self._idle_glance * 0.08
                pitch += self._idle_bob * 0.03
            blinking = self._idle_blink > 0
        elif self._state == "thinking":
            yaw += 0.4 * math.sin(self._tick * 0.12)
            blinking = (self._tick % 40) < 3
        elif self._state == "listening":
            pitch += -0.1 * math.sin(self._tick * 0.12)
            yaw += 0.15 * math.sin(self._tick * 0.07)
        elif self._state == "speaking":
            yaw += 0.08 * math.sin(self._tick * 0.1)
            pitch += self._mouth_open * 0.05  # slight chin drop while talking

        # Ease head rotation toward its target so motion never snaps
        self._yaw_s += (yaw - self._yaw_s) * 0.35
        self._pitch_s += (pitch - self._pitch_s) * 0.35
        yaw, pitch = self._yaw_s, self._pitch_s

        # Pupils follow screen cursor (always active, additive to head yaw)
        pdx = self._gaze_sx * 12 + yaw * 8
        p_counts = d.get('pupil_vcounts', [4] * len(d['pupil_starts']))
        for ps, n in zip(d['pupil_starts'], p_counts):
            for vi in range(n):
                verts[ps + vi][0] += pdx

        # Blink: squash eyes to a line
        if blinking:
            ey = d['eye_y']
            for key, ckey in [('eye_starts', 'eye_vcounts'),
                              ('pupil_starts', 'pupil_vcounts'),
                              ('highlight_starts', 'highlight_vcounts')]:
                starts = d.get(key, [])
                counts = d.get(ckey, [4] * len(starts))
                for es, n in zip(starts, counts):
                    for vi in range(n):
                        verts[es + vi][1] = ey

        # Mouth animation — hidden at rest, visible when speaking/thinking
        ms = d['mouth_start']
        if self._state == "speaking" and self._mouth_open > 0.05:
            mo = self._mouth_open
            verts[ms + 2][1] += mo * 8
            verts[ms + 3][1] += mo * 8
            verts[ms][0] -= mo * 2
            verts[ms + 1][0] += mo * 2
            verts[ms + 2][0] += mo * 2
            verts[ms + 3][0] -= mo * 2
        elif self._state == "thinking":
            for vi in range(4):
                verts[ms + vi][0] *= 0.6
            verts[ms + 2][1] += 3
            verts[ms + 3][1] += 3
        else:
            # Collapse mouth to invisible line at rest
            my = verts[ms][1]
            for vi in range(4):
                verts[ms + vi][1] = my

        # --- 3D rotation (yaw around Y, pitch around X) ---
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)

        rotated = []
        for x, y, z in verts:
            rx = x * cos_y + z * sin_y
            rz = -x * sin_y + z * cos_y
            ry = y * cos_p - rz * sin_p
            rz2 = y * sin_p + rz * cos_p
            rotated.append((rx, ry, rz2))

        # --- Perspective projection ---
        fov = 300.0
        projected = []
        for x, y, z in rotated:
            s = fov / (fov - z)
            projected.append((cx + x * s, cy + y * s))

        # --- Z-sort back-to-front and draw ---
        # Feature faces get a per-layer sort bias so they always paint
        # above the head shell beneath them (fixes eye/pupil scrambling).
        clip_set = d.get('clip_faces', set())
        layers = d.get('face_layers', {})
        lx, ly, lz = _LIGHT
        draw_list = []
        for fi, (indices, color) in enumerate(faces):
            avg_z = sum(rotated[i][2] for i in indices) / len(indices)
            v0, v1, v2 = (rotated[indices[0]],
                          rotated[indices[1]],
                          rotated[indices[2]])
            ex1, ey1, ez1 = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
            ex2, ey2, ez2 = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
            nx = ey1 * ez2 - ez1 * ey2
            ny = ez1 * ex2 - ex1 * ez2
            nz = ex1 * ey2 - ey1 * ex2
            nm = math.sqrt(nx * nx + ny * ny + nz * nz)
            nz_n = nz / nm if nm > 0 else 0
            diffuse = 0.0
            if nm > 0:
                diffuse = max(0.0, (nx * lx + ny * ly + nz * lz) / nm)
            sort_z = avg_z + _LAYER_SORT_EPS * layers.get(fi, 0)
            draw_list.append((sort_z, indices, color, nz_n, diffuse, fi))

        draw_list.sort(key=lambda f: f[0])

        for _, indices, color, nz_n, diffuse, fi in draw_list:
            if nz_n < 0:
                continue  # backface cull
            # Edge-clip surface features near the head silhouette
            if fi in clip_set:
                cx_r = sum(rotated[i][0] for i in indices) / len(indices)
                cz_r = sum(rotated[i][2] for i in indices) / len(indices)
                d_xz = math.sqrt(cx_r * cx_r + cz_r * cz_r)
                if d_xz > 1 and cz_r / d_xz < 0.25:
                    continue
            pts = []
            for i in indices:
                pts.extend(projected[i])
            if len(pts) < 6:
                continue
            # Directional light + stable per-face dither (keyed on fi so
            # brightness doesn't flicker as the sort order changes)
            bright = 0.45 + 0.62 * diffuse
            bright += ((fi * 7 + 3) % 13 - 6) * 0.01
            bright = max(0.2, min(1.0, bright))
            fill = self._shade_hex(color, bright)
            # outline=fill eliminates antialiasing gaps between polygons
            c.create_polygon(pts, fill=fill, outline=fill, width=1)

    @staticmethod
    def _shade_hex(hex_color: str, brightness: float) -> str:
        """Shade a hex color by a brightness factor (0.0-1.0)."""
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        r = min(255, int(r * brightness))
        g = min(255, int(g * brightness))
        b = min(255, int(b * brightness))
        return f"#{r:02x}{g:02x}{b:02x}"

    # -- idle fidget engine --------------------------------------------------

    def _update_idle_fidgets(self):
        """Advance random idle micro-animations (blinks, glances, bobs)."""
        import random

        # Count down active blink
        if self._idle_blink > 0:
            self._idle_blink -= 1

        # Ease glance and bob back toward zero
        self._idle_glance *= 0.85
        self._idle_bob *= 0.85

        # Trigger random events
        self._idle_next_event -= 1
        if self._idle_next_event <= 0:
            roll = random.random()
            if roll < 0.4:
                # Blink (3 ticks ≈ 300ms)
                self._idle_blink = 3
                self._idle_next_event = random.randint(20, 60)
            elif roll < 0.7:
                # Glance to one side
                self._idle_glance = random.uniform(-5, 5)
                self._idle_next_event = random.randint(25, 50)
            else:
                # Subtle head bob
                self._idle_bob = random.uniform(-3, 3)
                self._idle_next_event = random.randint(30, 70)

    def _update_listening(self):
        """Advance listening animation (nods, attentive look)."""
        # Gentle periodic nod
        self._listen_nod = 2.5 * math.sin(self._tick * 0.12)

    # -- animation loop -----------------------------------------------------

    def _animate(self):
        self._tick += 1
        # Poll pointer position — reliable even with overrideredirect on macOS
        self._poll_mouse()

        # Ease gaze toward the cursor (or back to center when it leaves)
        gx = self._mouse_gaze_x if self._mouse_gaze_x is not None else 0.0
        gy = self._mouse_gaze_y if self._mouse_gaze_y is not None else 0.0
        self._gaze_sx += (gx - self._gaze_sx) * 0.3
        self._gaze_sy += (gy - self._gaze_sy) * 0.3

        # Ease mouth toward its target — fast attack, slower release
        t = self._mouth_target
        step = 0.6 if t > self._mouth_open else 0.35
        self._mouth_open += (t - self._mouth_open) * step

        if self._state == "idle":
            self._update_idle_fidgets()
        elif self._state == "listening":
            self._update_listening()
        self._draw()
        # Faster frames while speaking so lip-sync tracks the audio
        interval = 80 if self._state == "speaking" else 100
        self.after(interval, self._animate)

    def _poll_mouse(self):
        """Check if pointer is inside the avatar window and update gaze."""
        try:
            mx, my = self.winfo_pointerxy()
            wx = self.winfo_rootx()
            wy = self.winfo_rooty()
            # Is pointer inside the window?
            lx = mx - wx
            ly = my - wy
            if 0 <= lx <= self._SIZE and 0 <= ly <= self._SIZE:
                cx = self._SIZE / 2
                cy = self._SIZE / 2
                self._mouse_gaze_x = max(-1.0, min(1.0, (lx - cx) / cx))
                self._mouse_gaze_y = max(-1.0, min(1.0, (ly - cy) / cy))
            else:
                self._mouse_gaze_x = None
                self._mouse_gaze_y = None
        except Exception:
            pass


class CoHostGUI(ctk.CTkToplevel):
    """The floating co-host panel."""

    def __init__(
        self,
        master,
        loop: asyncio.AbstractEventLoop,
        press_event: asyncio.Event,
        release_event: asyncio.Event,
        stop_event: asyncio.Event,
        initial_device=None,
        voices=None,
        current_voice=None,
        on_voice_change_cb=None,
        personalities=None,
        current_personality=None,
        on_personality_change_cb=None,
        on_new_conversation_cb=None,
        on_mic_change_cb=None,
        initial_chat=None,
        initial_vad=False,
        on_vad_change_cb=None,
    ):
        super().__init__(master)
        self.title("Co-Host")
        self.geometry("400x620")
        self.resizable(False, False)
        self.attributes("-topmost", True)
        self.configure(fg_color=_BG)

        self._loop = loop
        self._press_event = press_event
        self._release_event = release_event
        self._stop_event = stop_event
        self._on_voice_change_cb = on_voice_change_cb
        self._on_personality_change_cb = on_personality_change_cb
        self._on_new_conversation_cb = on_new_conversation_cb
        self._on_mic_change_cb = on_mic_change_cb
        self._on_vad_change_cb = on_vad_change_cb
        self._recording = False
        self._selected_device = initial_device
        self._avatar: AvatarWindow | None = None

        voices = voices or []

        # --- Build device lists ---
        import sounddevice as sd
        devices = sd.query_devices()
        default_input = sd.default.device[0]

        self._device_indices = []
        device_names = []
        mic_preselect = 0
        for i, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                name = dev["name"]
                if i == default_input:
                    name += " (default)"
                if initial_device is not None and i == initial_device:
                    mic_preselect = len(self._device_indices)
                elif initial_device is None and i == default_input:
                    mic_preselect = len(self._device_indices)
                self._device_indices.append(i)
                device_names.append(name)

        # Voice list
        self._voice_ids = [vid for vid, _ in voices]
        voice_names = [name for _, name in voices]
        voice_preselect = 0
        if current_voice and current_voice in self._voice_ids:
            voice_preselect = self._voice_ids.index(current_voice)

        # --- Layout ---
        pad = 16

        # Header
        header = ctk.CTkLabel(
            self, text="Co-Host Agent",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=_CYAN,
        )
        header.pack(pady=(pad, 2))

        # Divider
        ctk.CTkFrame(self, height=2, fg_color=_SURFACE_ALT).pack(
            fill="x", padx=pad, pady=(4, 10),
        )

        # Controls card (voice + mic)
        controls = ctk.CTkFrame(self, fg_color=_SURFACE, corner_radius=12)
        controls.pack(fill="x", padx=pad, pady=(0, 6))
        controls_inner = ctk.CTkFrame(controls, fg_color="transparent")
        controls_inner.pack(fill="x", padx=12, pady=10)

        # Voice selector
        if voice_names:
            voice_row = ctk.CTkFrame(controls_inner, fg_color="transparent")
            voice_row.pack(fill="x", pady=(0, 6))
            ctk.CTkLabel(
                voice_row, text="Voice", font=ctk.CTkFont(size=13),
                text_color=_DIM, width=44, anchor="w",
            ).pack(side="left")
            self._voice_var = ctk.StringVar(value=voice_names[voice_preselect])
            self._voice_menu = ctk.CTkOptionMenu(
                voice_row, variable=self._voice_var, values=voice_names,
                command=self._on_voice_change,
                fg_color=_SURFACE_ALT, button_color=_STOP_BG,
                button_hover_color=_STOP_HOVER,
                dropdown_fg_color=_SURFACE_ALT, dropdown_hover_color=_STOP_BG,
                text_color=_TEXT, font=ctk.CTkFont(size=12),
                width=280,
            )
            self._voice_menu.pack(side="right", fill="x", expand=True, padx=(8, 0))

        # Mic selector
        mic_row = ctk.CTkFrame(controls_inner, fg_color="transparent")
        mic_row.pack(fill="x")
        ctk.CTkLabel(
            mic_row, text="Mic", font=ctk.CTkFont(size=13),
            text_color=_DIM, width=44, anchor="w",
        ).pack(side="left")
        self._mic_var = ctk.StringVar(
            value=device_names[mic_preselect] if device_names else "",
        )
        self._device_names = device_names
        self._mic_menu = ctk.CTkOptionMenu(
            mic_row, variable=self._mic_var,
            values=device_names if device_names else ["No devices"],
            command=self._on_mic_change,
            fg_color=_SURFACE_ALT, button_color=_STOP_BG,
            button_hover_color=_STOP_HOVER,
            dropdown_fg_color=_SURFACE_ALT, dropdown_hover_color=_STOP_BG,
            text_color=_TEXT, font=ctk.CTkFont(size=12),
            width=280,
        )
        self._mic_menu.pack(side="right", fill="x", expand=True, padx=(8, 0))

        # Personality selector + New Conversation
        personalities = personalities or {}
        self._personality_keys = list(personalities.keys())
        personality_names = [personalities[k][0] for k in self._personality_keys]

        if personality_names:
            persona_row = ctk.CTkFrame(controls_inner, fg_color="transparent")
            persona_row.pack(fill="x", pady=(6, 0))
            ctk.CTkLabel(
                persona_row, text="Style", font=ctk.CTkFont(size=13),
                text_color=_DIM, width=44, anchor="w",
            ).pack(side="left")

            preselect = 0
            if current_personality and current_personality in self._personality_keys:
                preselect = self._personality_keys.index(current_personality)
            self._persona_var = ctk.StringVar(value=personality_names[preselect])
            self._persona_menu = ctk.CTkOptionMenu(
                persona_row, variable=self._persona_var,
                values=personality_names,
                command=self._on_personality_change,
                fg_color=_SURFACE_ALT, button_color=_STOP_BG,
                button_hover_color=_STOP_HOVER,
                dropdown_fg_color=_SURFACE_ALT, dropdown_hover_color=_STOP_BG,
                text_color=_TEXT, font=ctk.CTkFont(size=12),
                width=200,
            )
            self._persona_menu.pack(side="left", padx=(8, 0))

            self._new_conv_btn = ctk.CTkButton(
                persona_row, text="New",
                font=ctk.CTkFont(size=12, weight="bold"),
                height=28, width=60, corner_radius=8,
                fg_color=_SURFACE_ALT, hover_color=_STOP_HOVER,
                text_color=_TEXT,
                command=self._on_new_conversation,
            )
            self._new_conv_btn.pack(side="right")

        # Avatar style selector
        avatar_row = ctk.CTkFrame(controls_inner, fg_color="transparent")
        avatar_row.pack(fill="x", pady=(6, 0))
        ctk.CTkLabel(
            avatar_row, text="Avatar", font=ctk.CTkFont(size=13),
            text_color=_DIM, width=44, anchor="w",
        ).pack(side="left")
        style_names = [s.capitalize() for s in _AVATAR_STYLES]
        self._avatar_var = ctk.StringVar(value="Anime")
        self._avatar_menu = ctk.CTkOptionMenu(
            avatar_row, variable=self._avatar_var,
            values=style_names,
            command=self._on_avatar_change,
            fg_color=_SURFACE_ALT, button_color=_STOP_BG,
            button_hover_color=_STOP_HOVER,
            dropdown_fg_color=_SURFACE_ALT, dropdown_hover_color=_STOP_BG,
            text_color=_TEXT, font=ctk.CTkFont(size=12),
            width=280,
        )
        self._avatar_menu.pack(side="right", fill="x", expand=True, padx=(8, 0))

        # Open-mic (VAD) toggle
        vad_row = ctk.CTkFrame(controls_inner, fg_color="transparent")
        vad_row.pack(fill="x", pady=(6, 0))
        ctk.CTkLabel(
            vad_row, text="Mode", font=ctk.CTkFont(size=13),
            text_color=_DIM, width=44, anchor="w",
        ).pack(side="left")
        self._vad_var = ctk.BooleanVar(value=initial_vad)
        self._vad_switch = ctk.CTkSwitch(
            vad_row, text="Open mic (start on speech)",
            variable=self._vad_var, command=self._on_vad_toggle,
            font=ctk.CTkFont(size=12), text_color=_TEXT,
            progress_color=_GREEN, fg_color=_SURFACE_ALT,
        )
        self._vad_switch.pack(side="left", padx=(8, 0))

        # Status card
        status_frame = ctk.CTkFrame(self, fg_color=_SURFACE, corner_radius=12)
        status_frame.pack(fill="x", padx=pad, pady=(0, 6))

        status_inner = ctk.CTkFrame(status_frame, fg_color="transparent")
        status_inner.pack(fill="x", padx=12, pady=10)

        self._status_dot = ctk.CTkLabel(
            status_inner, text="\u25cf", font=ctk.CTkFont(size=18),
            text_color=_DIM, width=22,
        )
        self._status_dot.pack(side="left")

        self._status_label = ctk.CTkLabel(
            status_inner, text="Ready",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=_TEXT, anchor="w",
        )
        self._status_label.pack(side="left", padx=(4, 0))

        # Level bar
        self._level_bar = _LevelBar(status_frame)
        self._level_bar.pack(fill="x", padx=12, pady=(0, 10))
        self._level_bar.pack_forget()
        self._level_visible = False

        # Buttons — pack BEFORE chat so they're always visible at the bottom
        btn_frame = ctk.CTkFrame(self, fg_color=_BG)
        btn_frame.pack(side="bottom", fill="x", padx=pad, pady=(0, pad))

        self._talk_btn = ctk.CTkButton(
            btn_frame, text="\U0001f3a4  Talk",
            font=ctk.CTkFont(size=18, weight="bold"),
            height=52, corner_radius=14,
            fg_color=_PRIMARY, hover_color=_PRIMARY_HOVER,
            text_color="#1e1e2e",
            command=self._on_talk_click,
        )
        self._talk_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self._stop_btn = ctk.CTkButton(
            btn_frame, text="\u23f8  Stop",
            font=ctk.CTkFont(size=15, weight="bold"),
            height=52, corner_radius=14,
            fg_color=_STOP_DISABLED, hover_color=_STOP_HOVER,
            text_color=_DIM,
            width=120,
            command=self._on_stop_click,
            state="disabled",
        )
        self._stop_btn.pack(side="right")

        # Chat transcript card — fills remaining space between status and buttons
        chat_frame = ctk.CTkFrame(self, fg_color=_SURFACE, corner_radius=12)
        chat_frame.pack(fill="both", expand=True, padx=pad, pady=(0, 6))

        self._chat_text = tk.Text(
            chat_frame, bg=_CHAT_BG, fg=_TEXT,
            font=("Menlo", 12), wrap="word",
            bd=0, highlightthickness=0, padx=12, pady=10,
            insertbackground=_TEXT, selectbackground=_SURFACE_ALT,
            state="disabled", cursor="arrow",
        )
        self._chat_text.pack(fill="both", expand=True, padx=6, pady=6)
        self._chat_text.tag_configure(
            "role_you", foreground=_GREEN, font=("Menlo", 12, "bold"),
        )
        self._chat_text.tag_configure(
            "role_cohost", foreground=_CYAN, font=("Menlo", 12, "bold"),
        )
        self._chat_text.tag_configure(
            "msg", foreground=_TEXT, font=("Menlo", 12),
        )
        self._chat_text.tag_configure(
            "system", foreground=_DIM, font=("Menlo", 11, "italic"),
        )

        scrollbar = ctk.CTkScrollbar(chat_frame, command=self._chat_text.yview)
        scrollbar.pack(side="right", fill="y", padx=(0, 4), pady=6)
        self._chat_text.configure(yscrollcommand=scrollbar.set)

        if initial_chat:
            self._append_chat_batch(initial_chat)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # --- Callbacks ---

    def _on_talk_click(self):
        if not self._recording:
            self._recording = True
            self._talk_btn.configure(
                text="\u23f9  Stop Recording",
                fg_color=_RED, hover_color="#d06070",
            )
            self._loop.call_soon_threadsafe(self._press_event.set)
        else:
            self._recording = False
            self._talk_btn.configure(
                text="\U0001f3a4  Talk",
                fg_color=_PRIMARY, hover_color=_PRIMARY_HOVER,
            )
            self._loop.call_soon_threadsafe(self._release_event.set)

    def _on_stop_click(self):
        self._loop.call_soon_threadsafe(self._stop_event.set)

    def _on_voice_change(self, choice):
        if not self._on_voice_change_cb:
            return
        try:
            all_names = self._voice_menu.cget("values")
            idx = list(all_names).index(choice)
            if 0 <= idx < len(self._voice_ids):
                update = self._on_voice_change_cb(self._voice_ids[idx], choice)
                if update:
                    personalities = None
                    selected_key = None
                    if isinstance(update, tuple) and len(update) == 2:
                        personalities, selected_key = update
                    elif isinstance(update, dict):
                        personalities = update
                    if personalities:
                        self._update_personality_menu(personalities, selected_key)
        except (ValueError, IndexError):
            pass

    def _on_mic_change(self, choice):
        try:
            idx = self._device_names.index(choice)
            if 0 <= idx < len(self._device_indices):
                self._selected_device = self._device_indices[idx]
                # Save the raw device name (without " (default)" suffix) for persistence
                import sounddevice as sd
                dev_info = sd.query_devices(self._device_indices[idx])
                if self._on_mic_change_cb:
                    self._on_mic_change_cb(dev_info["name"])
        except (ValueError, IndexError):
            pass

    def _on_avatar_change(self, choice):
        style = choice.lower()
        if self._avatar:
            self._avatar.set_style(style)

    def _on_personality_change(self, choice):
        if not self._on_personality_change_cb:
            return
        try:
            all_names = self._persona_menu.cget("values")
            idx = list(all_names).index(choice)
            if 0 <= idx < len(self._personality_keys):
                self._on_personality_change_cb(self._personality_keys[idx])
                self._system_notice(f"Switched to {choice}.")
        except (ValueError, IndexError):
            pass

    def _on_vad_toggle(self):
        enabled = bool(self._vad_var.get())
        if self._on_vad_change_cb:
            self._on_vad_change_cb(enabled)
        state = "on — just start talking" if enabled else "off"
        self._system_notice(f"Open mic {state}.")

    def _on_new_conversation(self):
        if self._on_new_conversation_cb:
            self._on_new_conversation_cb()
        self._clear_chat()
        self._system_notice("New conversation started.")

    def _clear_chat(self):
        """Clear the chat transcript."""
        self._chat_text.configure(state="normal")
        self._chat_text.delete("1.0", "end")
        self._chat_text.configure(state="disabled")

    def _system_notice(self, text: str):
        """Show an italic system notice in the chat area."""
        self._chat_text.configure(state="normal")
        self._chat_text.insert("end", f"{text}\n\n", "system")
        self._chat_text.see("end")
        self._chat_text.configure(state="disabled")

    def _on_close(self):
        self.master.quit()

    # --- Thread-safe update methods ---

    def update_status(self, text: str):
        """Thread-safe status updater."""
        def _update():
            self._status_label.configure(text=text)
            # Stop button is only active when the agent is busy
            is_busy = text in ("Transcribing...", "Thinking...", "Speaking...")
            if is_busy:
                self._stop_btn.configure(
                    state="normal", fg_color=_STOP_BG, text_color=_TEXT,
                )
            else:
                self._stop_btn.configure(
                    state="disabled", fg_color=_STOP_DISABLED, text_color=_DIM,
                )

            # Talk button is disabled while the agent is processing
            if is_busy:
                self._talk_btn.configure(
                    state="disabled",
                    fg_color=_PRIMARY_DISABLED, text_color=_DIM,
                )
            elif text != "Recording...":
                self._talk_btn.configure(
                    state="normal",
                    fg_color=_PRIMARY, hover_color=_PRIMARY_HOVER,
                    text_color="#1e1e2e",
                )

            if text == "Recording...":
                self._status_dot.configure(text_color=_RED)
                self._status_label.configure(
                    text="\u25cf  Recording", text_color=_RED,
                )
                self._show_level_bar(True)
            elif text in ("Transcribing...", "Thinking..."):
                self._status_dot.configure(text_color=_ORANGE)
                self._status_label.configure(text_color=_ORANGE)
                self._show_level_bar(False)
            elif text == "Speaking...":
                self._status_dot.configure(text_color=_GREEN)
                self._status_label.configure(text_color=_GREEN)
                self._show_level_bar(False)
            else:
                self._status_dot.configure(text_color=_DIM)
                self._status_label.configure(text=text, text_color=_TEXT)
                self._show_level_bar(False)
            if text != "Recording..." and self._recording:
                self._recording = False
                self._talk_btn.configure(
                    text="\U0001f3a4  Talk",
                    fg_color=_PRIMARY, hover_color=_PRIMARY_HOVER,
                )
            # Drive avatar state
            if self._avatar:
                if text == "Speaking...":
                    self._avatar.set_state("speaking")
                elif text in ("Transcribing...", "Thinking..."):
                    self._avatar.set_state("thinking")
                elif text == "Recording...":
                    self._avatar.set_state("listening")
                else:
                    self._avatar.set_state("idle")
        self.after(0, _update)

    def update_level(self, level: float):
        """Thread-safe audio level updater (0.0 - 1.0)."""
        self.after(0, lambda: self._level_bar.set_level(level))

    def get_device(self):
        """Return currently selected device index."""
        return self._selected_device

    def append_chat(self, role: str, text: str):
        """Thread-safe: append a chat message to the transcript."""
        def _update():
            self._chat_text.configure(state="normal")
            tag = "role_you" if role == "You" else "role_cohost"
            self._chat_text.insert("end", f"{role}: ", tag)
            self._chat_text.insert("end", f"{text}\n\n", "msg")
            self._chat_text.see("end")
            self._chat_text.configure(state="disabled")
        self.after(0, _update)

    def start_chat_stream(self, role: str):
        """Thread-safe: start a streaming chat message (inserts the role prefix)."""
        def _update():
            self._chat_text.configure(state="normal")
            tag = "role_you" if role == "You" else "role_cohost"
            self._chat_text.insert("end", f"{role}: ", tag)
            self._chat_text.see("end")
            self._chat_text.configure(state="disabled")
        self.after(0, _update)

    def append_chat_stream(self, text: str):
        """Thread-safe: append text to the current streaming message."""
        def _update():
            self._chat_text.configure(state="normal")
            self._chat_text.insert("end", text, "msg")
            self._chat_text.see("end")
            self._chat_text.configure(state="disabled")
        self.after(0, _update)

    def end_chat_stream(self):
        """Thread-safe: finalize the current streaming message."""
        def _update():
            self._chat_text.configure(state="normal")
            self._chat_text.insert("end", "\n\n", "msg")
            self._chat_text.see("end")
            self._chat_text.configure(state="disabled")
        self.after(0, _update)

    def _append_chat_batch(self, messages: list[tuple[str, str]]):
        """Append multiple chat messages immediately (startup replay)."""
        self._chat_text.configure(state="normal")
        for role, text in messages:
            tag = "role_you" if role == "You" else "role_cohost"
            self._chat_text.insert("end", f"{role}: ", tag)
            self._chat_text.insert("end", f"{text}\n\n", "msg")
        self._chat_text.see("end")
        self._chat_text.configure(state="disabled")

    def _update_personality_menu(
        self,
        personalities: dict[str, tuple[str, str]],
        selected_key: str | None = None,
    ):
        """Refresh personality labels (e.g., when voice-gender changes names)."""
        if not hasattr(self, "_persona_menu"):
            return
        self._personality_keys = list(personalities.keys())
        names = [personalities[k][0] for k in self._personality_keys]
        if not names:
            return
        self._persona_menu.configure(values=names)
        idx = 0
        if selected_key and selected_key in self._personality_keys:
            idx = self._personality_keys.index(selected_key)
        self._persona_var.set(names[idx])

    def _show_level_bar(self, show: bool):
        if show and not self._level_visible:
            self._level_bar.pack(fill="x", padx=12, pady=(0, 10))
            self._level_visible = True
        elif not show and self._level_visible:
            self._level_bar.pack_forget()
            self._level_visible = False


def run_gui(session_coro_factory, initial_device=None,
            voices=None, current_voice=None, on_voice_change=None,
            personalities=None, current_personality=None,
            on_personality_change=None, on_new_conversation=None,
            on_mic_change=None, initial_chat=None,
            initial_vad=False, on_vad_change=None):
    """Run CustomTkinter on main thread, asyncio session on background thread.

    session_coro_factory(press_event, release_event, stop_event,
                         update_status, update_level, get_device,
                         append_chat,
                         start_chat_stream, append_chat_stream,
                         end_chat_stream) -> coroutine
    """
    try:
        import sounddevice as sd
        sd.query_devices()
    except Exception:
        pass

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")

    loop = asyncio.new_event_loop()
    press_event = asyncio.Event()
    release_event = asyncio.Event()
    stop_event = asyncio.Event()

    root = ctk.CTk()
    root.withdraw()

    panel = CoHostGUI(
        root, loop, press_event, release_event, stop_event,
        initial_device=initial_device,
        voices=voices, current_voice=current_voice,
        on_voice_change_cb=on_voice_change,
        personalities=personalities,
        current_personality=current_personality,
        on_personality_change_cb=on_personality_change,
        on_new_conversation_cb=on_new_conversation,
        on_mic_change_cb=on_mic_change,
        initial_chat=initial_chat,
        initial_vad=initial_vad,
        on_vad_change_cb=on_vad_change,
    )

    avatar = AvatarWindow(root)
    panel._avatar = avatar

    def _bg():
        asyncio.set_event_loop(loop)
        coro = session_coro_factory(
            press_event, release_event, stop_event,
            panel.update_status, panel.update_level,
            panel.get_device, panel.append_chat,
            panel.start_chat_stream, panel.append_chat_stream,
            panel.end_chat_stream,
            avatar.set_mouth_open,
        )
        try:
            loop.run_until_complete(coro)
        except KeyboardInterrupt:
            pass
        finally:
            loop.close()
            root.after(0, root.quit)

    threading.Thread(target=_bg, daemon=True).start()
    root.mainloop()
