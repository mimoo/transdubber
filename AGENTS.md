# Agent Notes for transdub_videos / cohost

## Session pipeline (cohost/session.py)

A turn runs three overlapped stages connected by asyncio queues:
LLM events → `sentence_queue` → synth worker (TTS/SFX) → `playback_queue` → playback worker.

- The **playback worker owns the thinking pad and Thinking/Speaking status**: the pad
  plays whenever playback is idle and `_thinking_wanted` is set; it stops (with a 50ms
  CoreAudio settle) before speech plays. Don't start/stop the pad elsewhere mid-turn.
- The Claude Code stream starts **while the quick reaction is still playing** — do not
  reintroduce a wait between the Haiku reaction and `llm.stream()`.
- Barge-in: cancelling the consumer task closes the `llm.stream()` generator, whose
  `finally` in `_run_claude` **terminates the claude subprocess**. Any refactor must keep
  the generator-close → subprocess-kill chain intact.
- `ClaudeLLM` resumes the previous Claude Code session via `--resume <session_id>`
  (captured from stream-json events). A failed resume retries once with a fresh session
  seeded from the local transcript. `reset()` drops the session id.
- Recorders (`cohost/audio.py`) are **callback-based** — never do blocking
  `stream.read()` on the asyncio loop. `_CaptureEngine` handles both push-to-talk and
  open-mic VAD (adaptive noise floor, pre-buffer, silence hangover).
- Tests: `uv run pytest tests/` — covers SentenceBuffer, TTS cleaning, SFX interleaving,
  LLM history/prompts, personalities, preferences, and the VAD engine.

## Project structure

- `cohost/` — main Python package for the "cohost" voice assistant GUI
- `cohost/gui.py` — CustomTkinter GUI with a 3D low-poly avatar rendered on a tkinter Canvas
- `cohost/mesh.py` — shared mesh geometry builder (pure math, no GUI deps)
- `cohost/cli.py` — CLI entry point (`uv run python -m cohost.cli --gui`)
- `render_poly.py` — standalone PIL-based renderer for previewing the avatar mesh to PNG
- Package manager: `uv` (use `uv run python ...` to execute)

## 3D avatar rendering (painter's algorithm + draw layers)

Both `gui.py` and `render_poly.py` render the same mesh using **painter's algorithm** (z-sort, back-to-front). There is no z-buffer. Feature/head z-fighting is solved with **explicit draw layers**:

- `mesh.py` exports `face_layers` (face index → layer) in `anim_indices`: head shell = 0, sclera/brows/mouth/blush/nose = 1, pupils = 2, eye highlights = 3.
- Both renderers sort by `avg_z + LAYER_SORT_EPS * layer` (`_LAYER_SORT_EPS = 2.5` in gui.py, `LAYER_SORT_EPS` in render_poly.py — keep in sync), so feature faces always paint above the head surface beneath them, and highlights above pupils above sclera. Never rely on geometric offsets alone for ordering.
- Angle-based edge culling still hides `clip_faces` features near the silhouette (`cz / sqrt(cx² + cz²) < 0.25`), and backface culling (`nz_n < 0`) hides faces pointing away.
- Shading is a **directional light** `_LIGHT = (-0.35, -0.5, 0.79)` (same constant in both renderers): `bright = 0.45 + 0.62 * max(0, n·L)`, plus a per-face dither keyed on the *face index* (stable across sort-order changes — don't key it on draw order or it flickers).
- **Mirrored features flip triangle winding**: quads built from `side * x` coordinates must reverse their corner order for one side (see the eyebrow builder) or one triangle gets backface-culled.
- **Always test renders at multiple angles** (0°, ±34°, ±57°, plus ±pitch) — the GUI allows up to ~±57° yaw via mouse tracking + idle animations. Use `render_poly.py` for quick iteration: `uv run python render_poly.py output.png <yaw> <pitch>`

## Animation system

- Mesh is built once, vertices are copied and modified each frame
- `anim_indices` dict tracks vertex ranges: `eye_starts`, `pupil_starts`, `highlight_starts`, `mouth_start`
- `*_vcounts` lists track vertex counts for subdivided features (not always 4)
- Blink: squashes all eye/pupil/highlight vertices to `eye_y`
- Gaze: shifts pupil vertices by `pdx` in x
- Mouth: expands/contracts the 4 mouth vertices based on `_mouth_open`
- Motion is **eased**: `_gaze_sx/_gaze_sy` (mouse gaze), `_yaw_s/_pitch_s` (poly head), and
  `_mouth_open` all lerp toward targets each frame (`set_mouth_open` only sets `_mouth_target`).
  Frame interval is 80ms while speaking, 100ms otherwise.

## Common pitfalls

- The `_poly_data` dict in gui.py is built once via `_build_poly_mesh()` and cached — if you change mesh.py, the GUI needs a restart
- gui.py uses tkinter Canvas polygon drawing; render_poly.py uses PIL — both must implement the same z-sort, backface cull, and edge-clip logic
- Face tuples are `([vertex_indices], color_hex)` — changing this format requires updating both renderers
- The `clip_faces` set (face indices for edge-clippable features) is part of `anim_indices` and must be passed through to renderers
