"""Sanity tests for the poly avatar mesh builder."""
from cohost.mesh import build_poly_mesh


def test_mesh_indices_in_range():
    V, F, idx = build_poly_mesh()
    for indices, color in F:
        assert len(indices) == 3
        for i in indices:
            assert 0 <= i < len(V)
        assert color.startswith("#") and len(color) == 7


def test_anim_indices_valid():
    V, F, idx = build_poly_mesh()
    for key in ("eye_starts", "pupil_starts", "highlight_starts"):
        counts = idx[key.replace("_starts", "_vcounts")]
        assert len(idx[key]) == len(counts)
        for start, count in zip(idx[key], counts):
            assert 0 <= start and start + count <= len(V)
    # two eyes, two pupils, four highlights (main + sparkle per eye)
    assert len(idx["eye_starts"]) == 2
    assert len(idx["pupil_starts"]) == 2
    assert len(idx["highlight_starts"]) == 4
    # mouth is a single animatable quad
    assert idx["mouth_start"] + 4 <= len(V)


def test_clip_faces_and_layers_reference_real_faces():
    V, F, idx = build_poly_mesh()
    assert idx["clip_faces"], "expected some edge-clippable feature faces"
    for fi in idx["clip_faces"]:
        assert 0 <= fi < len(F)
    layers = idx["face_layers"]
    assert layers, "expected feature faces to carry draw layers"
    for fi, layer in layers.items():
        assert 0 <= fi < len(F)
        assert layer in (1, 2, 3)
    # highlights must draw above pupils, pupils above sclera
    assert max(layers.values()) == 3


def test_all_vertices_are_3d():
    V, _, _ = build_poly_mesh()
    for v in V:
        assert len(v) == 3
