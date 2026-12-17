"""Stub: the vision path is not part of the golden run (vision_n_layers = 0)."""
class ViT:  # noqa
    def __init__(self, *a, **k): raise RuntimeError("vision is not used")
class Aligner(ViT): pass
