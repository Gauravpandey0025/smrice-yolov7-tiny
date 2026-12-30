# init
# PyTorch >= 2.6 defaults torch.load(weights_only=True), which cannot unpickle
# YOLOv7 checkpoints (they store full model objects). Restore the old default.
import functools as _functools
import torch as _torch
if not getattr(_torch.load, '_yolov7_patched', False):
    _orig_load = _torch.load
    @_functools.wraps(_orig_load)
    def _load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return _orig_load(*args, **kwargs)
    _load._yolov7_patched = True
    _torch.load = _load
