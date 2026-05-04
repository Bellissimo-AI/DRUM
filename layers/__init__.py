__all__ = ['BEVDepthHead']


def __getattr__(name):
    if name == 'BEVDepthHead':
        from .heads.bev_depth_head import BEVDepthHead
        return BEVDepthHead
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
