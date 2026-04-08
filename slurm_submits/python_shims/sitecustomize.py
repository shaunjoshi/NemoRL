"""Launcher compatibility shims for worker Python processes.

This keeps Megatron compatible with Transformer Engine builds that require the
`transformer_engine.pytorch` submodule to be imported before `te.pytorch`
becomes available on the parent package.
"""

try:
    import transformer_engine as _te

    if not hasattr(_te, "pytorch"):
        import transformer_engine.pytorch as _te_pytorch

        if not hasattr(_te, "pytorch"):
            _te.pytorch = _te_pytorch
except Exception:
    # Leave startup untouched when Transformer Engine is unavailable so other
    # launchers are not blocked by this compatibility shim.
    pass
