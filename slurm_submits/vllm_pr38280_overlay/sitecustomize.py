import importlib.abc
import importlib.util
import pathlib
import sys


OVERLAY_ROOT = pathlib.Path(__file__).resolve().parent
PATCH_ROOT = OVERLAY_ROOT / "patches"

base_vllm_spec = importlib.util.find_spec("vllm")
if base_vllm_spec is not None and base_vllm_spec.origin is not None:
    BASE_VLLM_ROOT = pathlib.Path(base_vllm_spec.origin).resolve().parent
else:
    BASE_VLLM_ROOT = None


class _OverlayFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._modules = {
            "vllm.config.cache": ("vllm/config/cache.py", False),
            "vllm.utils.torch_utils": ("vllm/utils/torch_utils.py", False),
            "vllm.v1.attention.backend": ("vllm/v1/attention/backend.py", False),
            "vllm.v1.attention.backends.flash_attn": (
                "vllm/v1/attention/backends/flash_attn.py",
                False,
            ),
            "vllm.model_executor.layers.quantization": (
                "vllm/model_executor/layers/quantization/__init__.py",
                True,
            ),
            "vllm.model_executor.layers.quantization.turboquant": (
                "vllm/model_executor/layers/quantization/turboquant.py",
                False,
            ),
            "vllm.v1.attention.ops.triton_turboquant": (
                "vllm/v1/attention/ops/triton_turboquant.py",
                False,
            ),
        }

    def find_spec(self, fullname, path=None, target=None):
        entry = self._modules.get(fullname)
        if entry is None:
            return None

        rel_path, is_package = entry
        file_path = PATCH_ROOT / rel_path
        if not file_path.exists():
            return None

        if not is_package:
            return importlib.util.spec_from_file_location(fullname, file_path)

        package_dir = file_path.parent
        search_locations = [str(package_dir)]
        if BASE_VLLM_ROOT is not None:
            original_dir = BASE_VLLM_ROOT / "model_executor" / "layers" / "quantization"
            if original_dir.exists():
                search_locations.append(str(original_dir))
        return importlib.util.spec_from_file_location(
            fullname,
            file_path,
            submodule_search_locations=search_locations,
        )


if PATCH_ROOT.exists():
    sys.meta_path.insert(0, _OverlayFinder())
