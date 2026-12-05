"""ONNX Runtime provider list with sensible defaults for InsightFace / DLC."""

from __future__ import annotations

from typing import Any, List, Union

import modules.globals

ProviderEntry = Union[str, tuple]


def configured_ort_provider_list() -> List[ProviderEntry]:
    """Build provider list for insightface.model_zoo.get_model and FaceAnalysis.

    CUDA EP defaults to HEURISTIC conv search — EXHAUSTIVE is very slow on large inputs.
    """
    out: List[ProviderEntry] = []
    for p in modules.globals.execution_providers:
        if p == "CUDAExecutionProvider":
            out.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            )
        else:
            out.append(p)
    return out
