"""Shared prerequisites for model capacity checks."""

from .serving import MODEL


def effective_gpu_count(oc, namespace) -> int:
    """Read the deployed GPU limit, requiring a matching request when specified."""
    service = oc.get("inferenceservice", MODEL, "-n", namespace)
    resources = service["spec"]["predictor"]["model"]["resources"]
    count = int(resources["limits"]["nvidia.com/gpu"])
    if count < 1 or int(resources.get("requests", {}).get("nvidia.com/gpu", count)) != count:
        raise ValueError()
    return count
