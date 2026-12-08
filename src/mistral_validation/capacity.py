"""Shared prerequisites for model capacity checks."""

from .serving import MODEL
from .support import save_report
from .validation import validated_chat_endpoint


def effective_gpu_count(oc, namespace) -> int:
    """Read the deployed GPU limit, requiring a matching request when specified."""
    service = oc.get("inferenceservice", MODEL, "-n", namespace)
    resources = service["spec"]["predictor"]["model"]["resources"]
    count = int(resources["limits"]["nvidia.com/gpu"])
    if count < 1 or int(resources.get("requests", {}).get("nvidia.com/gpu", count)) != count:
        raise ValueError()
    return count


def capacity_preamble(oc, namespace, route_url, token, report_dir, oc_error,
                      evidence) -> tuple[str | None, str | None]:
    """Return the validated endpoint or a failure detail, and record the deployed GPUs."""
    endpoint = validated_chat_endpoint(oc, namespace, route_url, token, report_dir, oc_error)
    if endpoint is None:
        return None, "protected route precheck failed; inspect validation report"
    try:
        evidence["effective_gpu_count"] = effective_gpu_count(oc, namespace)
    except (oc_error, KeyError, TypeError, ValueError):
        return None, "cannot establish deployed GPU allocation; inspect InferenceService"
    return endpoint, None


def save_capacity_report(report_dir, namespace, evidence, prefix, detail):
    evidence["failure_detail"] = detail
    return save_report(report_dir, namespace, evidence, prefix)
