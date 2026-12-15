# Tested & Verified support scope

Red Hat validates the Mistral Large Instruct 2411 integration with KServe on
OpenShift AI. The deployment uses an operator-supplied runtime image pinned
by digest. Verify the selected image with the deployment checks before
using it in production.

Multi-model serving, autoscaling, and LoRA adapters are outside the validation
scope. The shipped ServingRuntime sets `multiModel: false`. The
[InferenceService template](../src/mistral_validation/templates/inference-service.yaml)
sets `minReplicas` and `maxReplicas` to `1`, fixing the predictor replica count.

The [installation guide](../README.md)
and [extended verification guide](verification.md) describe the deployment and
checks.
