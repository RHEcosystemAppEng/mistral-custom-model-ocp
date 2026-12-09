# Tested & Verified support scope

Red Hat validates the Mistral Large Instruct 2411 integration with KServe on
OpenShift AI. The vendor supplies the runtime image, and the
[ServingRuntime template](../src/mistral_validation/templates/serving-runtime.yaml)
pins it by digest. Red Hat does not own, build, or support the runtime image.
This validation makes no FIPS compliance claim for the vendor-managed image.

Multi-model serving, autoscaling, and LoRA adapters are outside the validation
scope. The shipped ServingRuntime sets `multiModel: false`. The
[InferenceService template](../src/mistral_validation/templates/inference-service.yaml)
sets `minReplicas` and `maxReplicas` to `1`, fixing the predictor replica count.

The tracking reference is `RHAIRFE-3740`. The [installation guide](../README.md)
and [extended verification guide](verification.md) describe the deployment and
checks.
