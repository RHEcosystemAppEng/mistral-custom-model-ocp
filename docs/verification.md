# Extended deployment verification

Start with the [installation guide](../README.md). These checks are optional for
a basic deployment. Restart verification deletes the serving pod, so run it
when disruption is acceptable.

Use the same namespace, PVC, image set, and configuration throughout a run.
With an active `oc` login that has model access, the external-route checks use the
HTTPS route advertised by the InferenceService. An explicit `RHOAI_TOKEN` takes
precedence and is required when you supply `ROUTE_URL`. If you export a token,
run `unset RHOAI_TOKEN` after the checks.
Use `make validate` to verify that the route rejects unauthenticated requests
and serves authenticated chat. The capacity checks resolve the HTTPS endpoint
from a Ready InferenceService configured for platform authentication, then send
their authenticated workloads directly.
Reports are written under `reports/` by default; set `REPORT_DIR` to override it.
Keep reports private and out of Git.

## Restart recovery

With a ready InferenceService and predictor pod, run:

```sh
make restart-verify NAMESPACE=mistral-custom-model-ocp SERVING_TIMEOUT=3600s
```

The command deletes the current predictor pod and waits for a pod with a new
Kubernetes UID. It verifies that the replacement mounts the existing model PVC
read-only, observes the replacement unready while loading, then requires the
replacement pod and InferenceService to become Ready within `SERVING_TIMEOUT`.
A chat request through the KServe Service must
also succeed. This operation does not run weight preparation or reinstall the
InferenceService. It requires a single ready predictor pod before deletion.

Each attempt writes a `restart-*.json` report under `REPORT_DIR` (default
`reports/`). The report records when the replacement appeared, time from pod
deletion to readiness, inference validity, and a fixed failure detail when
recovery fails. An already Ready replacement cannot establish the loading
transition and is reported as unverified. The report contains no prompt,
response, model weights, or tokens.

## Concurrent requests

With an active `oc` login that has model access, run:

```sh
make concurrency-check NAMESPACE=mistral-custom-model-ocp
```

The command releases 20 worker threads at a barrier to send 20 authenticated,
short chat requests to the external HTTPS route. It requires all 20 to return
HTTP 200 and a valid assistant response from
`mistralai/mistral-large-instruct-2411`. Each request has a 120-second deadline,
including connection, headers, and response body; TLS verification stays enabled
and redirects are not followed.

This is separate from the near-32K context check: it uses short prompts and at
most 16 output tokens per request. It demonstrates concurrent client requests;
it does not measure the server scheduler's simultaneous resident sequences.

`reports/concurrency-*.json` records the deployed InferenceService model's GPU
limit as `effective_gpu_count` (requiring a matching request if specified), the
request count, batch elapsed time, deadline, and every request's ID, elapsed time,
HTTP status, and outcome. Local `GPU_COUNT` does not override the observed GPU
count. Set `REPORT_DIR` to choose another directory. The report omits
credentials, URLs, prompts, and response content. Success prints `PASS` and
exits zero; any invalid response,
HTTP error, timeout, transport failure, failed prerequisite, or report write
failure exits nonzero. Per-request outcomes distinguish rejected authentication,
other HTTP errors, invalid chat/model responses, timeouts, and transport errors.
For failures, check token access, predictor readiness, route/TLS connectivity,
and model logs as appropriate. Run this check against the effective deployment to assess its capacity.

## Near-32K context

Run this check separately from concurrency:

```sh
make context-check NAMESPACE=mistral-custom-model-ocp
```

The command uses authenticated `POST /tokenize` requests to measure synthetic
padding with the server's chat template and generation prompt. This uses the
[vLLM tokenization API](https://docs.vllm.ai/en/v0.6.3.post1/serving/openai_compatible_server.html).
The endpoint must be accessible through the protected route and return a token
count and `max_model_len` of 32768. A missing endpoint, malformed measurement,
or different model length fails explicitly; the command does not estimate tokens
from character or word counts.

The measured input plus 16 reserved output tokens must be between 32640 and
32768 tokens, inclusive. The command searches padding lengths, then sends one
authenticated chat inference request with exactly those measured messages and
no prompt truncation. It requires HTTP 200, the intended model, a nonempty
assistant response, and usage counts matching the measured input with 1–16
generated tokens. This verifies near-limit inference, without assessing recall
or answer quality across the context. TLS verification stays enabled and
redirects are not followed. Each HTTP operation has a 120-second socket timeout;
this is not a deadline for the entire measurement and inference workflow.

`reports/context-*.json` records the deployed InferenceService's GPU limit
(requiring a matching request if present), configured and observed model lengths,
measurement method, measured input count, output reservation, returned usage,
inference elapsed time, HTTP statuses, and outcome. Local `GPU_COUNT` does not
override the observed GPU count. Set `REPORT_DIR` to choose another location.
Reports and console output omit credentials, URLs, prompts, token IDs, response
bodies, and model content.

Success exits zero. Failed prerequisites, measurement, authentication, HTTP
rejection, transport, response validation, usage mismatch, or report writes exit
nonzero. Inspect the report's `result` and HTTP statuses to distinguish these
failures, then check endpoint access, route connectivity, predictor capacity,
and model logs as appropriate. Run this check against the effective deployment to assess its near-32K capacity.
