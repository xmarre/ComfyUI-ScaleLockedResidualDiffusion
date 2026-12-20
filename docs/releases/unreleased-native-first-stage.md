# Native Krea 2 first-stage restarts

Both completed-planner sources support all listed Krea 2 samplers at full
blend, on either the release suffix or a custom first-stage grid. Independent
noise separates forward corruption and stochastic increments from the planner.
Euler retains partial blends. Full-blend interpolation passes the resized
output-space latent directly to ComfyUI, preserving its native exact-zero
empty-latent guard and avoiding a redundant affine round trip. Existing
trajectory replay, widget order and defaults are unchanged. Noise preparation
uses a local generator and no longer resets the global PyTorch stream. See the
[solver matrix and validation
graphs](../krea2-highres-sampler.md#first-trajectory-stage-source-first_stage_source-experimental).
