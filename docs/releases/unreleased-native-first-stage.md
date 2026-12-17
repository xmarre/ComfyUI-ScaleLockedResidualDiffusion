# Native Krea 2 first-stage restarts

Both completed-planner sources support all listed Krea 2 samplers at full
blend, on either the release suffix or a custom first-stage grid. Independent
noise separates forward corruption and stochastic increments from the planner.
Euler retains partial blends. Existing trajectory replay, widget order and
defaults are unchanged. Noise preparation uses a local generator and no
longer resets the global PyTorch stream. See the [solver matrix and validation
graphs](../krea2-highres-sampler.md#first-trajectory-stage-source-first_stage_source-experimental).
