# Independent high-resolution sampler

`Krea 2 Turbo Flow-Aligned Regenerate` adds `highres_sampler_name`, appended
after all existing inputs. `same_as_planner` (default) keeps the previous
behavior; any listed solver runs every higher-resolution pass (trajectory,
img2img and native-refine stages, single-stage pass, later spectral-progressive
segments) while `sampler_name` keeps running the planner. Each pass starts a
fresh native solver. Stage logs report the effective sampler of every pass.

A typical use is `sa_solver_pece` for the planner with `sa_solver` for the
high-resolution passes: a fresh n-step high-resolution pass then costs n model
evaluations instead of 2n−1, and a first trajectory stage with r released
steps r instead of 2r (with `sa_corrector_order > 0`, unmasked, before
Spectrum forecasts). With adaptive regeneration modes the high-resolution
sampler also changes the restart grids chosen from the intermediate latent;
compare samplers with `regeneration_mode=trajectory` and identical explicit
stage resolutions as well as end to end. Quality and timing of this
combination need validation on the target hardware.

See [Independent high-resolution sampler](../krea2-highres-sampler.md).
