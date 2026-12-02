# Independent high-resolution sampler

`Krea 2 Turbo Flow-Aligned Regenerate` adds `highres_sampler_name`, appended
after all existing inputs. `same_as_planner` (default) keeps the previous
behavior; any listed solver runs every higher-resolution pass (trajectory,
img2img and native-refine stages, single-stage pass, later spectral-progressive
segments) while `sampler_name` keeps running the planner. Each pass starts a
fresh native solver. Stage logs report the effective sampler of every pass.

A typical use is `sa_solver_pece` for the planner with `sa_solver` for the
high-resolution passes: a 2-step high-resolution pass then costs 2 model
evaluations instead of 3. Quality and timing of this combination need
validation on the target hardware.

See [Independent high-resolution sampler](../krea2-highres-sampler.md).
