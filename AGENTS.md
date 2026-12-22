# autolens_inference — Agent Instructions

This repo is the single home for **PyAutoLens inference measurement**: which non-linear
search — gradient-free or gradient-based — finds the right lens model, how reliably, and
at what cost, on CPU and on A100 GPUs. It is the sibling of
[`autolens_profiling`](https://github.com/PyAutoLabs/autolens_profiling), which owns
likelihood **timing**; this repo owns everything downstream of one likelihood call:
samplers, pipelines, convergence, reliability, and the wall-clock price of an answer.

It is a collection of standalone scripts, **not** an installable package — there is no
`pyproject.toml`. These are the canonical, agent-agnostic instructions. `README.md` is the
human-facing overview; `CORTEX.md` says where the rulings of record live.

Inference campaign intent and pending domain tasks are managed by
[PyAutoInsight](https://github.com/PyAutoLabs/PyAutoInsight). Its `CHECKIN.md` is the
single-chat entry point; existing project drivers still execute runs.
[PyAutoCortex](https://github.com/PyAutoLabs/PyAutoCortex) retains authoritative run
records, observations and human conclusions in `projects/autolens_inference.md`,
registered under the `projects.yaml` key `autolens_inference`. Link these records;
do not maintain competing scientific conclusions in Insight. Code changes and bounded
implementation PR lifecycle remain PyAutoMind development work.

## Nothing is inherited

This repo restarted **from scratch on 2026-09-10**. It is the successor to the retired
Cortex project `inference_programme`, and none of that programme's material came across:
no baselines, no tolerance tables, no target-id code, no result JSONs, no searches
framework, no notes. **The retired programme's evidence is never cited here** — not in a
result, not in a wall-clock justification, not in a ruling. Every number this project
stands on is measured in this repo, by a run it can name. If you find yourself reaching
for a number from `inference_programme`, the honest move is to measure it again.

## Repository Structure

Scripts are laid out **dataset-class first, task second**, mirroring the
`autolens_workspace*` taxonomy:

```
scripts/
  <dataset_class>/          imaging/ interferometer/ point_source/ — one folder per
                            PyAutoLens dataset family. Imaging is the priority.
    <variant>/validation/   Full SLaM pipeline runs (the base-run tier)
    <variant>/samplers/     Single-search and sampler leaves
  misc/                     Dataset-agnostic material + each task's shared framework:
                            misc/simulators/ (dataset simulators), misc/slam/ (the
                            validation drivers: _core + one stage builder per family,
                            see its README), misc/tooling/
                            (build_readme.py), misc/wall/ (SLURM --time budget gate),
                            misc/test/ (the pytest suite the lint gate runs)
_inference_cli.py           Shared CLI / JSON / auto-simulate helper imported by every leaf
instruments/                Instrument definitions (pixel scale, shape) used to frame results
config/                     PyAutoConf overrides for runs launched from this repo
hpc/                        hpc/sync (laptop-side RAL driver) + SLURM submit scripts
results/                    Committed result rows, mirroring scripts/<dataset_type>/<variant>/:
                            results/<dataset_type>/<variant>/<instrument>/validation/
                              <model_variant>/<setup_id>/seed_<n>/stages.json
                            results/<dataset_type>/<variant>/<instrument>/samplers/
                              <model_variant>/<sampler>/explicit/<setup_id>/seed_<n>/search.json
                            (+ results/misc/ for simulator summaries, logs, experiments)
archive/YYYY/MM/<slug>/     Superseded rows kept for the record (read as archived)
catalogue/                  migration_2026_10.json: old path -> new path for the 2026-10 move
output/                     PyAutoFit run output — KEPT here (see below), gitignored;
                            dataset class, instrument, then pipeline:
                            output/autolens/<dataset_class>/<instrument>/slam/
                              <variant>/<config_name>/seed_<n>/
                            (+ output/autolens/{prepared,experiments,experiment_sources}/)
wiki/project/               The Cortex ledger (state.md) + its journal-entry template
```

**The instrument is a flag, never a directory.** `--instrument hst` selects the preset;
there is no `scripts/imaging/slam/hst/`. Instruments are columns in a table, and putting
one in a path forces the tree to be re-cut every time a preset is added.

**A leaf may name a run *variant* of an instrument's cell.** `scripts/imaging/slam/` holds
two leaves: `hst.py` (the workspace-default 28x28 rectangular mesh) and `hst_delaunay.py`
(1250-vertex Delaunay). They are one runner and differ by one argument, so the second exists
for a reason that has nothing to do with code reuse: **the wall gate derives a submit's cell
from the script path it invokes, and `scripts/misc/wall/rates.py` keys measured step rates by
that cell**. Cell id = cost profile = rate key, so a model whose per-evaluation cost differs
needs its own leaf or it inherits a `--time` justified on someone else's measurement. Split a
leaf when the cost profile changes; never merely because a flag changed.

**The run variant is a path level, `<variant>`, between the instrument and the config name**
— in `results/`, in the PyAutoFit `output/` tree, and as a field of the `target` id
(`hst/slam5_slam_delaunay/seed0`). It says *what was fitted*, where the config name says
*what ran it*. It exists because rows group into a parity row by `target`: without it, a
mesh experiment would sit in the base run's directory and its parity group and read as just
another backend of the same fit. `--mesh {rect,delaunay}` / `--mesh-pixels N` resolve it;
`rect` at 28 is `slam_base`, the baseline; `delaunay` at its default 1250 Hilbert vertices
is `slam_delaunay`, the standard SLaM Delaunay chain; everything else names itself
(`delaunay_1500`, `rect_40`). Rows written before 2026-10-19 carry the old Delaunay name
`delaunay_1250`.

**Import model.** Leaves sit several levels below the repo root, so each finds the root by
walking up to the directory containing `ruff.toml` (a depth-proof sentinel) and puts both
the **repo root** and **`scripts/misc/`** on `sys.path`. That keeps the shared libraries
importable by their top-level names with no per-file path math: `_inference_cli` and
`instruments` (repo root), `simulators` / `wall` (under `scripts/misc/`).

## Config names and parity rows

Every run carries a `--config-name` built from a fixed grammar:

```
{local,hpc_a100,hpc_ral}_{jax_cpu,numba_cpu,jax_gpu}_{dense,sparse,na}_{fp64,mp}[_{nufft,wtilde}]
```

- **where** — `local` (this laptop), `hpc_a100` (RAL, `gpu` partition — the A100 legs) or
  `hpc_ral` (RAL CPU node, `ral` partition — the numba_cpu legs from 2026-10-19 on). Older
  CPU rows still carry `hpc_a100` because the prefix once meant "on RAL"; never read it as
  an A100 on a `numba_cpu` / `jax_cpu` row.
- **backend** — `jax_cpu`, `numba_cpu`, or `jax_gpu`.
- **inversion** — `dense` (mapping matrix), `sparse` (w-tilde operator) or `na` (a
  likelihood with no linear inversion: point source, cluster).
- **precision** — `fp64`, or `mp` for the targeted mixed-precision paths.
- **transformer** (optional) — `nufft` (dense) or `wtilde` (sparse), only on a
  visibility-space likelihood (`--transformer`). The setup id is the name less
  `where`, as the Pulse reference spells it (`jax_cpu_na_fp64`,
  `numba_cpu_sparse_fp64_wtilde`); each leaf accepts only its likelihood's setups.

A **parity row** is the unit this repo reasons in: a set of runs that share one *target* —
same dataset, same model, same pipeline, same seed — and differ **only** in the config
name. The backend is a **column, never a reason to split a table**. If two rows cannot sit
side by side under one target because their setups differ in something the config name
does not carry, that difference is a bug in the run, not a new table: fix the run.
The first parity row is the 5-stage HST SLaM chain across
numba-CPU / JAX-CPU / A100 × dense / sparse.
The lens-light mode (`--lens-light linear|fixed|both`) is a run **variant**, never a
config: `fixed` names its own variant (`slam_base_light_fixed`) and its own parity rows.

## Backend facts (get these wrong and the parity row is a lie)

- **`use_jax=`** is a keyword on each `Analysis`. It defaults to `True`. The
  `numba_cpu` leg must pass `use_jax=False` explicitly on *every* Analysis a pipeline
  builds — one missed stage silently makes that stage a JAX run.
- **`PYAUTO_DISABLE_JAX=1`** disables JAX process-wide. It is the belt to `use_jax=False`'s
  braces on a numba leg; it is not a substitute, because it does not change what an
  `Analysis` reports about itself.
- **Sparse is two different calls.** Under JAX (on any device) it is
  `dataset.apply_sparse_operator()`; under numba it is
  `dataset.apply_sparse_operator_cpu()`. Calling the JAX one on a numba leg does not
  error — it produces a leg that is neither.
- **`JAX_PLATFORMS` and `JAX_ENABLE_X64` must be exported explicitly in every sbatch
  script.** A GPU job that does not set `JAX_PLATFORMS=cuda,cpu` can silently fall back to
  CPU and report a "GPU" wall clock that is nothing of the kind, and a job that does not
  set `JAX_ENABLE_X64=True` runs an `fp64` config in fp32.
- **`NPROC=$SLURM_CPUS_PER_TASK`** in every sbatch script: `NPROC` throttles JAX's CPU
  thread pool, and an unset one lets a job take the whole node.
- **A shared stage is a declared departure, named in the row.** `--stages-from
  <config>:source_lp` loads the parametric `source_lp[1]` from another config's completed
  chain (the clean-slate numba_cpu legs share the jax_cpu dense one, human decision
  2026-10-17). The stage entry carries `shared_from_config` and `fitted_backend`, the row's
  `chain_wall_s` excludes it (`chain_wall_excludes`), and its wall is never cited as this
  config's. Only `source_lp` may be shared, because a pixelized stage's inversion is the thing
  being compared. An incomplete shared stage exits 3 and is never refitted.

## Outputs are KEPT

Unlike `autolens_profiling`, this repo **keeps its run output**. Inference is judged on
the posterior, the samples and the convergence history, not on a single number, so the
`config/general.yaml` shipped here sets:

```yaml
hpc:
  hpc_mode: false        # do NOT delete the unzipped output tree
output:
  remove_files: false    # keep every per-stage file
  samples_to_csv: true
```

Budget roughly **150 MB per 5-stage lens per leg**. `output/` is gitignored: it is bulk
run state, kept on disk and pulled from RAL, never committed. What *is* committed is the
small result row under `results/<dataset_type>/<variant>/<instrument>/validation/<model_variant>/<setup_id>/`
or `results/<dataset_type>/<variant>/<instrument>/samplers/`.

## RAL, and getting runs back

The RAL copy of this repo is a **git clone** at `/mnt/ral/jnightin/inference/autolens_inference`, not
an rsync target.

- **Code goes over with `git pull` on the login node.** There is deliberately no
  `hpc/sync push`; running it prints the real procedure and exits non-zero.
- **Results and output come back with `hpc/sync pull`** (`cp hpc/sync.conf.example
  hpc/sync.conf` first; `sync.conf` is gitignored). `output/` and `results/` map 1:1 onto
  the local checkout, and RAL's `hpc/batch_{gpu,cpu}/{output,error}` land under
  `logs/{output,error}`.
- **Results are committed locally**, from this checkout, by a human reading them.
  A worker may commit results on a branch and open a PR; the human's merge of that PR at
  `/prm` counts as the human reading and committing them. A job on RAL never commits
  results.
- **Partitions:** the A100s are on `--partition=gpu`. The CPU partition is `ral`. There is
  **no `cpu` partition on RAL**; a submit that asks for one is rejected.
- **Campaign submits go through `hpc/sync act submit <campaign.yaml> [--stage S]
  [--indices SPEC] [--dry-run]`** (schema in `hpc/campaign.yaml.example`). Every `act`,
  a dry run included, appends one line to `campaign/<name>/actions.log` on RAL, and a CPU
  stage (no `gres`) on `gpu`, `ral,gpu` or `gpu,ral` is refused before anything runs or
  is logged. A session runs it only after the human's per-packet `/go` (PyAutoBrain
  `AUTONOMY.md`).
- The PyAuto* libraries resolve from the shared checkouts on `PYTHONPATH`
  (`source activate.sh`) and are updated with `HPCPullPyAuto` — never pip-installed.

Full detail in [`hpc/README.md`](hpc/README.md).

## Testing

The PR gate is `.github/workflows/lint.yml` on Python 3.12 (every PR + push to `main`).
Its headline lint is **ruff**, not black:

```bash
ruff check .
ruff format --check .
```

The same job also runs `scripts/misc/tooling/build_readme.py --check` (dashboard
idempotence), `scripts/misc/wall/check_submits.py --check` (every submit's `--time` is
justified per cell), `pytest scripts/misc/test -q`, a `lychee` link-rot check over the
`README.md` files, and a **smoke** leg that runs each simulator and the SLaM driver leaf
under `AUTOLENS_INFERENCE_SMOKE=1`. Every runnable script reads that variable at module top
and exits 0 straight after the import + setup section, so the smoke catches import-graph
breakage without running an inference. None of it produces result artifacts.

`.github/workflows/profile.yml` is `workflow_dispatch`-only and is **not** a PR gate. It
runs the `PYAUTO_TEST_MODE=1` witness for the SLaM driver — `numba_cpu × {dense,sparse}`
and `jax_cpu × dense` — asserting that each leg writes a five-stage result row, and uploads
those rows as an artifact. It runs `--instrument euclid`, never `hst`: the HST cell needs
~13 GB (dense) to ~21.6 GB (sparse) of RSS under JAX at `source_pix[1]`, which no hosted
runner has. The rows it writes are witnesses of the plumbing and are never committed.

## Sandboxed / restricted runs

If `numba` or `matplotlib` cannot write to the default cache locations, point them at
writable dirs:

```bash
NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib python3 scripts/misc/simulators/imaging.py
```

This is for local / sandboxed runs only. On RAL, never point caches at `/tmp` or `$HOME`
(both are the node's small root disk): `activate.sh` already sends every cache variable under
`/mnt/ral/jnightin/.cache` (`$PYAUTO_HPC_CACHE`), so submit scripts set none of them.

## Bulk-edit safety

When editing the same region across many scripts in one pass, only rewrite the targeted
region. **Never produce a whole-file write unless you have read the entire current file** —
a whole-file write from a header skim silently deletes every section below the header.

## Related Repos

- `../autolens_profiling` — the sibling repo that owns likelihood **timing**. A question
  about how long one likelihood call takes belongs there, not here.
- `../PyAutoLens` — the library being exercised (plus `../PyAutoGalaxy`, `../PyAutoArray`,
  `../PyAutoFit`, `../PyAutoNerves` on `PYTHONPATH`).
- `../PyAutoCortex` — the science ledger: tasks, runs and rulings for this project.
- `../autolens_workspace` — user-facing science scripts and tutorials.

## Task Workflows

When adding or updating a script, keep `ruff check .` and `ruff format --check .` clean
(the PR gate), write the result row under `results/`, and do not commit machine-specific
absolute paths. Flag any change that affects the source libraries or `autolens_workspace`
in your PR.

<!-- repos_sync:history:begin -->
## Never rewrite history

Never rewrite pushed history on any repo with a remote — no `git init` over a
tracked repo, no force-push to `main`, no fresh-start "Initial commit", no
`filter-repo` / `filter-branch` / `rebase -i` on pushed branches. To get a
clean tree: `git fetch origin && git reset --hard origin/main && git clean -fd`.
<!-- repos_sync:history:end -->

<!-- repos_sync:deliverable:begin -->
## Sessions end at their deliverable

A session ends when it reports its deliverable — never arm anything that
outlives the turn to wait for CI, a review or a merge: no `send_later`, no
`subscribe_pr_activity`, `CronCreate`, `ScheduleWakeup`, `/loop`, `RemoteTrigger`
create/update/run, or `Monitor` or background loop on GitHub. Judge once, report,
stop; the human re-runs `/prm` (or the batch review) when it is green. The one
exception, the shift cockpit's stream: PyAutoMind `policy/shift_cockpit_watch.md`.
Measured: five batch members armed hourly check-ins on 2026-08-31, and a mobile
`/prm` re-armed a 60-minute `send_later` all night on 2026-09-03, draining usage.
<!-- repos_sync:deliverable:end -->

<!-- repos_sync:filing:begin -->
## Where to file

Questions, help with code or an analysis, ideas, bug reports and results from a
user or collaborator — or an agent acting for one — go to
<https://github.com/orgs/PyAutoLabs/discussions> in the matching category
(Help & Questions, Ideas & Proposals, Bugs & Errors, Show and tell;
Announcements is maintainers-only), never to this repo's Issues. An agent never
runs `gh issue create` for such a report: it drafts the title, category and
body and hands them to the human (sessions cannot create Discussions). Only the
development flow — Mind prompt → `/start_dev` → `/create_issue` → one issue per
task → PR — opens issues here. Why: `PyAutoMind/policy/community_surface.md`.
<!-- repos_sync:filing:end -->

<!-- repos_sync:standards:begin -->
## Shared standards

Before changing a shared interface, consult the applicable
[organism standard](https://github.com/PyAutoLabs/PyAutoBrain/blob/main/docs/standards.md)
on demand, identify affected consumers, and validate their adoption. Change
generated guidance at its canonical source and regenerate.
<!-- repos_sync:standards:end -->
