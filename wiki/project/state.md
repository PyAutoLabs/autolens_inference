# autolens_inference — project state

The Cortex ledger for this repository (`PyAutoCortex/projects.yaml`, row
`autolens_inference`, `ledger: wiki/project/state.md`). Commentary, not the register:
where the ledger and a Cortex ruling disagree, the ruling counts.

> **Paths moved 2026-10-21 (autolens_inference#41).** The entries below keep the paths
> they were written with. Rows now live under
> `results/<dataset_type>/<variant>/<instrument>/{validation,samplers}/…`, the dated
> archives under `archive/YYYY/MM/<slug>/`, and logs and simulator summaries under
> `results/misc/`. Every old path resolves through
> [`catalogue/migration_2026_10.json`](../../catalogue/migration_2026_10.json).

## Science goal

**The base run.** Does the 5-stage HST SLaM chain give the same answer under every backend
we can run it on — numba-CPU, JAX-CPU and A100 GPU, each with the dense and the sparse
inversion — and what does each of those answers cost?

"The same answer" is the whole question. The six legs share a dataset, a model, a pipeline
and a seed; they differ only in the config name
(`{local,hpc_a100}_{jax_cpu,numba_cpu,jax_gpu}_{dense,sparse}_{fp64,mp}`), so any
disagreement between them is either a real numerical difference worth naming or a bug in
one of the legs. Until that row exists and agrees, nothing measured on top of it means
anything: it is the baseline every later inference improvement is measured *against*.

Beyond it, in order: which searches — with gradients and without — find that answer
faster and more reliably, from a cold start, across seeds; then the same questions for
interferometer and point-source data.

## Where we are

**2026-11-05: phase 4 of the likelihood-lifecycle epic is mostly in (4e ingest,
autolens_inference#59).** The rows of every completed phase-4 leg are committed: GPU 413924 and
413966–413982, the cores sweep 413911/413913/414141–414144, and the CPU legs 414145, 414147,
414149, 414152, 414154–414157, 414162, 414163, 414180 and 414189. That is 91 stages.json files.
`dashboard/walltime_validation.json` now holds 257 records: the 56 adopted 2026.10.17.1 records
plus 201 on 2026.10.25.1. Still running: eight array jobs (414148, 414151, 414153, 414156_1,
414158, 414159, 414161, 414362). The backend-parity layout for human rulings is
[p4_backend_parity.md](p4_backend_parity.md). The findings are in the 2026-11-05 journal entry.
The entries below this one are earlier history.

**2026-10-17: all six 2026-09-24 re-runs completed and the 12 post-speedup SLaM HST rows are live.**
RAL jobs 350674, 350675, 350678 and 350679 (A100, `jax_gpu` dense and sparse, both variants)
and 350682 and 350684 (`ral`, `numba_cpu` sparse, both variants) all ended `COMPLETED 0:0`
per sacct queried 2026-10-17. Each wrote `status: complete` rows for seeds 0 and 1 under
`results/slam/imaging/hst/{slam_base,delaunay_1250}/`. The A100 chain walls are
single-attempt measurements; the two `numba_cpu` arrays were requeued after their first
start, so each carries one `resumed` stage and its chain wall spans more than one attempt.
Execution completed; no scientific acceptance is implied by any row. The pre-speedup rows
stay under `results/archive/2026-09-24_pre_likelihood_speedup/`. See the 2026-10-17 journal
entry for the tables, the caveats and the proposed readings.

**Born 2026-09-10 — phase 3 of the `autolens-inference` epic shipped 2026-09-11 (PR
pending).**

- Phase 1 — **done**: the repo exists, is registered in the Mind, the Cortex, the Heart,
  the Brain and the org profile, has the profiling-shaped skeleton, and has a working
  `hpc/sync` link to a clone on RAL.
- Phase 2 — **done**: the retired `inference_programme` material in `autolens_profiling`
  was disposed of.
- Phase 3 — **shipped, PR pending**: the backend-parameterised SLaM driver
  (`scripts/misc/slam/_runner.py` + the `scripts/imaging/slam/hst.py` leaf), the per-stage
  result writer and its parity view, the six production submits plus the A100 rate probe,
  and the first measured rows in `wall/rates.py`.
- Phase 4 — **running**: the first Cortex task, `slam_hst_base` — the base run above, six
  legs × two seeds. **The two A100 legs are in**: `jax_gpu` × {dense, sparse} × seeds 0 and
  1, all five stages, `status: complete`, committed under
  `results/slam/imaging/hst/slam_base/`. The four CPU legs have not run.

`results/` therefore holds this repo's first real measurements — four complete chains, not
rates. They are **one backend of the parity row**, so they still do not answer the science
question above: with nothing to compare against, "the same answer under every backend" has
no second term. What they do establish is that the chain runs end to end on an A100 and
recovers the truth (worst `truth_delta_sigma` at `mass_total[1]` across the four legs:
1.33σ), and what a chain costs there.

The cell also grew a **run-variant level** (`results/.../<instrument>/<variant>/<config>/`):
the base run is `slam_base`, and the mesh under test is `delaunay_1250`, whose two A100
legs are being submitted — both inversion routes proven end to end in test mode, on a
Hilbert-drawn mesh of 1250 interior vertices plus a 30-point zeroed edge ring, and asking for
8 CPUs because this mesh's host callback deadlocks a narrow thread pool.

## Journal

Dated entries, newest last, one per piece of work. Template:
[`_template.md`](_template.md).

### 2026-09-10 — repo born

**What ran.** Nothing scientific. The repo was created on github.com, cloned into the
workspace, and given the skeleton: root `ruff.toml` sentinel, `_inference_cli.py`,
`instruments/`, the three simulators, the README auto-table renderer, the SLURM `--time`
budget gate, `hpc/sync` and the `gpu` / `ral` submit templates, lint + profile workflows.

**What we learned.** Nothing yet — by construction. The one decision worth recording is
that **nothing is inherited**: the retired `inference_programme`'s baselines, notes,
tolerance tables, target code and run JSONs do not come across, and its evidence is never
cited here. The human does not trust those runs, and a benchmark repo that quotes numbers
it cannot reproduce is worse than one with no numbers at all.

**Next.** Phase 2 (dispose of the ancestor material), then phase 3 (the driver).

### 2026-09-11 — the SLaM driver, and the first rates measured here

**What ran.** No science. Three rate probes on the cell `imaging/slam/hst`, each
`--stages source_lp` at production settings (seed 0, dense inversion, fp64, no
`PYAUTO_TEST_MODE`) — the parametric MGE stage that opens the chain, chosen because it
builds no inversion and so is the only stage of this cell a laptop can hold.

| leg | host | outcome |
|---|---|---|
| `numba_cpu`, 8 cores | DESKTOP-H143S82 (WSL2, 15 GB) | **partial**: 17,950 evals / 1,226 s = **0.06831 s/eval** |
| `jax_cpu`, 8 cores | DESKTOP-H143S82 | **partial**: 25,500 evals / 1,256 s = **0.04925 s/eval** |
| `jax_gpu` (A100) | RAL, job **342695**, `submit_slam_hst_rate_jax_gpu` | **not measured** — PENDING(Priority) behind seven of our own 12-hour `gpu` jobs and three foreign jobs with ~1d22h left on `euclid-ral-gpu-2` |

Both local probes were stopped before `source_lp[1]` finished, so **`results/` still holds
no production row** and nothing here is a result. They were run **sequentially, never
concurrently**, and in matched windows (1,226 s and 1,256 s): eight cores shared between two
legs would have measured contention rather than either backend. On that basis `jax_cpu` was
**1.39× faster per evaluation** than `numba_cpu` on this stage — an observation about
`source_lp[1]`, not about the chain. The two rows in
`scripts/misc/wall/rates.py` are the first numbers this repo has ever measured, and their
`PROVENANCE` entries say exactly what they may not be used for.

**What we learned.**

1. **The HST cell does not fit on this laptop under JAX, and that is a measurement, not an
   inconvenience.** 15,361 masked pixels; the cost is the nautilus batch, not the dataset.
   At `source_pix[1]` with `n_batch=20`, `jax_cpu` needs **~13 GB** RSS with the dense
   inversion and **~21.6 GB** with the sparse one. A 15 GB machine OOMs on both. So the two
   JAX-CPU legs of the parity row exist only as RAL jobs, the local rate probes are
   `--stages source_lp` only, and the CI witness runs `--instrument euclid`.
2. **`source_lp[1]` is more expensive than the chain's shape suggests.** 17 free
   parameters, and after ~21 minutes neither probe had left nautilus's exploration phase:
   the numba leg was at shell 21 having spent 90 evaluations per live point, the jax leg at
   shell 31 and **128 evaluations per live point**. 128 × the chain's 725 live points =
   **92,800 evaluations** is therefore a *floor* on the whole chain — and the four pixelized
   stages are per-eval-inversion bound on top of that. Every production submit consequently
   ships `source: unmeasured  probe-first: yes` with **no `wall:` at all**: a floor
   multiplied by a rate measured on other hardware for a different kind of stage is an
   invention. `--time` is a stated containment (12 h on the A100 legs, 5 days on the CPU
   legs), not a derived budget.
3. **A rate is per host, and the table now says so in the key.** The measured device tokens
   are `laptop_numba_cpu` and `laptop_jax_cpu`; the submits declare `ral_numba_cpu`,
   `ral_jax_cpu` and `a100`. A laptop rate therefore cannot be cited by a RAL submit even
   by accident — the gate does not match the key.
4. **A cell id now carries its task directory** (`imaging/slam/hst`, the invoked script's
   path below `scripts/` without the `.py`). This repo names a leaf for the target it runs
   rather than for the task, so the old `<dataset>/<leaf>` cut called this cell `imaging/hst`
   — the same id a future `scripts/imaging/searches/<sampler>/hst.py` would claim. Two
   pipelines sharing one rate row is the carry the gate exists to prevent.

**Departures from the workspace chain**, both recorded in the driver's module docstring and
in `scripts/imaging/slam/README.md`: a **positions likelihood on all four pixelized stages**
(the workspace attaches one to `source_pix[1]` and `mass_total[1]` only; a mesh stage with
no `positions.info` beside it is not citable here, and the phase-4 witness reads
`positions_info_present` on every one), and **`log_evidence_err: null`** with a sibling note
— nautilus 1.0.5 exposes no `log_z_err`, and a derived one would be an invention.

**Next.** Re-check RAL job 342695 for the A100 rate, then submit the six production legs
(`hpc/sync submit --gpu|--cpu submit_slam_hst_*`) and open the phase-4 Cortex task
`slam_hst_base` against them.

### 2026-09-14 — the A100 base legs land, and the cell grows a variant level

**What ran.** The first four production legs of the base run, on RAL's `gpu` partition:
`scripts/imaging/slam/hst.py --backend jax_gpu --inversion {dense,sparse}`, seeds 0 and 1,
fp64, all five stages, `status: complete`, no stage resumed. Search wall per stage
(seed 0 / seed 1), and reject-inclusive likelihood evaluations:

| stage | n_live/n_batch | dense wall | dense evals | sparse wall | sparse evals |
|---|---|---|---|---|---|
| `source_lp[1]` | 200 / 50 | 923 s / 835 s | 95,950 / 96,150 | 808 s / 798 s | 92,300 / 96,150 |
| `source_pix[1]` | 150 / 20 | 762 s / 749 s | 32,820 / 33,000 | **1,931 s / 1,904 s** | 33,140 / 33,020 |
| `source_pix[2]` | 75 / 20 | 132 s / 362 s | 3,720 / 13,800 | 179 s / 188 s | 3,260 / 3,580 |
| `light[1]` | 150 / 20 | 237 s / 267 s | 9,620 / 12,200 | 268 s / 254 s | 11,320 / 9,980 |
| `mass_total[1]` | 150 / 20 | 517 s / 650 s | 20,080 / 25,820 | 800 s / 868 s | 20,780 / 21,640 |
| **chain** | | **2,571 s / 2,863 s** | 162,190 / 180,970 | **3,985 s / 4,012 s** | 160,800 / 164,370 |

Wall including visualisation and output is 4,144 s / 4,485 s dense and 5,567 s / 5,576 s
sparse — a run is roughly 60% search and 40% writing pictures of itself. `mass_total[1]`
log evidence: **31,592.70** and **31,596.11** dense, **31,589.52** and **31,592.44** sparse
(nautilus 1.0.5 exposes no `log_z_err`, so the row carries `null` and says why). The worst
`truth_delta_sigma` on any of the four is 1.33σ (`gamma_2`), and every pixelized stage has
its `positions.info` beside it.

**What we learned.**

1. **The chain costs ~43 minutes of search on an A100, and the sparse operator buys nothing
   here.** Sparse is 1.4–1.55× *slower* over the chain, and the whole difference is one
   stage: `source_pix[1]` costs 1,931 s sparse against 762 s dense for the same ~33,000
   evaluations — 2.5×. This is a single-dataset, single-mesh observation on the largest
   pixelized stage; it is not a ruling about the operator, and the CPU legs may well say the
   opposite, since the operator exists to avoid a dense mapping matrix that a GPU holds
   comfortably.
2. **The 92,800-evaluation floor was a floor on the wrong thing.** It was derived as 128
   evaluations per live point over the chain's 725 live points; in the event `source_lp[1]`
   *alone* cost 92,300–96,150, and the chain 160,800–180,970. The floor held, but only by
   accident of its own conservatism — the honest reading is that the parametric opening
   stage is over half the chain's evaluations and under a third of its wall.
3. **These are one backend, not a parity row.** Four legs, one device, one mesh, two seeds.
   Seed-to-seed spread on `mass_total[1]` log evidence is 3.4 nats dense and 2.9 sparse, and
   dense-vs-sparse at fixed seed is 3.2 and 3.7 — so the two inversions already agree to
   about the size of the seed noise, which is the first thing the parity row exists to check
   and the only part of it that can be checked yet. The four CPU legs (`ral` partition, 5-day
   containment) have not run.
4. **A second experiment on this cell needed a level in the path.** Rows group into a parity
   row by the payload's `target`, and a target was `<instrument>/slam5/seed<n>` — the mesh
   was nowhere in it. A Delaunay run would therefore have landed in the base run's directory
   *and* its parity group, and been rendered as a seventh column of a table whose whole
   premise is that the columns differ only in backend. So the results path, the PyAutoFit
   `path_prefix` and the target id all gained a `<variant>` segment between the instrument
   and the config name: `slam_base` for the workspace-default 28x28 rectangular mesh (the
   name the rows above were written under), `delaunay_1250` for the mesh under test. Result
   schema v2 carries `variant`, `mesh`, `mesh_pixels`, `mesh_areas_factor` and
   `regularization`; v1 rows still read, and an absent `variant` means `slam_base`.
5. **The Delaunay variant's model is constrained at both ends, and neither constraint is a
   preference.** `al.reg.Adapt` — what the rectangular legs run under — takes its pixel
   neighbours from a `scipy.spatial.Delaunay` call on the *traced* source grid and raises
   `TracerArrayConversionError` under jit on this mesh family, so the pairing is
   `al.reg.AdaptSplit`; and it is the **class**, not
   `_inference_cli.delaunay_regularization()`'s fixed-coefficient instance, so the
   coefficients stay free exactly as `Adapt`'s are on the rectangular legs. Comparability is
   the point: a variant that quietly drops free parameters is not the same experiment run
   differently.
6. **The mesh itself has to be an instance, and the smoke is what found it.**
   `af.Model(al.mesh.Delaunay, pixels=1250, zeroed_pixels=0)` asks PyAutoFit to give every
   unpinned constructor argument a prior, and `areas_factor` has no entry in any
   `config/priors` tree in this stack: both test-mode legs died at the first `search.fit` of
   `source_pix[1]` with `ConfigException: No prior config found for class: Delaunay …
   areas_factor`. The fix is what production does — pass the instance
   (`al.mesh.Delaunay(pixels=1250, zeroed_pixels=0, areas_factor=0.5)`), with `areas_factor`
   stated explicitly at the library default and recorded in the row rather than inherited
   silently. **Do not re-introduce `af.Model` here**: the mesh has no free parameters, and
   wrapping it only invites PyAutoFit to invent some. The regularization stays a class; the
   mesh is an instance; the asymmetry is real and this is why.
7. **A different mesh is a different cell, not a flag.** `scripts/imaging/slam/hst_delaunay.py`
   exists because the wall gate reads a submit's cell from the script path it invokes and
   `wall/rates.py` keys step rates by that cell. A 1250-vertex Delaunay chain is a different
   cost profile from a 784-cell rectangular one, so sharing `imaging/slam/hst` would let a
   `--time` be justified by a rate measured on another model — the carry that cost 35 of 39
   arms of an overnight A100 block. (The gate's instrument check learned that a leaf may
   carry a variant suffix: `imaging/slam/hst_delaunay` runs `--instrument hst`. Only that
   check was relaxed; the rate key keeps the whole leaf.)

**Both Delaunay routes were run end to end before either submit was cleared, and it took
four attempts to get there.** The legs ran on the euclid cell under `PYAUTO_TEST_MODE` —
the HST cell does not fit on this laptop under JAX, and the euclid cell is the same code
path on a smaller grid, which is why CI uses it. Every failure is worth keeping, because
three of the four are properties of the mesh family rather than accidents:

1. `ConfigException: No prior config found for class: Delaunay … areas_factor` at the first
   `search.fit` of `source_pix[1]` — item 6 above; the mesh had been wrapped in `af.Model`.
2. With the mesh an instance: `MeshException: The mesh Delaunay was not given an image-plane
   mesh grid`. **`al.mesh.Delaunay` does not place its own vertices**; they are drawn by an
   *image mesh* from the S/N-capped source adapt image and reach the fit only through
   `adapt_images`. `Delaunay.pixels` is documented as *a description of that grid rather
   than a control over it*. The answer is the production group-SLaM recipe verbatim
   (`autolens_workspace/scripts/group/slam.py`) at 1250 interior vertices:
   `al.image_mesh.Hilbert(pixels=1250, weight_power=3.5, weight_floor=0.01)` on that stage's
   own capped adapt image, a 30-point circle ring appended at the mask radius, handed over
   as `AdaptImages(galaxy_name_image_plane_mesh_grid_dict={source: grid})`, and
   `al.mesh.Delaunay(pixels=1250, zeroed_pixels=30, areas_factor=0.5)`. The Hilbert weights
   are production's, **not** the library defaults (0.0 / 0.0), which would draw a mesh that
   does not adapt to the source at all. **The edge ring and `zeroed_pixels` are one number
   written twice**: `total_pixels` is `pixels + zeroed_pixels`, the grid is 1250 + 30 = 1280,
   and changing one without the other breaks the accounting silently. The grid is rebuilt at
   every pixelized stage from that stage's own adapt image, as production does — `light[1]`
   and `mass_total[1]` inherit the source pixelization and need it too.
3. **A Delaunay leg needs a wider CPU thread pool than a rectangular one of the same size,
   and that is a property of the mesh family.** The Delaunay interpolator reaches qhull
   through a `jax.pure_callback`, so the fit calls back into the host *while* an XLA
   computation is in flight; a thread pool narrower than that callback depth deadlocks — the
   pool waits on the callback the pool has to run. At `--cores 2` the sparse leg sat at
   `source_pix[1]` with all 32 threads in `futex_wait` and **zero CPU for 22 minutes**, while
   autofit's `jax_compile` heartbeat kept printing "still compiling, Ns elapsed" — that line
   is a timer thread and proves only that a timer is alive, never that work is happening.
   Judge a suspected hang on CPU time, not on the heartbeat. At `--cores 8` both legs ran.
   The rectangular legs have no callback at all, which is why nothing like this was ever seen
   on the base run — and why the two Delaunay submits ask for `--cpus-per-task=8` where the
   base legs ask for 4.
4. **Two legs do not fit in 15 GB at once.** Run concurrently, the dense leg was OOM-killed
   by the kernel at `source_pix[1]` (`anon-rss` 6.7 GB) with no traceback, its log simply
   stopping. Run one at a time, both complete. The euclid smoke is a one-leg-at-a-time job on
   this laptop.

**The jit compile is a line item, and one stage dominates it.** In `PYAUTO_TEST_MODE` every
stage makes a *single* likelihood call, so a stage's wall clock essentially *is* its compile.
On the small euclid cell `source_pix[1]` cost **1,471.7 s dense and 2,058.7 s sparse** — 25
and 34 minutes to compile one stage, against seconds on the rectangular legs, which have no
qhull callback to trace around. The other three pixelized stages compile in 70-170 s
(per-stage: 49.6 / 22.2 / 30.9 / 43.1 s dense, 85.8 / 31.3 / 54.1 / 85.7 s sparse), so the
cost is concentrated in one stage and is paid once per stage rather than per evaluation — but
the A100 legs pay it on a cell of 15,361 masked pixels with a graph never compiled on that
backend, which is why their `--time` is a 24 h containment rather than the base legs' 12 h.

Run alone at `--cores 8`, each leg ran all five stages to `status: complete` and wrote a
schema-v2 row at the variant path carrying the whole recipe (`mesh_pixels`,
`mesh_zeroed_pixels`, `mesh_areas_factor`, `image_mesh`, its weight power and floor, the ring
size, `mesh_shape: null`): a row saying only "delaunay, 1250" could not be reproduced,
because what places those vertices is the image mesh and its weights. Measured there, and
worth carrying to the A100 because **the compile is a real line item and every pixelized
stage pays it**: per-stage jit compile 49.6 / 22.2 / 30.9 / 43.1 s dense and 85.8 / 31.3 /
54.1 / 85.7 s sparse, against seconds for the rectangular legs; peak RSS 9.3 GB dense and
6.5 GB sparse on the *euclid* cell. `source_pix[1]` has **10 free parameters** on both, the
same as the rectangular branch (mass 5 + shear 2 + 3 regularization coefficients) — the mesh
contributes none on either side, which is what keeps the two runs comparable. `source_pix[2]`
does differ, 3 against the rectangular branch's 5: the rectangular *image* mesh has free
`weight_power` and `weight_floor`, where the Hilbert weights here are fixed at 3.5 / 0.01.

**Next.** Submit the two A100 Delaunay legs — `submit_slam_delaunay1250_hst_jax_gpu_{dense,
sparse}`, seeds 0–1, `--mem` 64gb/96gb, `--cpus-per-task=8`, 24 h containment, both declaring
`source: unmeasured  probe-first: yes` because nothing has been measured on this cell and
the base run's walls belong to a different one. Then the four CPU legs, which are what turn
four completed runs into a parity row.

### 2026-09-24 — pre-speedup rows archived, legs re-submitted on the new mains

**What ran.** Nothing new measured yet. Every SLaM HST row this repo held was archived, and
the runs re-submitted on RAL against today's library mains (PyAutoArray `3de624b5`,
PyAutoLens `86054bbc1`, PyAutoFit `dd9fbe0aa`, PyAutoGalaxy `70a61e26`, PyAutoNerves
`1fa613a`, identical on the laptop and the RAL mirror), which carry the likelihood speedups
landed through the autolens_profiling campaigns.

Archived to `results/archive/2026-09-24_pre_likelihood_speedup/slam/imaging/hst/` (PyAutoFit
trees to the same path under `output/archive/`, locally and on RAL — moved, never deleted):

| variant / config | seeds | status | what it was |
|---|---|---|---|
| `slam_base/hpc_a100_jax_gpu_dense_fp64` | 0, 1 | complete | 2026-09-14 entry above |
| `slam_base/hpc_a100_jax_gpu_sparse_fp64` | 0, 1 | complete | 2026-09-14 entry above |
| `slam_base/hpc_a100_jax_gpu_dense_fp64__rate_probe_342695` | 0 | stopped_early | the A100 `source_lp[1]` rate probe, job 342695 |
| `delaunay_1250/hpc_a100_jax_gpu_dense_fp64` | 0, 1 | complete | RAL job 343143; never committed live |
| `delaunay_1250/hpc_a100_jax_gpu_sparse_fp64` | 0, 1 | complete | RAL job 343145; never committed live |

For the record, since the Delaunay rows were never journalled: search wall over the chain
4,770 s / 5,095 s dense and 9,112 s / 8,486 s sparse (seed 0 / 1), no stage resumed,
`mass_total[1]` log Z 31,512.9 / 31,503.0 dense and 31,515.5 / 31,534.7 sparse — and seed 0
on both routes has a `mass_total[1]` `truth_delta_sigma` of 5.4σ (dense) / 4.7σ (sparse),
which the re-runs should confirm or retire before anyone reads a mesh comparison off them.

**Why move rather than overwrite.** `seed` is a PyAutoFit identifier field and the config
name sits in the `path_prefix`, so a re-submit at the same config name and seed hashes to the
**same output directory** as the old fit — and PyAutoFit would resume it, report every stage
complete, and re-run nothing. Moving the old `output/` trees aside is what makes the new
jobs fit from scratch. The new runs' trees stay at the normal paths on purpose: a later
variant (lens light fixed to ordinary light profiles from `mass[1]` onwards) resumes from
them.

**Submitted** (RAL, from `hpc/batch_{gpu,cpu}/`, seeds 0–1 each):

| job | submit | partition | `--time` | state at +1 min |
|---|---|---|---|---|
| **350674**_[0-1] | `batch_gpu/submit_slam_hst_jax_gpu_dense` | `gpu` | 12 h | RUNNING, `euclid-ral-gpu-1`; A100 80GB in nvidia-smi, `source_lp[1]` started fresh |
| **350675**_[0-1] | `batch_gpu/submit_slam_hst_jax_gpu_sparse` | `gpu` | 12 h | RUNNING, `euclid-ral-gpu-1`; A100, sparse operator set up |
| **350678**_[0-1] | `batch_gpu/submit_slam_delaunay1250_hst_jax_gpu_dense` | `gpu` | 24 h | RUNNING, `euclid-ral-gpu-2`; A100 |
| **350679**_[0-1] | `batch_gpu/submit_slam_delaunay1250_hst_jax_gpu_sparse` | `gpu` | 24 h | RUNNING, `euclid-ral-gpu-2`; A100, sparse operator set up |
| **350682**_[0-1] | `batch_cpu/submit_slam_hst_numba_cpu_sparse` | `ral` | 5 d | RUNNING, `euclid-ral-compute-10-2`; Nautilus sampling `source_lp[1]` |
| **350684**_[0-1] | `batch_cpu/submit_slam_delaunay1250_hst_numba_cpu_sparse` | `ral` | 5 d | RUNNING, `euclid-ral-compute-10-2` / `euclid-ral-compute-1`; added after the first five, same day |

`350682` is the first CPU leg of the parity row. Its config name is
`hpc_a100_numba_cpu_sparse_fp64` — the `hpc_a100` "where" token names RAL, not the device —
because that is what the submit has always written. Before submitting, the same leg ran
end to end locally as a `PYAUTO_TEST_MODE=1` witness on the euclid cell (`--cores 4`): all
five stages `completed`, `status: complete`, `use_jax: false`. The witness row was deleted
and never committed. `350684` is the same leg on the `delaunay_1250` variant (new submit
`batch_cpu/submit_slam_delaunay1250_hst_numba_cpu_sparse`, 96gb, 8 cpus); its euclid
test-mode witness also ran all five stages to `status: complete` (~3 min) before submission. The Cortex ledger closes 343143 / 343145 as finished and archived, and
logs the six new runs.

**Next.** Pull the rows when they land, commit them to the live tree, and compare the new
per-stage walls against the archived ones — that ratio is the speedup, measured on the
inference rather than on one likelihood call.


### 2026-10-02 — point-source Nautilus admission bar, five seeds recovered

**What ran.** Issue [#15](https://github.com/PyAutoLabs/autolens_inference/issues/15): the single-source L5 Isothermal + PointSolved model, `FitPositionsSourceSolved`, Nautilus `n_live=100`, `n_batch=50`, and θ_E prior U(0.5, 4.0). Seeds 0–4 ran on 2026-09-28, RAL CPU fp64 on `euclid-ral-gpu-2` (8 CPUs; no GPU allocation). Seed 0 is job 366937; seeds 1–4 are array 367140, all `COMPLETED 0:0`. All five are fresh fits, with identical recorded library revisions; all five parameters recover truth within 0.74σ.

| Seed | Search wall (s) | Evaluations | Batched cost (µs/eval) | Estimated share | Single-call basis | Max absolute Δσ |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 56.56 | 4,850 | 4.72 | 0.0405% | 1.77% | 0.735 |
| 1 | 54.18 | 4,850 | 5.00 | 0.0447% | 1.95% | 0.710 |
| 2 | 53.76 | 4,800 | 4.79 | 0.0427% | 1.88% | 0.706 |
| 3 | 50.38 | 4,700 | 4.59 | 0.0428% | 2.03% | 0.688 |
| 4 | 58.51 | 4,750 | 5.01 | 0.0407% | 1.73% | 0.689 |

**Evidence.** [Five JSON/PNG rows](../../results/searches/point_source/nautilus/simple/source_plane_solved/hpc_a100_jax_cpu_dense_fp64/) and [array stdout/stderr](../../results/logs/point_source/). The historical config token `hpc_a100` names the host; these rows used the CPU. Runs predate the 2026-09-30 CPU partition rule.

**What we learned.** The estimated steady likelihood contribution is 0.0405–0.0447% of search wall (0.022–0.024 s); halving that cost would save about 0.020–0.022% of wall at unchanged evaluation count. Further steady likelihood optimization has little expected benefit for this particular Nautilus fit. This does not measure a gradient sampler: blackjax forward-mode work still needs its own evaluation/gradient count and wall-share evidence. The next image-plane member remains the extent sanity check, followed by per-package settings.

**Limits.** This is a timing-based estimate, not an instrumented decomposition of the fit. It uses the median of 200 synchronized calls after 10 warm-ups at the prior-median vector, with a fixed batch of 50; actual batch lengths and parameter vectors may differ. The single-call alternative gives 1.73–2.03%, but is not a proven upper bound across all fit states. `wall_s` is the sampler timer; total fit wall, setup and compilation are separate fields. No node-load/affinity or library dirty-state snapshot was recorded, so these are admission estimates, not quiet-node A/B speed claims. Logs retain a nonfatal visualization warm-up warning. Five seeds on one simulated lens are limited recovery evidence, not a general reliability rate.

**Next.** Review and merge this phase; retain the raw run outputs on RAL. No new inference run was submitted during this reconciliation.

### 2026-10-17 — the post-speedup rows land: all six re-runs completed

**What ran.** The six array jobs submitted 2026-09-24 on the then library mains (PyAutoArray
`3de624b5`, PyAutoLens `86054bbc1`, PyAutoFit `dd9fbe0aa`, PyAutoGalaxy `70a61e26`,
PyAutoNerves `1fa613a`), seeds 0 and 1 each (array index = seed). All twelve tasks
completed. sacct `-X`, queried 2026-10-17 at about 11:10Z:

| job | row | state | exit | elapsed | start | end | partition |
|---|---|---|---|---|---|---|---|
| 350674_0 | `slam_base/hpc_a100_jax_gpu_dense_fp64` seed 0 | COMPLETED | 0:0 | 01:08:37 | 2026-09-24T20:20:51 | 2026-09-24T21:29:28 | gpu |
| 350674_1 | `slam_base/hpc_a100_jax_gpu_dense_fp64` seed 1 | COMPLETED | 0:0 | 01:06:48 | 2026-09-24T20:20:51 | 2026-09-24T21:27:39 | gpu |
| 350675_0 | `slam_base/hpc_a100_jax_gpu_sparse_fp64` seed 0 | COMPLETED | 0:0 | 01:33:40 | 2026-09-24T20:20:51 | 2026-09-24T21:54:31 | gpu |
| 350675_1 | `slam_base/hpc_a100_jax_gpu_sparse_fp64` seed 1 | COMPLETED | 0:0 | 01:33:08 | 2026-09-24T20:20:51 | 2026-09-24T21:53:59 | gpu |
| 350678_0 | `delaunay_1250/hpc_a100_jax_gpu_dense_fp64` seed 0 | COMPLETED | 0:0 | 01:22:45 | 2026-09-24T20:20:52 | 2026-09-24T21:43:37 | gpu |
| 350678_1 | `delaunay_1250/hpc_a100_jax_gpu_dense_fp64` seed 1 | COMPLETED | 0:0 | 01:36:19 | 2026-09-24T20:20:52 | 2026-09-24T21:57:11 | gpu |
| 350679_0 | `delaunay_1250/hpc_a100_jax_gpu_sparse_fp64` seed 0 | COMPLETED | 0:0 | 02:14:15 | 2026-09-24T20:20:52 | 2026-09-24T22:35:07 | gpu |
| 350679_1 | `delaunay_1250/hpc_a100_jax_gpu_sparse_fp64` seed 1 | COMPLETED | 0:0 | 02:23:25 | 2026-09-24T20:20:52 | 2026-09-24T22:44:17 | gpu |
| 350682_0 | `slam_base/hpc_a100_numba_cpu_sparse_fp64` seed 0 | COMPLETED | 0:0 | 1-09:38:22 | 2026-09-25T09:45:47 | 2026-09-26T19:24:09 | ral |
| 350682_1 | `slam_base/hpc_a100_numba_cpu_sparse_fp64` seed 1 | COMPLETED | 0:0 | 1-12:06:57 | 2026-09-25T09:45:47 | 2026-09-26T21:52:44 | ral |
| 350684_0 | `delaunay_1250/hpc_a100_numba_cpu_sparse_fp64` seed 0 | COMPLETED | 0:0 | 09:34:20 | 2026-10-03T09:41:13 | 2026-10-03T19:15:33 | ral |
| 350684_1 | `delaunay_1250/hpc_a100_numba_cpu_sparse_fp64` seed 1 | COMPLETED | 0:0 | 05:34:59 | 2026-10-03T09:41:43 | 2026-10-03T15:16:42 | ral |

The rows are under [`results/slam/imaging/hst/`](../../results/slam/imaging/hst/), one JSON
and one PNG per seed, all `status: complete`. The eight A100 rows were pulled by `hpc/sync`;
the four `numba_cpu` rows were copied from
`/mnt/ral/jnightin/inference/autolens_inference/results/slam/imaging/hst/` on 2026-10-17.
Each pulled SLURM log (`logs/{gpu,cpu}/output/output.<job>_<seed>.out`) ends `Finished.` with
the row path.

Per-stage search walls in seconds (`wall_s`; chain = sum of the five stages), the
`mass_total[1]` evaluations and log evidence, and the largest absolute `truth_delta_sigma` at
`mass_total[1]`:

| variant | config | seed | chain | source_lp[1] | source_pix[1] | source_pix[2] | light[1] | mass_total[1] | mass evals | mass log Z | max abs Δσ (param) | resumed stage |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| delaunay_1250 | hpc_a100_jax_gpu_dense_fp64 | 0 | 4,390 | 751 | 1,878 | 109 | 435 | 1,217 | 27,940 | 31,499.14 | 5.98 (gamma_2) | none |
| delaunay_1250 | hpc_a100_jax_gpu_dense_fp64 | 1 | 5,210 | 774 | 2,384 | 110 | 405 | 1,538 | 35,980 | 31,528.44 | 2.18 (gamma_1) | none |
| delaunay_1250 | hpc_a100_jax_gpu_sparse_fp64 | 0 | 7,454 | 751 | 4,755 | 110 | 346 | 1,492 | 27,180 | 31,531.15 | 5.12 (shear_magnitude) | none |
| delaunay_1250 | hpc_a100_jax_gpu_sparse_fp64 | 1 | 8,013 | 757 | 5,077 | 111 | 368 | 1,699 | 29,920 | 31,538.40 | 3.57 (gamma_2) | none |
| delaunay_1250 | hpc_a100_numba_cpu_sparse_fp64 | 0 | 772,484 | 7,901 | 346,332 | 11,565 | 61,045 | 345,641 | 39,580 | 31,515.84 | 6.62 (gamma_2) | mass_total[1] |
| delaunay_1250 | hpc_a100_numba_cpu_sparse_fp64 | 1 | 757,842 | 6,774 | 317,441 | 11,612 | 61,478 | 360,538 | 39,680 | 31,544.76 | 3.92 (shear_magnitude) | mass_total[1] |
| slam_base | hpc_a100_jax_gpu_dense_fp64 | 0 | 2,468 | 772 | 756 | 138 | 241 | 562 | 22,600 | 31,589.22 | 1.52 (gamma_2) | none |
| slam_base | hpc_a100_jax_gpu_dense_fp64 | 1 | 2,365 | 774 | 693 | 137 | 240 | 521 | 21,040 | 31,590.06 | 0.55 (gamma_1) | none |
| slam_base | hpc_a100_jax_gpu_sparse_fp64 | 0 | 3,930 | 767 | 1,857 | 238 | 231 | 837 | 22,900 | 31,597.52 | 1.98 (gamma_1) | none |
| slam_base | hpc_a100_jax_gpu_sparse_fp64 | 1 | 3,915 | 778 | 1,838 | 182 | 292 | 825 | 22,360 | 31,594.05 | 1.20 (gamma_2) | none |
| slam_base | hpc_a100_numba_cpu_sparse_fp64 | 0 | 168,824 | 7,948 | 87,927 | 6,460 | 22,267 | 44,221 | 23,460 | 31,592.05 | 1.30 (einstein_radius) | source_pix[1] |
| slam_base | hpc_a100_numba_cpu_sparse_fp64 | 1 | 177,740 | 7,665 | 84,822 | 15,316 | 19,851 | 50,086 | 25,500 | 31,595.97 | 3.18 (einstein_radius) | source_pix[1] |

Against the archived pre-speedup A100 rows (chain search wall, seed 0 / seed 1):

| variant / config | archived chain (s) | new chain (s) | archived / new |
|---|---|---|---|
| `slam_base` dense | 2,571 / 2,863 | 2,468 / 2,365 | 1.04 / 1.21 |
| `slam_base` sparse | 3,985 / 4,012 | 3,930 / 3,915 | 1.01 / 1.02 |
| `delaunay_1250` dense | 4,770 / 5,095 | 4,390 / 5,210 | 1.09 / 0.98 |
| `delaunay_1250` sparse | 9,112 / 8,486 | 7,454 / 8,013 | 1.22 / 1.06 |

Archived `mass_total[1]` log Z for reference: `slam_base` dense 31,592.70 / 31,596.11,
sparse 31,589.52 / 31,592.44; `delaunay_1250` dense 31,512.9 / 31,503.0, sparse
31,515.5 / 31,534.7. Archived `delaunay_1250` seed-0 `mass_total[1]` `truth_delta_sigma`:
5.4σ dense, 4.7σ sparse.

**What we learned.** These are proposed readings for the human, not rulings:

- (a) Proposed: the inference-level speedup from the likelihood work is modest on the A100,
  roughly 1.0 to 1.2x on the chain (0.98 to 1.22x across the eight legs above).
- (b) Proposed: the `delaunay_1250` seed-0 `mass_total[1]` offset (5.98σ dense, 5.12σ sparse,
  6.62σ `numba_cpu`, against 2.18σ / 3.57σ / 3.92σ at seed 1) now reproduces on three
  backends. The 2026-09-24 "confirm or retire" question would then be answered as confirmed,
  and the offset reads as a property of that target and seed rather than of a backend.
- (c) Proposed: the `slam_base` `mass_total[1]` log Z spread across all six legs is about
  8 nats (31,589.22 to 31,597.52), against a seed-to-seed spread within one config of 1 to
  4 nats.

**Limits.**

- Both `numba_cpu` arrays were requeued after their first start on 2026-09-24 (the 09-24
  entry saw them RUNNING at +1 min; sacct now shows Start 2026-09-25T09:45 for 350682 and
  2026-10-03T09:41 for 350684, Reason BeginTime). Each row therefore carries one `resumed`
  stage (`slam_base`: `source_pix[1]`; `delaunay_1250`: `mass_total[1]`), and the CPU chain
  walls and the resumed stage walls span more than one attempt. They are not single-attempt
  measurements. The clean CPU stage walls are the non-resumed ones, notably `slam_base`
  `mass_total[1]` at 44,221 / 50,086 s.
- The A100 chain walls are single-attempt and clean.
- Result schema v2 does not record the job id or the library revisions. The job ids above
  come from the pulled logs and the Cortex ledger; the revisions come from the 2026-09-24
  entry.
- One simulated target, two seeds per config. No scientific acceptance is implied by any row.
- The `slam_base` parity row still lacks three CPU legs (`jax_cpu` dense and sparse,
  `numba_cpu` dense).

**Next.** The fixed-lens-light `mass_total[1]` variant and the sampler comparison on the mass
stage, now coordinated as the PyAutoInsight campaign `hst-imaging-mass-samplers`
([campaigns.yaml](https://github.com/PyAutoLabs/PyAutoInsight/blob/main/campaigns.yaml)).
No run was submitted during this landing.

### 2026-10-17 — point-source gradient-search admission measurement (MultiStartAdam, 2026.10.17.1)

**What ran.** Issue [#25](https://github.com/PyAutoLabs/autolens_inference/issues/25), for the parked PyAutoPulse campaign `point-source-source`. `af.MultiStartAdam` on the same L5 target as the Nautilus rows (Isothermal + PointSolved, `FitPositionsSourceSolved`, `simple`, θ_E ~ U(0.5, 4)), at the library defaults (48 starts, Adam lr 1e-2, auto-convergence) with two step ceilings: `multi_start_adam` (default 300) and `multi_start_adam_n3000` (3000, so the plateau check ends the run). `gradient_mode` resolved to `forward` (declared by `AnalysisPoint`). Seeds 0–4 on each of two hosts, fp64, all `COMPLETED 0:0`: RAL CPU array **412495** (`ral` partition, 8 CPUs of a shared Xeon Platinum 8490H node, load 8–13) and A100 array **412498** (`--exclusive`, euclid-ral-gpu-1, A100 80GB PCIe, load ~0). Stack: a private venv of the PyPI wheels — autolens/autogalaxy/autoarray/autofit/autonerves **2026.10.17.1**, jax/jaxlib/jax-cuda12-plugin 0.11.2, optax 0.2.8, numpy 2.5.4 (venv job 412494); not the shared PyAuto mirror. Every row records `package_versions`; the log-likelihood at truth is 15.9024, identical to the Nautilus rows, so the re-simulated dataset is the same.

| Run | Host | Steps (stop) | Evals | Wall (s) | µs/eval value+grad (batched /48) | value+grad / value | Compile (s) | Share | Max log L | Max abs Δσ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default 300, seeds 0–4 | RAL CPU | 300 ×4 (max_steps), 259 (converged) | 12,432–14,400 | 7.1–9.3 | 4.7–5.2 | 1.8–2.0 | 1.9–3.1 | 0.81–0.98% | 15.905–16.425 | 0.11–1.44 |
| default 300, seeds 0–4 | A100 | same | same | 18.6–37.0 | 7.1–8.3 | 1.2–1.3 | 2.4–6.0 | 0.32–0.57% | same | same |
| ceiling 3000, seeds 0–4 | RAL CPU | 259, 704, 1101, 1281, 1432 (all converged) | 12,432–68,736 | 7.4–9.4 | 4.8–5.1 | 1.8–1.9 | 1.8–2.1 | 0.81–3.69% | 16.425–16.491 | 0.11–0.80 |
| ceiling 3000, seeds 0–4 | A100 | same | same | 19.1–24.2 | 7.0–8.0 | 1.2 | 2.4–2.6 | 0.51–2.27% | same | same |

Max abs Δσ is the largest |MAP − truth| over the five parameters, in units of the median Nautilus posterior σ (`map_delta_sigma`). The Nautilus reference rows' max log L is 16.443–16.486. The fit path is deterministic: CPU and A100 rows of the same seed and ceiling reach the same step count and log L to 4 decimals.

**What we learned.** (1) At the library-default 300-step ceiling, 4 of 5 seeds stop on the budget, not on convergence; their MAP log L sits 0.06–0.58 below the Nautilus maximum, and two seeds (1, 2) are 1.4σ from truth along the centre/ellipticity degeneracy. With the ceiling raised to 3000, every seed converges in 259–1432 steps (median 1101), reaching log L 16.43–16.49 (the Nautilus range) with every parameter within 0.80σ of truth. (2) The likelihood with its gradient is a small part of the wall clock: 0.8–3.7% on RAL CPU, 0.3–2.3% on A100. Across the converged runs, wall grows by only ~2.0 s on CPU (7.4 → 9.4 s) and ~5.1 s on A100 (19.1 → 24.2 s) from 259 to 1432 steps. That gives a marginal step of ~1.7 ms (CPU) / ~4.4 ms (A100), against ~0.24 ms / ~0.35 ms of batched value+gradient per step. The rest of each fit is a fixed cost of ~7 s (CPU) / ~19 s (A100): the search's own compile, the broad-start draws and output. Most of the rest is that fixed cost plus per-step optimiser and host-sync overhead, not the likelihood. Under the share's cost model, even an infinitely fast gradient would shorten these fits by at most ~4%. (3) The A100 is slower than one 8-core CPU slice for this 5-parameter, 48-start problem (20 s vs 8 s at convergence), because the step is launch-bound. These are evidence for the admission decision, not the decision itself.

**Evidence.** Rows under [`results/searches/point_source/multi_start_adam/`](../../results/searches/point_source/multi_start_adam/) and [`multi_start_adam_n3000/`](../../results/searches/point_source/multi_start_adam_n3000/), configs `hpc_a100_jax_cpu_dense_fp64` (RAL CPU) and `hpc_a100_jax_gpu_dense_fp64` (A100); SLURM stdout/stderr in [`results/logs/point_source/`](../../results/logs/point_source/) (`*.412495_*`, `*.412498_*`).

**Limits.** The share is a timing estimate from a fixed vector (prior medians) and a fixed (48, 5) batch, after 10 warm-ups, as the median of 200 timed calls. It is not an instrumented decomposition of every step. The CPU legs shared their node with other users' jobs (8 of 236 CPUs, load 8–13). The A100 legs were exclusive. One simulated lens, five seeds. `MultiStartAdam` returns a MAP point, not a posterior, so correctness is MAP-vs-truth in reference-σ units. BlackJAX NUTS/SMC were not run: they do not honour `gradient_mode`, and the point-source setup names only Nautilus. The Nautilus reference rows are the 2026-09-28 rows (euclid-ral-gpu-2 CPU, source checkouts), not re-run on this stack. A same-config re-run would overwrite them.

**Next.** A human judges whether this answers the campaign's gradient-sampler admission question, or whether a NUTS/SMC leaf is still wanted. If NUTS/SMC is wanted, the per-step overhead found here makes "the likelihood's share of a fit" the first thing to measure.

### 2026-11-05 — likelihood-lifecycle phase 4: wall-time validation rows ingested (4e, partial)

**What ran.** These are the phase-4 legs on RAL, on pin 2026.10.25.1 (private checkout
`/mnt/ral/jnightin/profiling/PyAuto_2026.10.25.1`). Each was confirmed `COMPLETED` by
`sacct -X` on 2026-11-05 before its rows were committed.

- **A100:** 413924 (imaging/delaunay) and 413966–413982 (every Optimal GPU setup of the 4c
  families). Seeds 0 and 1 each, `--lens-light both` where the family has a light_fixed variant.
- **Cores sweep:** imaging/rectangular/hst, `numba_cpu_sparse_fp64`, `source_pix[1]` only, seed 0.
  The jobs were 414141 (1 core), 413913 (2), 414142 (4), 413911 (8), 414143 (16) and 414144 (32).
- **RAL CPU:** 414145 and 414147 (cluster), 414149_0 (imaging/delaunay numba, seed 0), 414152
  (group/mge), 414154 (interferometer/delaunay numba), 414155 (interferometer/mge), 414156_0
  (interferometer/rectangular numba, seed 0), 414157 (imaging/mge), 414162 and 414163 (point
  source), and 414180 (weak).
- **414150 failed** (imaging/delaunay_nn numba, both seeds, after 43 s) on a GNU OpenMP fork: a
  numba `prange` kernel (Sibson interpolation) ran inside Nautilus's forked multiprocessing
  workers. PyAutoArray#677 makes Sibson serial inside workers. The leg was rerun as **414189**
  on the pin plus that fix: library commit d24c2477 (the tag with 56db9c0f cherry-picked),
  library base `/mnt/ral/jnightin/profiling/PyAuto_2026.10.25.1_pr677`. Its rows' `release_pin`
  still reads 2026.10.25.1, so the exporter marks them through `PATCHED_RUNS`: a limitations
  line plus a per-record `library_patch`. 414150 left no rows.
- **414160 timed out** (multi_galaxy/mge, `jax_cpu_dense_fp64`, 6 h). It was resubmitted as
  414362 with 24 h, resuming from the saved samples, and is still running.
- **Still running, not ingested:** 414148 (datacube/delaunay numba), 414151 and 414153
  (group delaunay and rectangular numba), 414156_1 (interferometer/rectangular numba seed 1),
  414158 (multi_dataset numba), 414159 and 414161 (multi_galaxy delaunay and rectangular numba)
  and 414362.

The rows are under `results/**/validation/**`. The two
`imaging/delaunay/hst/validation/{default,light_fixed}/numba_cpu_sparse_fp64/seed_0` rows
replace the failed 412624_0 rows (a missing shared `source_lp[1]`) with complete 414149_0 rows.

**What we learned.** These are measurements only. The profiling conductor and the human do the
judging.

- **Measured over predicted per evaluation (`ratio_measured_over_predicted`).** The measured
  cost is `wall_s / likelihood_evals`, sampler overhead included. The predicted cost is the
  matched Pulse per-call time.
  - *Pixelized imaging-type likelihoods on the A100* (`jax_gpu_dense_fp64`, the `source_pix[1]`
    and `mass_total[1]` stages): imaging/delaunay 1.18–1.23, imaging/delaunay_nn 1.20–1.39,
    group/delaunay 1.23–1.26, group/rectangular 1.30–1.32, multi_galaxy/delaunay 1.26–1.33 and
    multi_galaxy/rectangular 1.40–1.47. `light[1]` runs 0.79–1.21. The short `source_pix[2]`
    stage scatters from 0.54 to 1.99.
  - *Interferometer on the A100* (`jax_gpu_sparse_fp64_wtilde`): rectangular 2.56–2.84 and
    delaunay 1.70–2.45.
  - *multi_dataset/delaunay on the A100* is the outlier at 0.35–0.45 (0.41 at `source_pix[1]`).
    The cause is the prediction, not the run. The matched profiling record
    (lifecycle/b5dea27fcaf8b14ec9bb, 2026-10-30, `vmap.per_call`) timed a vmap batch of only
    3 ("fixed (3, OOM fallback 1)"). Its per-call time, 0.529 s / 3 = 176 ms, is slower than that
    record's own single-jit median of 110 ms. imaging/delaunay and multi_galaxy/delaunay were
    profiled at batch 16 (34 ms and 30.5 ms). The run's measured 73 ms per evaluation is about
    twice imaging/delaunay's (about 40 ms), which fits two datasets. `size_match` is true (1250
    against 1250), so the source pixel count is not the cause.
  - *numba CPU at 8 cores* is 0.22–0.49. The exporter divides by a one-thread per-call time and
    does not divide by the 8 Nautilus workers. Multiplied by 8, the ratios are about 1.8–3.9.
    The 8-core cores-sweep record (0.24) matches the 1-core ratio (1.06) divided by 8 × its
    parallel efficiency (0.55).
  - *jax CPU MGE* is 1.36–2.15 (imaging), 0.92–1.43 (group) and 1.70–1.72 (interferometer
    NUFFT).
- **Sampler-overhead floor.** Cheap likelihoods all cost about 5–10 ms per evaluation in a fit,
  whatever their per-call time:
  - weak: 4.8–5.4 ms against a predicted 0.01–0.04 ms;
  - point source: 7–11 ms against 0.1–1.0 ms;
  - cluster source-plane: 6–7 ms;
  - MGE on the A100: 7.6–11.8 ms against 0.4–0.8 ms;
  - the parametric `source_lp` stages on the A100: 7–11 ms.

  cluster/image_plane sits a little higher, at 15–29 ms. Their ratios (10–600) measure Nautilus
  bookkeeping, not the likelihood.
- **Cores sweep** (imaging/rectangular/hst, numba sparse, `source_pix[1]`, seed 0):

  | cores | 1 | 2 | 4 | 8 | 16 | 32 |
  |---|---:|---:|---:|---:|---:|---:|
  | wall (s) | 20,245 | 14,886 | 8,193 | 4,635 | 3,482 | 2,268 |
  | parallel efficiency | 1.00 | 0.68 | 0.62 | 0.55 | 0.36 | 0.28 |

  At 1 core the implied cost is 601 ms per evaluation, against 566 ms profiled (ratio 1.06).
  Every sweep row ended `stopped_early`, as the sweep design intends.
- **Estimate miss on multi_galaxy/mge, jax CPU (414160).** The generator
  (`validation_p4.py`) estimated 4,835 s for the whole chain and set `--time` to 6 h. Its
  `source_lp[1]` share was 92,550 evaluations, a proxy count from the imaging/rectangular A100
  row, at 26.6 ms each, 2,460 s in total. The run's `source_lp[1]` alone took 15,453 s (seed 0)
  and 16,633 s (seed 1), 4.3–4.6 h on the sampler clock. It used 250,550 and 271,650 evaluations
  at about 61–62 ms each, so the count was 2.7–2.9× the proxy and the per-evaluation cost 2.3×
  the price. Seed 0 reached `mass_total[1]` and seed 1 reached `light[1]` before the 6 h
  timeout.
- **Backend parity** is laid out in [p4_backend_parity.md](p4_backend_parity.md), with no
  verdicts. Its headline gaps:
  - imaging/delaunay, seed 1: the adopted numba row (2026.10.17.1) is about 88 log L above the
    A100 row (2026.10.25.1). At seed 0, with both on 2026.10.25.1, the A100 row is about 43
    above numba.
  - imaging/delaunay_nn: numba (pin + #677) is 49–79 above the A100.
  - multi_dataset: its two seeds differ by about 175 log L.
  - Every MGE, point, cluster and weak pair agrees to 0.7 log L or better.

**Tooling.**
- `export_inference_summary.py` gains `PATCHED_RUNS` and `library_patch`.
- `validation_p4.adopted_records` now reads only the `ADOPTED_PIN` rows. Without that, the
  ingested phase-4 rows changed its gap set and failed its pricing.
- The real-catalogue test now lists every committed likelihood.

**Next.** Ingest the eight legs still running as they finish (same branch), re-export, then open
the PR (human /prm). After the merge, dispatch the Pulse refresh so `lens-walltime` reads main.
Parity rulings, if any, are the human's.

### 2026-11-06 — more legs land; one resumed leg rerun; two legs stall and are cancelled

**Landed (rows ingested):** group delaunay and rectangular numba (414151, 414153; 12.9–15.6 h) and
multi_galaxy rectangular numba (414161; 21.7–22.6 h). The numba ratios at 8 cores are 0.18–0.49,
consistent with the 1-core ratio of about 1.06 and a parallel efficiency of 0.55 at 8 cores.

**Resumed walls are not measurements.** 414362 resumed the timed-out 414160 from its Nautilus
checkpoints. The stage that straddled the restart recorded a `samples_info` time 3–4× too large
(seed 0 `mass_total[1]` 108.8 ms/eval against 37.4 clean; seed 1 `light[1]` 185.5 against 44.0).
Human ruling: rerun fresh. The old output was moved to
`output/p4_validation/validation_multi_galaxy_mge_hst_jax_cpu_dense__resumed_414160_414362`, and
the leg was resubmitted as **414392** (24 h). Its rows will replace 414362's.

**Did not converge: cancelled (human ruling 2026-11-06).** Two numba CPU legs stopped making
sampler progress and were cancelled through `hpc/sync cancel`. They have no rows; this is the result:

| Leg | Stage | Calls at cancel | Stall | Best log L (frozen) | Reference |
|---|---|---|---|---|---|
| datacube/delaunay sma `numba_cpu_sparse_fp64_wtilde` seed 0 (414148_0) | the single `delaunay` search | 81,740 | bound count stuck at 20 from ~11k calls; N_eff ≈ 1, live fraction 1.0 | −103,833.4 | no other datacube validation leg |
| … seed 1 (414148_1) | same | 80,080 | stuck at 19 bounds from ~15k calls | −103,903.4 | — |
| interferometer/rectangular sma `numba_cpu_sparse_fp64_wtilde` seed 1 (414156_1) | `mass_total[1]` | ~99,700 | 11 bounds / 5 ellipses, N_eff frozen at 96 from ~57k calls, live fraction swinging 0.20–0.34 | −3158.37 | seed 0 finished this stage in 12,240 evals (log Z −3160.5); the A100 `jax_gpu_sparse_wtilde` legs (413974) finished in about 13 min |

No mechanism yet. The phase-6 noisy-likelihood hazard (D) is not the explanation as measured: its noise is about
1e-6 in log L, far below what moves a nested sampler. Candidates to test: plateaus in the likelihood
(many points returning the same value, e.g. resample-replaced or solver-floored evaluations), and
route-specific behaviour of the sparse W~ numba likelihood. The A100 JAX legs of the same
interferometer likelihood converge. Filed for investigation in PyAutoMind
(`draft/research/autolens_inference/numba_wtilde_validation_legs_stall_nautilus.md`).

**Next.** Ingest multi_dataset numba (414158), multi_galaxy delaunay numba (414159) and the
multi_galaxy MGE rerun (414392) as they finish, then open the PR.

### 2026-11-09 — infrastructure failures; the PR ships without three legs

**11-06, ~14:18–14:38: a RAL filesystem I/O fault and a NODE_FAIL** hit the running legs.
- multi_dataset/delaunay numba (414158, both seeds) died after 25.5 h in `light[1]` with
  `OSError: [Errno 5]` reading its Nautilus checkpoint.
- The fresh multi_galaxy/mge JAX CPU rerun (414392) was **automatically requeued by SLURM** and
  silently resumed from its checkpoints. Seed 0 then failed on a stale HDF5 lock. Seed 1 completed,
  but its `light[1]` wall is a resumed one (invalid; see the 11-06 entry).
- multi_galaxy/delaunay numba (414159, both seeds) hit its 24 h limit in the final `mass_total[1]`
  stage, nearly converged (live fraction 0.04 at 102,880 calls).

**Human ruling 2026-11-09: open the 4e PR now with the clean rows; rerun the three legs fresh as a
follow-up ingest.** The multi_galaxy/mge JAX CPU rows (414362: resumed walls) are removed from this
branch. The reruns were submitted with `--no-requeue` (a requeue resumes and corrupts the wall) and
longer limits: **414639** multi_dataset (3-06:00:00), **414640** multi_galaxy delaunay (2-00:00:00),
**414641** multi_galaxy mge (1-00:00:00). The old outputs were moved aside with
`__eio_414158`, `__timeout_414159` and `__requeued_414392` suffixes.

**Not measured in this PR:** multi_dataset/delaunay numba CPU, multi_galaxy/delaunay numba CPU and
multi_galaxy/mge JAX CPU (reruns pending); datacube/delaunay numba CPU and interferometer/rectangular
numba seed 1 (stalled, cancelled; see the 11-06 entry).

### 2026-12-07 — N = 40 sampler comparison: af.NSS needs more slice steps, Nautilus does not scale

**What ran.** One target: `multi_galaxy_hard/mge/hst`, the N = 40 cell (3 lenses with MGE light and
PowerLaw mass, external shear, 2 MGE sources at one redshift). The model uses realistic priors:
library defaults, except Gaussian lens centres with sigma 0.1 arcsec (human decision 2026-12-02).
The log likelihood at the truth is 26,338.2. RAL worktree commits `1108b6b`, `3cc161c` and `81cfda0`
(autolens_profiling#540, phases 3 and 4). Rows are under
`results/multi_galaxy_hard/mge/hst/samplers/default/<leg>/explicit/<setup>/seed_<n>/search.json`.

| Leg (n_live / num_delete / slice steps) | Seed | Job | Mode | log Z | max log L | Sampling wall | Likelihood calls |
|---|---:|---|---|---:|---:|---:|---:|
| af.NSS `nss_live500` (500/50/5, baseline) | 1 | 419782 | true | 26,103.7 ± 0.8 | 26,349.1 | 12,966 s | 1.82M |
| af.NSS `nss_live500` (G) | 2 | 419965_5 | true | 26,156.0 ± 0.5 | 26,348.8 | 10,007 s | 1.42M |
| af.NSS `nss_live500_del250_mcmc5` (B) | 1 | 419965_1 | true | 26,097.9 ± 0.9 | 26,346.7 | 10,341 s | 1.42M |
| af.NSS `nss_live500_del100_mcmc5` (A) | 1 | 419965_0 | timed out at 12 h, row `failed: SystemExit: 143` | — | — | — | — |
| af.NSS `nss_live250` (C, 250/50/5) | 1 | 419965_2 | wrong | −483,474 | −483,381 | 4,856 s | 1.48M |
| af.NSS `nss_live250_del125_mcmc5` (D) | 1 | 419965_3 | wrong | −481,840 | −481,715 | 4,293 s | 1.30M |
| af.NSS `nss_live150_del75_mcmc5` (E) | 1 | 419965_4 | wrong | −483,317 | −483,244 | 1,769 s | 0.54M |
| af.NSS `nss_live250_del125_mcmc40` (H) | 1 | 419965_6 | true | 26,136.0 ± 1.2 | 26,346.4 | 29,369 s | 4.44M |
| af.NSS `nss_live500_del100_mcmc20` (I) | 1 | 419965_7 | true | 26,138.3 ± 0.7 | 26,346.7 | 34,882 s | 5.43M |
| GalileanNS (500/50, latent) | 1 | 419786 | true | 26,145.2 ± 0.7 | 26,349.2 | 41,795 s | 11.3M gradient |
| Nautilus `nautilus_live150`, A100 | 1 | 419780_0 | wrong | −479,257.6 | −479,009.8 | 1,889 s | 293,800 |
| Nautilus `nautilus_live500`, A100 | 1 | 419780_1 | timed out at 16 h, row `failed: SystemExit: 143` | (−437,104 at kill) | — | — | (1.56M at kill) |
| Nautilus `nautilus_live500`, numba CPU (`ral`, 8 cores) | 1 | 419783 | timed out at 4 days, row `failed: SystemExit: 143` | (−387,138 at kill) | — | — | (2.81M at kill) |

The values in brackets for the killed Nautilus legs come from the last progress line of their SLURM
logs (`logs/{gpu,cpu}/output/output.419780_1.out`, `output.419783.out`). They are not in the rows. The
GalileanNS kernel is not committed (human decision 2026-12-02), so its summary JSON is committed on its
own under `results/misc/galilean_ns_mgh40/`, with provenance naming the local folder
`Science/development/galilean_ns`. Leg I finished without resuming. Resume job 420154 never ran, so no
row is flagged `resumed`.

**What we learned.**

- **Nautilus does not scale to high N.** No Nautilus run recovered the true mode at N = 40 with
  realistic priors. n_live 150 on the A100 completed in a wrong mode, its max log L 505,000 below the
  truth's, with Einstein radii of about 5–6 arcsec against 0.5–1.0 arcsec. n_live 500 timed out at 16 h
  on the A100 and at 4 days on 8 `ral` CPU cores, both still in a wrong mode. At N = 15 Nautilus
  n_live 500 was the fastest of the three samplers.
- **Five slice steps are unreliable for af.NSS at d = 40.** Mode-finding is a coin flip. C, D and E
  (n_live ≤ 250) sat in a wrong mode, as did A before it timed out (interim read 2026-12-04), while the baseline, G and B found
  the true one. Within the true mode, log Z scatters by 58 nat across seeds and settings (26,097.9 to
  26,156.0), far beyond the quoted errors of about 0.5–0.9.
- **More slice steps settle log Z.** H (40 steps) and I (20 steps) agree at about 26,137 (26,136.0 ± 1.2
  and 26,138.3 ± 0.7), at 2.3–2.7 times the baseline's sampling wall.
- **GalileanNS found the true mode, but its log Z sits about 8 nat above H and I** (26,145.2 ± 0.7),
  outside its own quoted error. It took 41,795 s, about 1.2 times leg I.
- Every run is judged on mode (max log L against 26,338.2 at the truth), not on wall time. A fast run
  in a wrong mode is not a result.

**Source labels (autolens_inference#79, 2026-12-09).** The two sources sit at the same redshift and
had identical centre priors, so a run could land with `source_0` and `source_1` swapped. Legs I
(`nss_live500_del100_mcmc20`) and B (`nss_live500_del250_mcmc5`) did. Their rows were put back into
truth order by `scripts/misc/tooling/relabel_multi_galaxy_hard_sources.py`: the source entries of
`posterior` and `max_likelihood_parameters` are swapped, `truths` are unchanged, and each row carries
`source_labels_relabelled: true`. No other row changed; wrong-mode and failed rows are left alone.
New runs give each source centre a Gaussian prior with sigma 0.1 arcsec on its rough source-plane
position, so the labels can no longer swap, and record `prior_policy: realistic_source_centres`.
Rows above keep `prior_policy: realistic`. N stays 40.

**Next.** autolens_profiling#544 phase 2 (the pixelized N = 40 cell) is unblocked once this PR merges.

### 2026-12-13 — cluster family on the current model; Simple validated, Pandora unconverged

**What ran.** autolens_inference#84, on the laptop (JAX CPU FP64, Nautilus, `local_jax_cpu_na_fp64`).
The cluster family now fits profiling's 11-parameter cell (dPIEMassSph main pair, members on one
`sigma_ref`, NFW host centre) with `CertifiedPointSolver` and `AnalysisPoint.list_from`. The old
13-parameter `dPIEMassB0Sph` / triangle-solver RAL rows (release pin 2026.10.25.1) stay in place:
they are the phase-4 wall-model calibration evidence (`campaigns/validation_p4.py`), and moving them
drops two calibrated legs. Laptop rows are kept out of `dashboard/walltime_validation.json`. Legs: Simple source and image plane,
seeds 0 and 1; Pandora source plane, seeds 0 and 1, at x2 then x5 prior boxes; one Pandora
image-plane pilot, seed 0, with a 90-minute cap.

**What we learned.**
- Simple converges in both planes and recovers the truth: source plane 111-122 s and ~12,200
  calls, log Z -8.96 / -8.97; image plane 303-307 s and ~12,100 calls, log Z -12.38 / -12.37;
  e.g. main_0 sigma 329.9 +- 0.6 (truth 330). Rows: `results/cluster/*/simple/validation/default/jax_cpu_na_fp64/`.
- Pandora's source plane does not settle. At x2 boxes four parameters sat on box edges (max log L
  -1322). At x5 the max log L rises to -1090 / -1060, but the seeds disagree (log Z -1126 / -1104)
  and main_0 sigma and both main r_cut sit on their lower edges: main_0 loses its mass to the members
  and main_1. The rows carry a `convergence_note` and are not a validated fit. Unverified reading:
  the cell (fixed host mass, fixed member scalings) is too rigid for Abell 2744.
- Pandora's image plane is not laptop-sized: 9,050 calls in 90 minutes, f_live 1.0, log Z -8885.
  19% of calls were flagged certified solves; the fallback rescued 63% of those and 7% of all calls
  were resampled. The row is the failed (timeout) pilot, annotated.
- Pandora post-fit visuals take ~30 minutes per run, against 4-8 minutes of sampling.

**Next.** Decide the Pandora model's freedom (free host mass?) before re-running it; Pandora image
plane on RAL; MACS J0416 is still refused by the family.
