# GalileanNS on the N = 40 multi-galaxy cell

GalileanNS found the true mode of the N = 40 `multi_galaxy_hard/mge/hst` cell (3 lenses, 2 sources, realistic priors) on one A100: log Z = 26,145.2 ± 0.7, max log L = 26,349.2 against 26,338.2 at the truth. Sampling took 41,795 s (11.6 h) over 1,947 iterations and 11.3M gradient calls (RAL job 419786, autolens_profiling#540 phase 4).

The af.NSS reference legs agree with each other at about 26,137 (`nss_live250_del125_mcmc40` 26,136.0 ± 1.2, `nss_live500_del100_mcmc20` 26,138.3 ± 0.7). GalileanNS sits about 8 nat above them, outside its quoted ± 0.7. The rows are under [`results/multi_galaxy_hard/mge/hst/samplers/`](../../multi_galaxy_hard/mge/hst/samplers/) and the comparison is in the 2026-12-07 entry of [`wiki/project/state.md`](../../../wiki/project/state.md).

## What is here

- [`summary_a100_latent.json`](summary_a100_latent.json) is the run's own summary, copied unchanged from RAL. It holds the likelihood parity at the truth, the compile and gradient probe, the evidence, the maximum-likelihood parameters and the final sampler diagnostics.
- [`provenance.json`](provenance.json) says where the summary came from and hashes the kernel files that produced it.

## Where the kernel lives

The kernel and its driver `galilean_ns_mgh40.py` are kept in the local folder `Science/development/galilean_ns` and are not committed anywhere. The human decided on 2026-12-02 to keep them there until the colleague who wrote GalileanNS agrees to publish it. The driver imported the dataset, model and analysis from this repository at commit `1108b6b`, so the fit matches the af.NSS and Nautilus rows. The exporter does not read this folder, so this result does not appear in `dashboard/summary.json`.
