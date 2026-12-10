# Ensemble Kalman Inversion

Set `mode: eki` to replace the Cartesian grid with an iterative, bounded
Ensemble Kalman Inversion (EKI). The existing SeisSol input templates, nucleation
radius calculation, parameter CSVs and `part_1.txt` job lists are reused.
Grid search remains the default.

## Configure the initial ensemble

Use these settings in the YAML configuration passed to `redyn init --config`,
or edit `input_config.yaml` in an existing event directory before generating
DR inputs:

```yaml
mode: eki
nsamples: 32
eki_seed: 42
parameters: B=0.8,1.4 C=0.1,0.5 R=0.55,0.9 cohesion=0.25,1,6
```

The minimum and maximum supplied values define a uniform prior and hard bounds
for each continuous parameter; intermediate values do not define a grid. A
single value fixes a parameter. `C` or `dc` is supported, along with the other
continuous parameters already accepted by the input generator. Cohesion must be
one fixed three-value tuple. Parameters, bounds, cohesion and ensemble size must
remain unchanged during an inversion.

`nsamples` must be at least two; use more members than varying parameters to
span the parameter space. The initial ensemble uses stratified uniform samples
with a reproducible seed. Parameter values retain full precision between updates.

After the usual setup and pseudo-static simulation, generate the initial batch:

```bash
redyn gen-dr-inputs
```

Run the simulations in `part_1.txt` using the usual aggregated-job launcher.
Only the current batch is listed; previous parameter and output files are kept.
Resource estimation uses `nsamples`, rather than the grid's Cartesian size.

## Supply observations and predictions

EKI needs actual observables, with a consistent definition and ordering across
simulations. For example, use moment-rate samples on a common time grid, slip
values on the reference fault mesh, or signed waveform samples. Use the same
units and preprocessing for observations and predictions.

Create `observations.csv`, with one row per observable:

```csv
observable,value,std
moment_rate_t10,2.0e18,2.0e17
moment_rate_t11,2.5e18,2.0e17
slip_patch_1,1.8,0.2
```

`std` is the strictly positive observation error standard deviation. Errors are
assumed independent. It also controls the relative scaling of different data
kinds. Correlated waveform errors need preprocessing/whitening before export.

Create `predictions.csv`, with one row per current ensemble member:

```csv
sim_id,moment_rate_t10,moment_rate_t11,slip_patch_1
0,1.9e18,2.4e18,1.7
1,2.3e18,2.8e18,2.0
```

The example shows only two members; include all members of your actual batch.
`sim_id` is the integer `id` in `simulation_parameters_<first_id>.csv`, also
encoded in `parameters_dyn_<id>_*.par`. Rows may be in any order. Older batches
and extra columns may be present; the update selects current IDs and observable
names. Missing members, duplicate current IDs, missing columns, nonfinite
predictions and invalid standard deviations are rejected before saving state.
Rerun failed members before updating.

Export these CSVs from your chosen data processing pipeline. This option does
not automatically extract waveform/slip samples or convert `compiled_results.pkl`
into observations. Goodness-of-fit scores are useful for ranking but discard
residual direction and generally make poor EKI observables.

## Update and run the next batch

```bash
redyn eki-update observations.csv predictions.csv --alpha 1.0
redyn gen-dr-inputs
```

Run the new `part_1.txt` batch, export its predictions and repeat the two
commands. Keep the observations CSV (including row order and uncertainties)
fixed. Simulation IDs increase across iterations, allowing existing ranking
and postprocessing tools to keep using all batches.

The update is deterministic EKI:

```text
u_next = u + C_ug (C_gg + alpha Gamma)^(-1) (y - G(u))
```

`Gamma = diag(std**2)`, and covariances use the current ensemble and `N - 1`
normalization. An ensemble-space solve avoids constructing a dense covariance
matrix over observations. Parameters are scaled by their prior bounds for the
update, then projected back onto those bounds. Fixed parameters remain fixed.
No observation perturbations or ensemble inflation are applied.

`alpha` must be finite and positive; larger values regularize the update more
strongly. This is iterative regularized inversion: repeated assimilation is
not a set of independent observations or an exact posterior sampler. Like other
EKI implementations, it can lose ensemble spread, remain in the initial
ensemble's span, or stagnate for nonlinear responses. Monitor parameter spread,
boundary saturation and predictive fit when choosing ensemble size and steps.

## Resume and stop

`derived_config.yaml` contains an `eki_state` section recording the current
ensemble, bounds, simulation IDs, iteration, observations, and per-iteration
mean normalized squared misfit. State is replaced atomically. Repeated
`eki-update` calls without generating the pending batch are rejected; repeated
input generation without an update is also rejected. An interrupted input
generation can be retried before its derived config is saved.

After each evaluated batch, inspect the printed misfit and saved history. Stop
when the fit/spread is satisfactory or your simulation budget is exhausted.
There is no automatic stopping rule or Slurm iteration loop: the existing
`run_full_workflow_supercomputer.sh` still schedules one batch. For subsequent
batches, generate inputs and submit the DR simulation and processing stages
again with resources appropriate to `nsamples`.

Use a separate event directory to start a new inversion with changed bounds,
observations or ensemble size, preserving the previous run and its outputs.

## Search using ranked goodness-of-fit scores

Use `mode: score_search` to maximize the existing weighted `combined_gof`
score. Set `nsamples` and the parameter bounds as above. Use
`score_search_seed` to set the random seed. Keep the bounds, fixed cohesion,
batch size, selected metrics, and metric weights consistent across batches.

1. Run `redyn gen-dr-inputs` and submit the simulations in `part_1.txt`.
   The first batch uses Latin hypercube sampling.
2. Process the synthetics and compute the configured waveform, slip, or
   other metrics using the usual postprocessing steps.
3. Run `redyn metrics rank-models output` (or use your directory containing
   the ranked outputs). Keep all previous simulations in the ranking.
   This writes `model_scores.csv`, with one combined score per simulation.
4. Run `redyn gen-dr-inputs` again. It requires a finite score for each
   previous member. Most proposals sample a shrinking neighborhood of the
   best model so far. The rest continue to explore the full bounds.

Review the ranked fits between batches and stop when the improvement or
simulation budget is exhausted. This search uses the configured scores
directly and does not require the EKI observation and prediction CSVs.
