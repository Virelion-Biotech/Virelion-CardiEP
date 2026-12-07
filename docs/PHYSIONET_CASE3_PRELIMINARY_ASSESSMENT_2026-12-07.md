# PhysioNet Case 3: preliminary calibration and holdout assessment

**Assessment date:** 7 December 2026  
**Evidence run:** 19 October 2026, GitHub Actions run 39333463623  
**Scope:** Public PhysioNet Challenge 2007 Case 0003, one acquisition  
**Status:** Reproducible preflight and fast-reference calibration; scientific acceptance not met or not yet defined

## Executive finding

The Case 3 workflow is more advanced than a preflight-only scaffold: the recorded run built a ventricular mesh, calibrated a sealed fast model, opened a separate spatial holdout, and verified that the held-out data were not used before the model was sealed.

However, the reported agreement is weak and spatially heterogeneous. The mean correlation on the 108-electrode holdout is 0.416, the minimum is -0.678, and mean NRMSE is 0.222. Those results do not support a claim of successful patient-specific reconstruction. The completed workflow is evidence of software/data plumbing and leakage-control mechanics, not physiological or clinical validation.

## Run and provenance

- Run: [PhysioNet Case 3 fast-calibration workflow](https://github.com/Virelion-Biotech/Virelion-CardiEP/actions/runs/39333463623)
- PR: [#27, preflight real patient Case 3 with sealed BSPM holdout](https://github.com/Virelion-Biotech/Virelion-CardiEP/pull/27)
- Artifact: [physionet-case3-fast-calibration.zip](https://github.com/Virelion-Biotech/Virelion-CardiEP/actions/runs/39333463623/artifacts/12226057310)
- The workflow completed its preflight, mesh, calibration, and sealed-model verification steps.
- The holdout evaluator confirmed `holdout_opened_before_seal = false`, a matching sealed-model SHA-256, and a holdout count of 108.

The model used four roots selected by the `endocardial-farthest-point-heuristic` and a fitted isotropic conduction speed of 0.088125 cm/ms. The fast propagation engine is a NumPy Eikonal reference, not a fibre-informed, validated monodomain/bidomain solution.

## Geometry evidence

| Metric | Observed value |
|---|---:|
| Mesh nodes | 519 |
| Tetrahedra | 1,565 |
| Total volume | 197,938.479 mm³ |
| Unmatched closure/non-myocardial vertices | 2 |

This is a compact single-case mesh artifact. It is not sufficient by itself to establish image-to-mesh anatomical accuracy, boundary completeness, or mesh-convergence adequacy.

## Calibration and spatial holdout results

### Calibration summary

| Metric | Value |
|---|---:|
| Leads | 12 |
| Mean correlation | 0.4688 |
| Median correlation | 0.4532 |
| Minimum correlation | -0.0969 |
| Maximum correlation | 0.9130 |
| Mean NRMSE | 0.2292 |
| Median NRMSE | 0.2308 |

### Spatial holdout summary

| Metric | Value |
|---|---:|
| Holdout electrodes | 108 |
| Mean correlation | 0.4157 |
| Median correlation | 0.5272 |
| Minimum correlation | -0.6779 |
| Maximum correlation | 0.9398 |
| Mean NRMSE | 0.2222 |
| Median NRMSE | 0.2188 |
| Maximum NRMSE | 0.2911 |

The positive maximum and median correlation do not erase the negative minimum or low mean. Report the full distribution and per-electrode results, not only a best lead or aggregate median. The mean NRMSE on the holdout is also substantial. No frozen, clinically justified pass threshold was identified in the reviewed pilot artifacts; do not invent one retrospectively.

## Relationship to the two pilot designs

- [PR #25](https://github.com/Virelion-Biotech/Virelion-CardiEP/pull/25) describes a five-lead ECG calibration design with direct-recorded V5/V6 holdouts.
- [PR #27](https://github.com/Virelion-Biotech/Virelion-CardiEP/pull/27) contains the Case 3 preflight and 12-lead calibration / 108-electrode spatial holdout path.

These are not interchangeable evaluation designs. Before using either as a patient-pilot protocol, name one primary estimand, one calibration set, one sealed holdout, the unit of independence, and the permitted model-selection steps. The spatial electrode holdout is a same-acquisition spatial generalization check, not an independent patient, visit, or repeat-acquisition test.

## What has been established

1. A public single-case acquisition can be fetched, processed, meshed and passed through the declared fast calibration workflow.
2. The model artifact can be sealed before the spatial holdout is evaluated.
3. Artifact identity and holdout count are checked by SHA-256 and explicit assertions.
4. Calibration and holdout metrics are emitted with enough detail to reveal heterogeneous performance.

## What has not been established

- Generalization to a new patient, visit, acquisition or clinical cohort.
- Fibre-informed anisotropic propagation or independently verified Purkinje/root locations.
- Agreement with independent intracardiac activation maps or expert-annotated activation times.
- A validated monodomain/bidomain solver comparison, solver/time/mesh convergence, or electromechanical coupling.
- Calibrated posterior uncertainty or noise/discrepancy adequacy.
- Clinical utility or a clinically valid patient-specific reconstruction.

## Required next gates

1. **Freeze the protocol before further fitting.** Resolve PR #25 versus PR #27 and document the primary estimand, calibration inputs, sealed holdout, independence unit and exclusion rules.
2. **Make the next test genuinely independent.** Use a separate patient or acquisition/visit for external evaluation. Do not recycle the already inspected 108-electrode holdout as untouched validation data.
3. **Define performance thresholds prospectively.** A domain reviewer must justify correlation, waveform error, activation-time error, regional coverage and failure criteria before the next holdout is opened.
4. **Improve the forward model.** Introduce verified fibre/sheet fields and physiological conduction constraints; assess root/Purkinje assumptions and compare against an appropriate high-fidelity EP backend.
5. **Propagate and calibrate uncertainty.** Integrate CardiInfer only with a defensible observation model and demonstrate repeated-inference calibration; a distance objective is not automatically a likelihood.
6. **Retain full failure accounting.** Report per-lead/per-electrode and regional results, missing channels, mesh defects, model-selection decisions and all excluded observations.

## Decision

Keep the CardiEP patient-specific reconstruction claim **unqualified**. Retain the Case 3 workflow as a successful public-data preflight/engineering demonstration with weak predictive agreement. Do not label the pilot as complete, clinically validated, or ready for broader patient-specific use.
