# The outbreak size in SIR-type models

Code and data for the paper "The outbreak size in SIR-type models is approximately 1 - 1/R0^2" by Benjamin F. Maier.

The paper derives closed-form bounds on the final outbreak size of SIR-type models from inequalities between means, a heuristic for the reduction in outbreak size, and closed-form approximations of the temporal evolution of an outbreak. The results are compared with an age-structured SEAIR model that is calibrated with contact matrices of eight countries.

## Requirements

Python 3 with the packages listed in `requirements.txt`:

    pip install -r requirements.txt

The contact matrices are included in `contact_matrices/exported_contact_data/`. They were extracted from the POLYMOD study with the R package `socialmixr` (`contact_matrices/retrieve_matrices.R`, run with `make` in that folder), which is only needed to recreate them.

## Reproducing the figures

Run the scripts from this folder. They write to `figures/`.

| Paper figure | Script | Output |
|---|---|---|
| Fig. 1 a | `Fig1a.py` | `comparison_outbreak_size.pdf` |
| Fig. 1 b | `Fig1b.py` | `outbreak_size_reduction.pdf` |
| Fig. 1 c, d | `Fig1cd.py` | `SIR_logmean_bounds.pdf` |
| Fig. 2 b, c, d | `Fig2_components.py` | `SEAIR_outbreak_sizes_countries.pdf`, `country_errors.pdf`, `country_reductions.pdf` |
| Fig. 3 | `Fig3.py` | `outbreak_dynamics_and_inflection.pdf` |
| Appendix, logarithm | `FigS_logapprox.py` | `log-approx.pdf`, `logapprox_sinh.pdf` |
| Appendix, bounds in the age-structured model | `FigS_country_errors_bounds.py` | `SEAIR_country_errors_bounds.pdf` |

Fig. 1 a, b, Fig. 2 and the logarithm figure were assembled from these outputs by hand (`figures/*.afdesign`). Fig. 2 a is a diagram (`figures/SEAIR.drawio`).

All scripts use the style in `paper.mplstyle` and the colors in `paper_style.py`. The paper's figures use a Helvetica clone or Arial. If these fonts are missing, Matplotlib falls back to its default font.

## Files

- `theory.py`: analytical results (outbreak size approximations, closed-form time courses, time of peak prevalence) and plotting functions.
- `SEAIR_age_structured.py`: the age-structured SEAIR model, built with `epipack`, and the plotting functions for Fig. 2.
- `get_contact_matrix.py`, `contact_matrices/`: contact matrices and population sizes.
- `result_data/outbreak_size_for_countries.json`: outbreak sizes of the age-structured model for eight countries and 60 values of R0. The script `check_fig2_final_size.py` checks these values against the exact multi-group final-size equation and an independent integration.
- `stats_age_structured.py`: prints the numbers quoted in the paper for the comparison with the age-structured model.
- `check_time_domain_power_mean.py`: checks the closed-form time courses against direct numerical integration.
- `time_domain_without_pade.md`, `time_domain_power_mean.md`: derivations of the closed-form time courses.
- `CAS_computations/`: computer algebra notebooks used during the derivations.

The remaining scripts (`plot_SEAIR_max_prevalence.py`, `simulate_SEAIR_epidemic_curves.py`, `disassortative_mixing.py`, `test_derivatives.py`, `test_weirder_models/`) and the files `result_data/max_prevalence_*.json` are exploratory and not used in the paper.

## Recomputing the outbreak sizes of the age-structured model

`result_data/outbreak_size_for_countries.json` is created with `make_all_country_analysis_and_save_as_json()` in `SEAIR_age_structured.py`, which integrates the model on a time grid up to 20,000 days. An earlier version integrated in a single step to a very late time, which ended before the outbreak was over for R0 = 1.1 without raising an error. The stored values at R0 = 1.1 are the solution of the multi-group final-size equation. The corrected integration reproduces all stored values to within 1e-9 (`check_fig2_final_size.py`).
