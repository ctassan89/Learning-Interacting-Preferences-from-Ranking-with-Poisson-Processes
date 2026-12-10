# Truncated shot-noise Plackett–Luce model

Next step of the project: the working model of the tutor's note (one group of users, films at fixed
positions `x_j` of the film space, `L` mothers = latent genres). The derivation of the full conditionals
and the Gibbs sweep are in `notes/full_conditionals.pdf` (source: `notes/full_conditionals.tex`).

## Files

| File | What it does |
| --- | --- |
| `simulate.py` | Simulated dataset with known truth: 3 well-separated mothers in [0, 5]^2, 90 films around them, weights, 500 top-10 lists. Saves the truth to `results/sncp/simulated/truth.npz` and plots the four checks. |
| `sampler.py` | Gibbs sampler. One sweep: Z \| w (exponential), mothers \| Z with w integrated out (Metropolis–Hastings on log gamma, tau, log sigma2, step sizes adapted during burn-in), w \| Z, mothers (Gamma). Blocks can be fixed for testing. |
| `check_sampler.py` | Tests the sampler one block at a time against the simulated truth; writes figures to `results/sncp/checks/`. |
| `validate.py` | Validation of the full sampler (step 4): sensitivity to L, coverage over several datasets, harder settings, prediction of films never seen in the lists. Figures in `results/sncp/validation/`. |
| `plots.py` | Diagnostic plots on label-free quantities: eta maps, weight recovery, traces. |

## Run (from the repository root)

```bash
python -m experiments.sncp.simulate                 # the simulated data and checks.png
python -m experiments.sncp.check_sampler --block 1  # Z and w, mothers fixed at the truth   (~3 s)
python -m experiments.sncp.check_sampler --block 2  # mothers, w fixed at the truth          (~15 s)
python -m experiments.sncp.check_sampler --block 3  # full sampler from the lists, L = 5     (~40 s)

python -m experiments.sncp.validate --exp L          # L = 3, 5, 10 on the same data         (~3 min)
python -m experiments.sncp.validate --exp coverage   # 10 datasets, 2 chains each              (~3 min)
python -m experiments.sncp.validate --exp scenarios  # 100 users, close genres, both           (~4 min)
python -m experiments.sncp.validate --exp hidden     # 15 hidden films: SNCP vs base model     (~1 min)
```

## Results on the simulated data (seed 2026, 4 chains)

| Block | What is fixed | Result |
| --- | --- | --- |
| 1. Z and w | mothers at the truth | 95% intervals cover 99% of the true weights and 97% of the normalised ones; R-hat ≤ 1.001. The 6 films in no list get different posteriors, driven by their eta. |
| 2. Mothers | w at the truth | eta at the films: correlation 0.996 with the truth, 94% coverage. gamma 30 / 10 / 2 → 33.1 / 9.9 / 1.8, centres within 0.1, sigma within 0.03. Acceptance 0.29–0.34. R-hat 1.004 with 12,000 iterations. |
| 3. Full | nothing (L = 5, truth 3) | normalised weights: correlation 0.996, 98% coverage, R-hat 1.002. Share of eta by genre 73.6 / 23.2 / 3.3% (truth 73.6 / 22.2 / 4.2%), R-hat ≤ 1.004. 3 mothers active in 80% of the draws: the extra ones switch off. |

Known issue: in block 3 the shape of eta inside the least popular genre (4% of the weight, 6 films in no
list) mixes slowly, because the extra mothers sometimes share that region: R-hat of normalised eta at single
films there is about 1.03 even with 16,000 iterations, while the genre totals converge. The scale of eta
is weakly identified (sum of eta at the films: truth 1,294, posterior mean 1,110 [740, 1,558]): report
normalised quantities.

## Validation (step 4)

All comparisons use scale-free quantities: normalised weights p_j and eta normalised over the films.

| Experiment | Result |
| --- | --- |
| L = 3, 5, 10 on the same data | Same answer whatever L: p correlation 0.996, coverage 98%, genre shares 73.6 / 23.2 / 3.3% (truth 73.6 / 22.2 / 4.2%), map correlation 0.989–0.993. Extra mothers mostly switch off: 3 active in 100% / 80% / 53% of the draws; when they do not, they add a faint background, not false genres. |
| 10 datasets from the same truth (L = 5) | Mean coverage of the 95% intervals of p_j: 94.3% (89–100%). Genre shares inside their interval in 29 of 30 cases. |
| Harder settings (L = 5) | 100 users instead of 500: p correlation 0.971, coverage 94%. Genres about 4 kernel widths apart: 0.995, 97%. Both: 0.970, 94%. Genre shares covered in every case; the map is recovered in all four. |
| 15 films hidden from the lists | Predicted from eta at their position alone: rank correlation 0.91 with the true weights, 15 of 15 inside the 95% interval, intervals about 0.8 decades wide. The base model gives every hidden film the same prediction (rank correlation 0, interval 15 decades wide). |

## Next

Real data: standardise the map coordinates, calibrate the hyperparameters with a prior predictive check,
run on all films with a position.
