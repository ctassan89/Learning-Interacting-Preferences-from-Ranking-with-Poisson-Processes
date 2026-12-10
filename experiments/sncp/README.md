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
| `real_data.py` | First run on the real lists (step 5): prior predictive check (`--step prior`), 4 chains in parallel plus the base model (`--step fit`), summaries and figures (`--step summary`). Outputs in `results/sncp/real/`. |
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

## Real data, first run (step 5)

```bash
python -m experiments.sncp.real_data --step prior    # ~30 s
python -m experiments.sncp.real_data --step fit      # 4 chains x 6,000 iterations: ~1 min on 4 cores
```

Needs `results/dimensionality_reduction/AE_A/film_space_2d.csv` (the map of the presentation, from
`plot_film_space.py`). 9,025 films, 671 lists; the 15 ranked films without a position are removed from the
catalogue and from the lists (32 lists become top-9 or top-8). Coordinates standardised. L = 10,
a0 / L = 0.1, sigma2 ~ IG(4, 0.15), tau ~ N(0, I), total prior mass a0 / b0 = 300.

| Check | Result |
| --- | --- |
| Prior predictive | The scale of eta matters little; 300 gives the closest number of distinct films (2,080 observed, inside the 10–90% band). No scale reproduces at the same time the most frequent film (81 lists) and the 1,107 films in exactly one list: users are more varied than one Plackett–Luce allows. |
| Ranked films | Normalised weights converge (split R-hat ≤ 1.010). Same top 10 as the base model, in the same order; rank correlation with the base model 0.84 over the 2,080 ranked films. |
| eta on the map | Varies little: 0.74–1.34 times the average film (10–90%). Higher for crime dramas around Shawshank and The Godfather (1.7x) and for thrillers (Se7en, The Sixth Sense, 1.3x), lower for documentaries (0.6x). Not converged: R-hat of normalised eta at the films median 1.075, max 1.78; some mothers park in empty parts of the map, where they cost nothing. |
| Never-ranked films | The base model gives all 6,945 the same weight; the SNCP spreads them by a factor of about 2 (0.3 decades, 10–90%), following eta. |
| Why so little structure | On this map popularity is barely smooth: rank correlation between a film's number of lists and the mean of its 10 nearest films is 0.07–0.08 (0.90 in the simulated data); ranked films are 25% of the neighbours of a ranked film and 23% of those of a never-ranked one. |

Open points for the meeting: a map where popularity is smoother (other features, more dimensions, or a
subset of films where the model works, as the tutor suggested); a prior on tau that keeps the mothers
where the films are, to help convergence; groups of users (HSNCP) for the heterogeneity seen in the prior
predictive check.
