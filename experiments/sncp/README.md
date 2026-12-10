# Truncated shot-noise Plackett–Luce model

Next step of the project: the working model of the tutor's note (one group of users, films at fixed
positions `x_j` of the film space, `L` mothers = latent genres). The derivation of the full conditionals
and the Gibbs sweep are in `notes/full_conditionals.pdf` (source: `notes/full_conditionals.tex`).

## Files

| File | What goes there |
| --- | --- |
| `simulate.py` | Simulated dataset with known truth: 3 well-separated mothers in [0, 5]^2, films around them, weights, top-m lists. Saves the truth to `.npz` and plots every step. |
| `sampler.py` | Gibbs sampler: waiting times Z, weights w (conjugate), mothers (gamma, tau, sigma^2) by Metropolis–Hastings. |
| `plots.py` | Diagnostics on label-free quantities: eta on a grid, normalised weights, acceptance rates, R-hat. |

## Order of work

1. Simulate, and look at four plots before running anything: film positions, map of eta, weights on the map,
   how often each genre appears in the lists.
2. Test the sampler one block at a time against the simulated truth:
   - Z and w with the mothers fixed at the truth (recover w);
   - the mothers with w fixed at the truth (recover eta);
   - the full sweep, with L larger than the true number of mothers.
3. Real data: standardise the map coordinates, calibrate the hyperparameters with a prior predictive check,
   then run on all films with a position.
