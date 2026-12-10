"""Gibbs sampler for the truncated shot-noise Plackett–Luce model.

To do: one sweep = Z | w (exponential), w | Z, Lambda (Gamma, conjugate), then Metropolis–Hastings updates
of gamma_l, tau_l, sigma_l^2 for each mother (see notes/full_conditionals.pdf, Sections 4 and 5).
"""
