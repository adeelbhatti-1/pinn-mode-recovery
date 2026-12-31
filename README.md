# Can a small final error hide a missing heat mode?

Yes in this experiment. After 100 updates, uniform sampling with seed 2
gave a final RMSE of 0.000350. At time 0.001 the sixth-mode amplitude was
0.00584 against the exact 0.35048. Even the initial amplitude was only
0.00631 against 0.5. At 1,800 updates the largest fast-mode error across
both sampling schemes and all five seeds was below 0.00023.

![Fourier amplitudes across time, seeds and training budgets](modes.png)

## Reproduce with Python 3.11+

    python -m pip install -r requirements.txt
    python experiment.py
    python plot.py

The two CSV files contain nine times per run. Training and prediction
durations are repeated per run and depend on hardware. FTCS records the
full solve including snapshots. The training loss is the last random batch
before the final update. Use the common test grid for comparing accuracy.

## Design

Solve u_t = u_xx on [0,1] with zero boundaries and initial profile
sin(pi x) + 0.5 sin(6 pi x). The exact amplitude of mode n is its initial
amplitude multiplied by exp(-n² pi² t). At t=0.1 the sixth mode has nearly
vanished, making late-time error insensitive to its early dynamics.

The model is a physics-informed spectral network with eight separable units.
Unit n contributes a_n sin(n pi x) exp(-exp(b_n)t). Adam trains all 16
amplitudes and log rates using explicit chain-rule gradients. The spatial
dictionary contains modes 1 through 8. Initial coefficients are learned
from 121 samples. No true rates or active indices are supplied to the
optimizer. The model assumes exponential decay and sinusoidal spatial
features, a strong prior that favors this PDE. Results apply to this
architecture and cannot be generalized to unrestricted multilayer PINNs.

Loss = mean square of (u_t - u_xx)/pi² + initial profile MSE.
Uniform and early runs share initialization, spatial samples and budgets.
The early scheme cubes half the uniform time draws before scaling by 0.1.
Both use 128 fresh collocation points per update and seeds 0 through 4.
This changes the loss weighting in time. Five seeds provide limited evidence
for ranking strategies. The short runs show underfitting of the initial data.
A small final error alone cannot diagnose the training loss.

FTCS uses 120 intervals (40 per fast wavelength), diffusion number at most
0.4 and shortened steps to land on each requested time. Both methods share
the 121 evaluation nodes. Projection onto each sine recovers its amplitude.
Checks cover all analytic gradients against central differences, discrete
orthogonality, finite predictions and FTCS accuracy. The resulting small
errors refer to this sampled grid and these times.

