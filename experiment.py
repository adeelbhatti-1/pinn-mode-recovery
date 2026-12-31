"""Two-mode diffusion. Train both amplitudes and decay rates with Adam."""
import csv
import time
import numpy as np

T = 0.1
K = 6
MODES = np.arange(1, 9)
LAMBDA = (np.pi * MODES)**2
X = np.linspace(0, 1, 121)
BASIS = np.sin(np.pi * X[:, None] * MODES)
TIMES = np.array([0, .0005, .001, .0025, .005, .01, .02, .05, T])
TARGET = np.sin(np.pi * X) + .5 * np.sin(K * np.pi * X)


def predict(params, times):
    amplitude, log_rate = params
    return (amplitude * np.exp(-np.outer(times, np.exp(log_rate)))) @ BASIS.T


def objective(params, x, t):
    amplitude, log_rate = params
    rate = np.exp(log_rate)
    decay = np.exp(-t[:, None] * rate)
    features = np.sin(np.pi * x[:, None] * MODES) * decay
    # Residual u_t - u_xx, scaled by the fundamental diffusion rate.
    residual_basis = features * (LAMBDA - rate) / np.pi**2
    residual = residual_basis @ amplitude
    initial_error = BASIS @ amplitude - TARGET
    loss = np.mean(residual**2) + np.mean(initial_error**2)
    grad_a = 2 * (residual_basis.T @ residual / len(t)
                  + BASIS.T @ initial_error / len(X))
    derivative = -rate * amplitude * (t[:, None] * residual_basis + features / np.pi**2)
    grad_log_rate = 2 * derivative.T @ residual / len(t)
    return loss, np.stack([grad_a, grad_log_rate])


def train(seed, early, steps=1800):
    rng = np.random.default_rng(seed)
    params = np.stack([rng.normal(0, .05, len(MODES)),
                       rng.uniform(np.log(5), np.log(180), len(MODES))])
    first = np.zeros_like(params)
    second = np.zeros_like(params)
    for step in range(1, steps + 1):
        x, t = rng.random((2, 128))
        if early:
            t[:64] **= 3
        loss, grad = objective(params, x, T * t)
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad**2
        params -= .02 * (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)
    return params, loss


def ftcs():
    u = TARGET.copy()
    u[[0, -1]] = 0
    profiles = [u.copy()]
    for duration in np.diff(TIMES):
        steps = int(np.ceil(duration * (len(X) - 1)**2 / .4))
        r = duration * (len(X) - 1)**2 / steps
        for _ in range(steps):
            u[1:-1] += r * (u[:-2] - 2 * u[1:-1] + u[2:])
        profiles.append(u.copy())
    return np.array(profiles)


def check():
    rng = np.random.default_rng(10)
    params = rng.normal(size=(2, len(MODES)))
    x, t = rng.random((2, 40))
    grad = objective(params, x, t)[1]
    for index in np.ndindex(params.shape):
        delta = np.zeros_like(params)
        delta[index] = 1e-5
        slope = (objective(params + delta, x, t)[0] - objective(params - delta, x, t)[0]) / 2e-5
        np.testing.assert_allclose(slope, grad[index], atol=1e-6)
    np.testing.assert_allclose(2 * BASIS.T @ BASIS / (len(X)-1), np.eye(len(MODES)), atol=1e-12)


def main(steps):
    check()
    exact = np.exp(-np.outer(TIMES, LAMBDA[[0, K-1]])) @ (BASIS[:, [0, K-1]] * [1, .5]).T
    started = time.perf_counter()
    baseline = ftcs()
    assert np.max(np.abs(baseline - exact)) < .002
    runs = [('FTCS', '-', baseline, '', time.perf_counter()-started, 0)]
    for seed in range(5):
        for early in (False, True):
            started = time.perf_counter()
            params, loss = train(seed, early, steps)
            trained = time.perf_counter()
            profiles = predict(params, TIMES)
            assert np.isfinite(profiles).all()
            runs.append(('early' if early else 'uniform', seed, profiles, loss,
                         trained-started, time.perf_counter()-trained))
    with open(f'results_{steps}.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['method','seed','time','a1','a6','error1','error6','rmse',
                         'last_batch_loss','solve_or_train_s','predict_s'])
        for name, seed, profiles, loss, seconds, inference in runs:
            amplitudes = 2 * profiles @ BASIS[:, [0, K-1]] / (len(X)-1)
            errors = np.abs(2 * (profiles-exact) @ BASIS[:, [0, K-1]] / (len(X)-1))
            rms = np.sqrt(np.mean((profiles-exact)**2, axis=1))
            for i, t in enumerate(TIMES):
                writer.writerow([name, seed, t, *amplitudes[i], *errors[i], rms[i], loss, seconds, inference])
            print(name, seed, 'peak fast error', round(max(errors[:,1]), 6), 'final RMSE', round(rms[-1], 6))


if __name__ == '__main__':
    main(100)
    main(1800)

