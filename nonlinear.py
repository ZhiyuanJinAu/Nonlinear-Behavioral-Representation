"""Run python nonlinear.py to generate nonlinear pendulum records and Hankels."""
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from hankel import ANGLES, BETA, DT, HORIZONS, SEED, hankel


def simulate_nonlinear(x0, u_eq, probe, gain):
    """Integrate all equilibria together. Record unwrapped states before each input."""
    u = np.empty((len(x0), len(probe)))
    x = np.empty((*u.shape, 2))
    x[:, 0] = x0
    for k, excitation in enumerate(probe):
        torque = u_eq + excitation - (x[:, k] - x0) @ gain
        u[:, k] = torque
        if k == len(probe) - 1:
            break

        def dynamics(t, state):
            theta, omega = state.reshape(2, -1)
            return np.concatenate((omega, torque - np.sin(theta) - BETA * omega))

        step = solve_ivp(dynamics, (0, DT), x[:, k].T.ravel(), method='DOP853',
                         rtol=1e-11, atol=1e-13)
        if not step.success:
            raise RuntimeError(step.message)
        x[:, k+1] = step.y[:, -1].reshape(2, -1).T
    return x, u[..., None]


def run(T=200, epsilon=0.01, feedback=True):
    prefix = 'local_' if feedback else ''
    folder = Path('results') / 'nonlinear' / f'{prefix}T{T}_eps{epsilon:g}'
    folder.mkdir(parents=True, exist_ok=True)
    x_eq = np.column_stack((ANGLES, np.zeros_like(ANGLES)))
    u_eq = np.sin(ANGLES)
    probe = epsilon * np.random.default_rng(SEED).standard_normal(T)
    gain = np.array([3., 2.]) if feedback else np.zeros(2)
    x, u = simulate_nonlinear(x_eq, u_eq, probe, gain)
    # Use the applied plant input, including feedback, in every Hankel column.
    du = u - u_eq[:, None, None]
    dx = x - x_eq[:, None, :]
    np.savez_compressed(folder / 'systems.npz', theta=ANGLES, x_eq=x_eq, u_eq=u_eq,
                        x=x, u=u, dx=dx, du=du, probe=probe, gain=gain, dt=DT, b=BETA,
                        seed=SEED, epsilon=epsilon)
    for L in HORIZONS:
        H = np.stack([np.vstack((hankel(v, L), hankel(z, L)))
                      for v, z in zip(du, dx)])
        # Retain the raw nonlinear data alongside a fixed-dimensional estimate.
        U, s, _ = np.linalg.svd(H, full_matrices=False)
        np.savez_compressed(folder / f'L{L}.npz', theta=ANGLES, H=H,
                            Q=U[:, :, :L+2], singular_values=s)


if __name__ == '__main__':
    run()
