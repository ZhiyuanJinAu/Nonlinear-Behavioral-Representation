"""Compare paired equilibrium images. Run from the repository root."""
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles

from hankel import HORIZONS


def rank(s, shape):
    return np.count_nonzero(s > max(shape) * np.finfo(s.dtype).eps * s[0])


def run():
    root = Path('results')
    data = root / 'nonlinear' / 'local_T200_eps0.01'
    out = root / 'comparison'
    out.mkdir(exist_ok=True)
    fields = ['L', 'index', 'theta_rad', 'rank_M', 'rank_H', 'rank_Q',
              'H_gap_ratio', 'max_angle_deg', 'projector_fro', 'projector_2',
              'chordal']
    with (out / 'summary.csv').open('w', newline='') as stream:
        summary = csv.writer(stream)
        summary.writerow(fields)
        for L in HORIZONS:
            name = f'L{L}'
            with np.load(root / 'direct' / f'{name}.npz') as m, np.load(data / f'{name}.npz') as h:
                theta, M = m['theta'], m['M']
                np.testing.assert_array_equal(theta, h['theta'])
                H, Q = h['H'], h['Q']
            r = L + 2
            with (out / f'{name}.csv').open('w', newline='') as file:
                detail = csv.writer(file)
                columns = [('sigma_M', r), ('sigma_H', min(H.shape[1:])),
                           ('sigma_Q', r), ('angle_deg', r)]
                detail.writerow(fields + [f'{key}_{j+1}' for key, n in columns for j in range(n)])
                for i, t in enumerate(theta):
                    a, b, q = M[i], H[i], Q[i]
                    R, sm, _ = np.linalg.svd(a, full_matrices=False)
                    sh = np.linalg.svd(b, compute_uv=False)
                    sq = np.linalg.svd(q, compute_uv=False)
                    ranks = [rank(s, z.shape) for s, z in zip((sm, sh, sq), (a, b, q))]
                    assert ranks[0] == ranks[2] == r and ranks[1] >= r
                    np.testing.assert_allclose(sq, 1, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(np.linalg.svd(q.T @ b, compute_uv=False),
                                               sh[:r], rtol=1e-10, atol=1e-14)
                    # scipy returns largest first and uses sines for small angles.
                    angles = subspace_angles(R, q)
                    delta = R @ R.T - q @ q.T
                    fro = np.linalg.norm(delta, 'fro')
                    op = np.linalg.norm(delta, 2)
                    chord = np.linalg.norm(np.sin(angles))
                    np.testing.assert_allclose([fro, op], [np.sqrt(2)*chord, np.sin(angles[0])],
                                               atol=1e-12, rtol=1e-9)
                    deg = np.rad2deg(angles)
                    row = [L, i, t, *ranks, sh[r-1]/sh[r], deg[0], fro, op, chord]
                    summary.writerow(row)
                    detail.writerow([*row, *sm, *sh, *sq, *deg])


if __name__ == '__main__':
    run()
