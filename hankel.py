"""Run with PYTHONPATH=.deps python3 hankel.py. All signals are perturbations."""
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import expm

DT, BETA, SEED = 0.1, 0.2, 42
ANGLES = np.arange(-100, 101) * (np.pi / 100)
HORIZONS = (2, 5, 10, 20, 40)


def linearize(theta):
    # Equilibrium (theta, 0), holding torque sin(theta). Exact ZOH.
    G = np.array([[0, 1, 0], [-np.cos(theta), -BETA, 1], [0, 0, 0]])
    F = expm(DT * G)
    return F[:2, :2], F[:2, 2:]


def simulate(A, B, u):
    x = np.zeros((len(u), len(A)))
    for k in range(len(u)-1):
        x[k+1] = A @ x[k] + B @ u[k]
    return x


def hankel(z, L):
    return np.vstack([z[k:k+len(z)-L+1].T for k in range(L)])


def direct(A, B, L):
    """Map [u_0,...,u_{L-1},x_0] to stacked inputs and states through x_{L-1}."""
    O = np.vstack([np.linalg.matrix_power(A,k) for k in range(L)])
    T = np.zeros((2*L, L))
    for j in range(L-1):
        T[2*(j+1):, j:j+1] = O[:2*(L-j-1)] @ B
    return np.block([[np.eye(L), np.zeros((L, 2))], [T, O]])


def save_images():
    """Construct equilibrium image matrices independently of trajectory data."""
    folder = Path('results') / 'direct'
    folder.mkdir(parents=True, exist_ok=True)
    systems = [linearize(theta) for theta in ANGLES]
    for L in HORIZONS:
        M = np.stack([direct(a, b, L) for a, b in systems])
        np.savez_compressed(folder / f'L{L}.npz', theta=ANGLES, M=M)


def basis(Z):
    U,s,_ = np.linalg.svd(Z,full_matrices=False)
    rank = np.count_nonzero(s > max(Z.shape)*np.finfo(float).eps*s[0])
    return U[:,:rank], s


def run(T):
    folder = Path('results') / f'T{T}'
    folder.mkdir(parents=True,exist_ok=True)
    u = np.random.default_rng(SEED).standard_normal((T,1))
    A,B = map(np.stack,zip(*(linearize(t) for t in ANGLES)))
    X = np.stack([simulate(a,b,u) for a,b in zip(A,B)])
    np.savez(folder/'systems.npz',theta=ANGLES,A=A,B=B,u=u,x=X,dt=DT,b=BETA,seed=SEED)
    failures = 0
    with open(folder/'validation.csv','w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['L','index','theta_rad','control_rank','pe_rank','direct_rank',
                      'hankel_rank','rank_rtol_1e-10','projector_error','passed'])
        for L in HORIZONS:
            pe,spe = basis(hankel(u,L+2))
            matrices,spectra,errors = [],[],[]
            for i,(a,b,x) in enumerate(zip(A,B,X)):
                H = np.vstack([hankel(u,L),hankel(x,L)])
                Q,s = basis(H)
                R,_ = basis(direct(a,b,L))
                ctrl = np.linalg.matrix_rank(np.hstack([b,a@b]))
                err = np.linalg.norm(np.einsum('ik,jk->ij',Q,Q)-np.einsum('ik,jk->ij',R,R),'fro')
                ranks = [pe.shape[1],R.shape[1],Q.shape[1]]
                ok = ctrl == 2 and ranks == [L+2]*3 and err <= 1e-8
                failures += int(not ok)
                out.writerow([L,i,ANGLES[i],ctrl,*ranks,sum(s>s[0]*1e-10),err,ok])
                matrices.append(H)
                spectra.append(s)
                errors.append(err)
            np.savez(folder/f'L{L}.npz',theta=ANGLES,H=matrices,singular_values=spectra,
                     pe_singular_values=spe,projector_error=errors)
            print(T,L,H.shape,max(errors),flush=True)
    print('Failed checks by case:',failures)
    return failures


if __name__ == '__main__':
    save_images()
    if run(200):
        run(110)  # Separate shorter record to diagnose unstable growth
