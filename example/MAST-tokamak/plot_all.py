import os
import sys

import numpy as np
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))

jobid = sys.argv[1] if len(sys.argv) > 1 else "mast"

nslices = 0
while os.path.exists(f"{jobid}.{nslices + 1}.plot"):
    nslices += 1
if nslices == 0:
    sys.exit(f"no {jobid}.<n>.plot files found; run input_magtrace.jl first")

data = [np.loadtxt(f"{jobid}.{i + 1}.plot", delimiter=",", usecols=(0, 1, 2), unpack=True) for i in range(nslices)]

ntr = max(d[2].max() for d in data)
R_c = np.concatenate([d[0][d[2] >= ntr] for d in data])
Z_c = np.concatenate([d[1][d[2] >= ntr] for d in data])
r_lo, r_hi = R_c.min(), R_c.max()
pad_r = 0.1 * (r_hi - r_lo)
zmax = 1.1 * np.abs(Z_c).max()

ncol = min(nslices, 4)
nrow = int(np.ceil(nslices / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 4.2 * nrow), squeeze=False)

for i, (R, Z, _) in enumerate(data):
    ax = axes[i // ncol][i % ncol]
    ax.plot(R, Z, color="red", marker=".", markersize=0.5, markeredgewidth=0, linewidth=0)
    ax.set_xlim(r_lo - pad_r, r_hi + pad_r)
    ax.set_ylim(-zmax, zmax)
    ax.set_aspect(1)
    ax.set_xlabel(r"$R$ [m]")
    ax.set_ylabel(r"$Z$ [m]")
    ax.set_title(rf"$\phi \cdot N_{{FP}}/2\pi$ = {i / nslices:.3f}", fontsize=10)
    ax.grid(True)

for j in range(nslices, nrow * ncol):
    axes[j // ncol][j % ncol].axis("off")

plt.tight_layout()
plt.savefig(f"{jobid}_poincare_all.png", dpi=200)
print(f"Saved -> {jobid}_poincare_all.png ({nslices} planes)")
plt.show()
