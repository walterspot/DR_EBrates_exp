# Douglas–Rachford experiments for conic feasibility

This repository contains the code for the numerical experiments from *On convergence rates from error bounds for Douglas-Rachford splitting for a cone and a hyperplane* by Scott B. Lindstrom, Bruno F. Lourenço, Tianxiang Liu, and Liam A. Walsh. The two output figures compare distances along four Douglas–Rachford trajectories with reference convergence rates. Each run applies the method to finding a point in $H\cap K$, where $H$ is a supporting plane of the cone $K\subseteq\mathbb{R}^3$.


## Reproduce the figure

The original run used Python 3.13.1 with the package versions in [requirements.txt](requirements.txt).

From the repository root, with `python` pointing to Python 3.13.1, run `python -m venv .venv`. Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the dependencies and generate the figure.

```bash
python -m pip install -r requirements.txt
python cone_dr_experiments.py --output convergence.pdf
```

Each figure starts at panel (a). The script appends the panel letters to the requested filename and saves two single-row figures in the current directory.

| Output file | Panels, left to right | Cone |
| --- | --- | --- |
| `convergence_ab.pdf` | (a), (b) | $K_3$ |
| `convergence_abc.pdf` | (a), (b), (c) | $K_{\exp}$ |

Use `--output convergence.png` to save both figures as PNGs. Both export commands work in a headless session. To display both figures interactively, run `python cone_dr_experiments.py`. All four runs use fixed initial points and problem data defined in the script.
## Experiments

Each step applies $T_{H,K}=\tfrac12(I+R_K R_H)$, where $R_C=2P_C-I$ and $P_C$ is the Euclidean projector onto $C$. In the code's coordinate order, $K_3$ is the epigraph of $(x,y)\mapsto\lVert(x,y)\rVert_3$, with height $z$. The exponential cone $K_{\exp}$ is the closure of $\\{(x,y,z)\mid y>0,\ y\exp(x/y)\le z \\}$.

### First figure — the 3-cone

Both panels plot the distance from $x^{(k)}$ to $\mathrm{Fix}T_{H,K}$ in red. The two supporting planes are tangent to $K_3$ at different points.

| Panel | Point of tangency | Initial point $x^{(0)}$ | Plotted iterations $k$ | Comparison curves | Data key |
| --- | --- | --- | --- | --- | --- |
| (a) | $(1,1,\sqrt[3]{2})$ | $(10,1,1)$ | 1–43 | $a k^{-1/2}$, $a\in\{1,0.5,0.2\}$ | `a` |
| (b) | $(1,0,1)$ | $(10,1,1)$ | 1–10000 | $a k^{-1/4}$, $a\in\{1,0.5,0.2\}$ | `b` |

### Second figure — the exponential cone

| Panel | Supporting plane | Initial point $x^{(0)}$ | Plotted iterations $k$ | Comparison curves | Data key |
| --- | --- | --- | --- | --- | --- |
| (a) | $z=0$ (exceptional ray) | $(10,12,-30)$ | 2–10000 | $a/\log k$, $a\in\{1,0.5\}$ | `c` |
| (b) | $y=0$ (flat face) | $(0.01,0,10000)$ | 1–26 | $\sqrt{k} b^{-\sqrt{k}}$, $b\in\{10,20,50\}$ | `de` |
| (c) | $y=0$ (flat face) | $(0.01,0,10000)$ | 1–26 | $d_1 k^{-\rho}$, $\rho\in\{0.1,0.5,1\}$ | `de` |

**Panel (a)** plots the distance from $x^{(k)}$ to $\mathrm{Fix}T_{H,K}$ in red. The comparison starts at $k=2$ because $\log 1=0$.

**Panels (b) and (c)** compare the same trajectory with two families of curves. The red points give $d_k=\mathrm{dist}(x^{(k)},D)$ for $D=\{0\}\times[0,\infty)^2$. Both legends label this quantity as distance to $\mathrm{Fix}T_{H,K}$. For $H=\{y=0\}$, the full fixed-point set is $(-\infty,0]\times[0,\infty)^2$, and $D$ is its section at $x=0$. Note that comparison curves of panel (c) use the computed $d_1\approx 0.00973$ as their prefactors, displayed as $0.01$ in the legend.

## Inspect the numerical results

`run_experiments()` returns a dictionary of four NumPy arrays, one per trajectory. The data keys in the tables retain the original identifiers for use in existing scripts. Array index `k` is the iteration number, including the starting point at `k = 0`. For example, in Python at the repository root, run

```python
from cone_dr_experiments import make_figures, run_experiments

distances = run_experiments()
print({key: len(values) for key, values in distances.items()})
# {'a': 44, 'b': 10001, 'c': 10001, 'de': 27}

fig_p, fig_exp = make_figures(distances)
```

To change an initial point, supporting plane, or iteration count, edit `run_experiments()`. The constant `PANEL_SIZE_INCHES` controls the width and height of each plotting area in both figures. See [cone_dr_experiments.py](cone_dr_experiments.py).

The numerical cone projections use CVXPY with Clarabel. Exponential-cone projections set the absolute duality-gap tolerance to $10^{-12}$. Run `python cone_projections.py` to print three sample projections, or add `--plot` to display a projection onto $K_5$ in three dimensions. The projection routines and examples are in [cone_projections.py](cone_projections.py).
