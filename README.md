# Douglas–Rachford experiments for conic feasibility

This repository contains the code for the numerical experiments from *From error bound to convergence rates: a Douglas-Rachford story* by Scott B. Lindstrom, Bruno F. Lourenço, Tianxiang Liu, and Liam A. Walsh. The five-panel output figure compares distances along four Douglas–Rachford trajectories with reference convergence rates. Each run applies the method to finding a point in $H\cap K$, where $H$ is a supporting plane of the cone $K\subseteq\mathbb{R}^3$.

## Reproduce the figure

The original run used Python 3.13.1 with the package versions in [requirements.txt](requirements.txt).

From the repository root, with `python` pointing to Python 3.13.1, run `python -m venv .venv`. Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the dependencies and generate the figure.

```bash
python -m pip install -r requirements.txt
python cone_dr_experiments.py --output convergence.pdf
```

This writes `convergence.pdf` in the current directory and works in a headless session. To display the figure interactively, run `python cone_dr_experiments.py`. To save a PNG, use `--output convergence.png`. All four runs use fixed initial points and problem data defined in the script.

## Experiments

Each step applies $T_{H,K}=\tfrac12(I+R_K R_H)$, where $R_C=2P_C-I$ and $P_C$ is the Euclidean projector onto $C$. In the code's coordinate order, $K_3$ is the epigraph of $(x,y)\mapsto\lVert(x,y)\rVert_3$, with height $z$. The closed exponential cone $K_{\exp}$ is the closure of $\{(x,y,z)\mid y>0,\ y\exp(x/y)\le z\}$.

| Panel | Cone and supporting plane | Initial point $x^{(0)}$ | Plotted iterations $k$ | Comparison curves |
| --- | --- | --- | --- | --- |
| (a) | $K_3$, tangent at $(1,1,\sqrt[3]{2})$ | $(10,1,1)$ | 1–43 | $a k^{-1/2}$, $a\in\{1,0.5,0.2\}$ |
| (b) | $K_3$, tangent at $(1,0,1)$ | $(10,1,1)$ | 1–30 | $a k^{-1/4}$, $a\in\{1,0.5,0.2\}$ |
| (c) | $K_{\exp}$, $z=0$ (exceptional ray) | $(10,12,-30)$ | 2–30 | $a/\log k$, $a\in\{1,0.5\}$ |
| (d) | $K_{\exp}$, $y=0$ (flat face) | $(0.01,0,1)$ | 1–100 | $\sqrt{k}\,b^{-\sqrt{k}}$, $b\in\{10,20,50\}$ |
| (e) | Same trajectory as (d) | $(0.01,0,1)$ | 1–100 | $d_1 k^{-\rho}$, $\rho\in\{0.1,0.5,1\}$ |

The red points in (a)–(c) give the distance from $x^{(k)}$ to $\operatorname{Fix}T_{H,K}$. Panel (c) begins at $k=2$ because $\log 1=0$.

**Distance plotted in (d) and (e).** The red points give $d_k=\operatorname{dist}(x^{(k)},D)$ for $D=\{0\}\times[0,\infty)^2$. Both legends label this quantity as distance to $\operatorname{Fix}T_{H,K}$. For $H=\{y=0\}$, the full fixed-point set is $(-\infty,0]\times[0,\infty)^2$, and $D$ is its section at $x=0$. 

## Inspect the numerical results

`run_experiments()` returns one NumPy array per trajectory. Array index `k` is the iteration number, including the starting point at `k = 0`. For example, in Python at the repository root, run

```python
from projection_algorithms_new import run_experiments

distances = run_experiments()
print({panel: len(values) for panel, values in distances.items()})
# {'a': 44, 'b': 31, 'c': 31, 'de': 101}
```

To change an initial point, supporting plane, or iteration count, edit `run_experiments()`. The function `make_figure()` defines the comparison curves and panel layout. Both are in [projection_algorithms_new.py](projection_algorithms_new.py).

The numerical cone projections use CVXPY with Clarabel. Exponential-cone projections set the absolute duality-gap tolerance to $10^{-12}$. Run `python cone_projections.py` to print three sample projections, or add `--plot` to display a projection onto $K_5$ in three dimensions. The projection routines and examples are in [cone_projections.py](cone_projections.py).
