"""Euclidean projections and boundary geometry for the conic experiments.

The p-cone uses coordinates (u, t), with the height t in the LAST position.
The exponential cone uses the CVXPY coordinate order (x, y, z). 
By default, the exponential cone projection is computed using CVXPY; by changing the `friberg' argument of project_Kexp to `True' the pojection is calculated using a Python implementation of Friberg's algorithm.

Note that the paper uses the coordinate order (z,x,y).

Running this file prints three sample projections. To display the
three-dimensional example, run python cone_projections.py --plot.
"""

from dataclasses import dataclass
from math import exp
from friberg_exp_cone_projection import proj_primalexpcone

import cvxpy as cp
import numpy as np


def _solve_projection(problem, variable, **solver_options):
    """Solve with Clarabel and return the projected point."""
    problem.solve(solver=cp.CLARABEL, **solver_options)
    if (
        problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        or variable.value is None
    ):
        raise RuntimeError(
            f"Clarabel could not compute the projection (status {problem.status})."
        )
    return variable.value


def project_Kp(x, p):
    """Project (u, t) onto K_p = {(v, s) : ||v||_p <= s} for p >= 1.

    Points already in K_p project to themselves. The Lorentz cone (p = 2)
    has a closed-form projection. For the other exponents we minimise the
    squared Euclidean distance subject to membership in K_p.
    """
    x = np.asarray(x)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(
            "x must be a nonempty vector with the height in its last coordinate."
        )
    if not p >= 1:
        raise ValueError("The p-cone requires p >= 1.")
    if x.size == 1:
        return np.maximum(x, 0)

    u, t = x[:-1], x[-1]
    if t >= np.linalg.norm(u, ord=p):
        return x.copy()

    if p == 2:
        radius = np.linalg.norm(u)
        if t <= -radius:
            return np.zeros_like(x)
        height = (t + radius) / 2.0
        return np.r_[(height / radius) * u, height]

    projected = cp.Variable(x.size)
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(x - projected)),
        [cp.norm(projected[:-1], p) <= projected[-1]],
    )
    return _solve_projection(problem, projected)


def project_Kexp(x, friberg=False):
    """Project (x, y, z) onto the closed exponential cone.

    For y > 0, membership means y exp(x/y) <= z. At y = 0 the
    cone contains the face {(x, 0, z) : x <= 0, z >= 0}. The experiment
    uses Clarabel with absolute duality-gap tolerance 1e-12.

    If friberg=True, the projection is computed using Friberg's algorithm.
    """
    if not friberg:
        x = np.asarray(x)
        if x.shape != (3,):
            raise ValueError("The exponential cone has three coordinates (x, y, z).")

        projected = cp.Variable(3)
        problem = cp.Problem(
            cp.Minimize(cp.sum_squares(projected - x)),
            [cp.ExpCone(projected[0], projected[1], projected[2])],
        )
        output = _solve_projection(problem, projected, tol_gap_abs=1e-12)
    else:
        pMatrix = np.array([[0,0,1], [0,1,0], [1,0,0]]) # permutation matrix needed to transform into Friberg's coordinates
        output = pMatrix @ proj_primalexpcone(pMatrix @ x)[0]

    return output


def _graph_tangent_vectors(gradient):
    """Tangent directions of the graph t = f(x, y) at the given gradient."""
    fx, fy = gradient
    return np.array([[1, 0, fx], [0, 1, fy]])


@dataclass
class PNormCone:
    """The p-cone, with tangent geometry for its graph in three dimensions."""

    p: float

    def project(self, point):
        return project_Kp(point, self.p)

    def boundary_height(self, xy):
        return np.linalg.norm(xy, ord=self.p)

    def _gradient(self, xy):
        """A supporting slope of the norm graph, unique at smooth points."""
        x, y = xy
        p = self.p
        if p == 1:
            # At a zero coordinate either sign supports the 1-norm.
            return np.where(np.asarray(xy) < 0, -1, 1)
        if not 1 < p < np.inf or (x == 0 and y == 0):
            raise ValueError(
                "The smooth p-cone tangent requires 1 < p < infinity and nonzero (x, y)."
            )
        absolute_xy = np.abs(xy)
        power_sum = abs(x) ** p + abs(y) ** p
        return np.sign(xy) * absolute_xy ** (p - 1) * power_sum ** (1 / p - 1)

    def get_tangentplane(self, xy):
        """Return two vectors spanning the supporting plane at (x, y, ||(x, y)||_p)."""
        return _graph_tangent_vectors(self._gradient(xy))

    def get_outnormal(self, xy):
        """Return the outward normal (f_x, f_y, -1) of the epigraph."""
        return np.r_[self._gradient(xy), -1]


class ExponentialCone:
    """The closed exponential cone in coordinates (x, y, z)."""

    @staticmethod
    def project(point):
        return project_Kexp(point)

    @staticmethod
    def _gradient(xy):
        x, y = xy
        slope = exp(x / y)
        return slope, slope * (1 - x / y)

    def get_tangentplane(self, xy):
        """Span of the tangent plane on the curved surface or of the flat face."""
        if xy[1] > 0:
            return tuple(_graph_tangent_vectors(self._gradient(xy)))
        return np.array([-1, 0, 0]), np.array([0, 0, 1])

    def get_outnormal(self, xy):
        """The graph's outward normal, or the outward normal of the flat face."""
        if xy[1] > 0:
            return np.r_[self._gradient(xy), -1]
        return np.array([0, -1, 0])


def main():
    """Display a point and its projection on the boundary of K_5."""
    import matplotlib.pyplot as plt

    p = 5
    point = np.array([0.5, 2.0, 1.0])
    projected = project_Kp(point, p)

    grid = np.linspace(-3, 3, 100)
    y1, y2 = np.meshgrid(grid, grid)
    height = (np.abs(y1) ** p + np.abs(y2) ** p) ** (1 / p)

    figure = plt.figure()
    ax = figure.add_subplot(111, projection="3d")
    ax.plot_surface(y1, y2, height, alpha=0.5, color="cyan", edgecolor="none")
    ax.scatter(*point, color="red", s=50, label="$x$")
    ax.scatter(*projected, color="green", s=50, label="Projection")
    segment = np.vstack((point, projected))
    ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], "k--")
    ax.set(
        xlabel="$y_1$",
        ylabel="$y_2$",
        zlabel="$y_0$",
        title=f"Set $K_{{{p}}}$ with point $x$ and its projection",
    )
    ax.legend()
    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Examples of Euclidean cone projections."
    )
    parser.add_argument(
        "--plot", action="store_true", help="Show the 3D projection example."
    )
    if parser.parse_args().plot:
        main()
    else:
        example = np.array([1.0, 1.0, 1.0])
        print("Projection onto K_2:", project_Kp(example, p=2))
        print("Projection onto K_5:", project_Kp(example, p=5))
        print("Projection onto K_exp:", project_Kexp(example))
