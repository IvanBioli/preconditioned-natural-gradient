# randngd

**Natural gradient descent (Gauss–Newton) for neural networks in JAX, made scalable with randomized preconditioners.**

[![PyPI](https://img.shields.io/pypi/v/randngd?color=0B1A33)](https://pypi.org/project/randngd/)
[![Python](https://img.shields.io/pypi/pyversions/randngd?color=0B1A33)](https://pypi.org/project/randngd/)
[![License](https://img.shields.io/badge/license-Apache--2.0-0B1A33)](https://github.com/IvanBioli/preconditioned-natural-gradient/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/CMAME-10.1016%2Fj.cma.2026.119456-0B1A33)](https://doi.org/10.1016/j.cma.2026.119456)
[![arXiv](https://img.shields.io/badge/arXiv-2505.11638-b31b1b.svg)](https://arxiv.org/abs/2505.11638)

```bash
pip install randngd
```

`randngd` is an optimiser for least-squares losses of neural networks, such as
**neural PDE solvers** and other physics-based training problems, where you need
accuracy well beyond what Adam or BFGS reach.

Natural gradient descent (NGD) is among the most accurate optimisers for these
problems, but each step solves a linear system with the n × n Gramian `G = JᵀJ`,
which costs O(n³) if done directly. `randngd` solves it **matrix-free** with
conjugate gradients, never assembling `G`, and makes CG converge in a few iterations
with **randomized low-rank preconditioners** (Nyström, randomly pivoted Cholesky). You
get the accuracy of NGD at a cost that scales to larger networks.

- **Plugs into [Optimistix](https://github.com/patrick-kidger/optimistix):** the
  solver is a regular `optimistix` minimiser; parameters can be any pytree (arrays,
  Equinox models, Flax parameters).
- **Give it residuals, not matrices:** you write the residual at one point; `randngd`
  builds Jacobian-vector products, batching and the Gramian.
- **Automatic damping** of `(G + μI) d = ∇L` (eigenvalue-based or Levenberg–Marquardt)
  and an Armijo line search, so there is no learning rate to tune.
- **Memory under control:** Jacobians are kept in memory, or recomputed batch by batch
  for large point sets.

## Quick start

Solve `-Δu = f` on the unit square with a small network:

```python
import jax
import jax.numpy as jnp
import optimistix as optx
import randngd  # note: enables float64 in JAX

# A small MLP u(params, x); any pytree of parameters works (e.g. an Equinox model)
def init_mlp(key, sizes=(2, 32, 32, 1)):
    keys = jax.random.split(key, len(sizes) - 1)
    return [(jax.random.normal(k, (m, n)) / jnp.sqrt(n), jnp.zeros(m))
            for k, n, m in zip(keys, sizes[:-1], sizes[1:])]

def u(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(W @ x + b)
    W, b = params[-1]
    return (W @ x + b)[0]

# Poisson problem -Δu = f on the unit square, u = 0 on the boundary
f = lambda x: 2 * jnp.pi**2 * jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1])
laplacian = lambda p, x: jnp.trace(jax.hessian(u, argnums=1)(p, x))

# Residuals at ONE point; randngd vectorises them over the points
r_int = lambda p, x: -laplacian(p, x) - f(x)
r_bdry = lambda p, x: u(p, x)

k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
x_int = jax.random.uniform(k1, (1000, 2))
s, zero, one = jax.random.uniform(k2, (50,)), jnp.zeros(50), jnp.ones(50)
x_bdry = jnp.concatenate([jnp.stack(e, 1) for e in [(s, zero), (s, one), (zero, s), (one, s)]])
params = init_mlp(k3)

def loss(p, args=None):
    return (0.5 * jnp.mean(jax.vmap(r_int, (None, 0))(p, x_int) ** 2)
            + 0.5 * jnp.mean(jax.vmap(r_bdry, (None, 0))(p, x_bdry) ** 2))

# Gauss–Newton metric G = J^T J / N, applied matrix-free (never assembled)
metric = randngd.metrics.gauss_newton([(r_int, x_int), (r_bdry, x_bdry)], params)

# NGD step: CG on (G + μI) d = ∇L, preconditioned by a randomized Nyström sketch
solver = randngd.ngd_solver(randngd.NystromNGD(metric, ell_max=200, key=0))

sol = optx.minimise(loss, solver, params, max_steps=200, throw=False)
print(f"loss: {loss(params):.2e} -> {loss(sol.value):.2e}")  # 5.13e+01 -> 8.07e-11
```

The loss must be `Σ_t mean_i ½ r_t(params, x_i)²`, a sum of mean squared residual
terms matching the `(residual, points)` pairs given to the metric. Nothing here is
specific to PDEs: any least-squares fit of a model works the same way.

## The pieces

### 1. A metric: `params -> Gramian`

| Function | Gramian | When |
| --- | --- | --- |
| `randngd.metrics.gauss_newton(terms, params)` | `Σ_t w_t J_tᵀ J_t` | least-squares losses (default weight `w_t = 1/N_t`) |
| `randngd.metrics.finite_element(model, nodes, M, params)` | `Jᵀ M J` | networks interpolated on a finite element space, with a mass/energy matrix `M` |

`representation=` chooses how products with `G` are computed:
`"jacobians"` (default, keeps the Jacobians), `"matfree"` (recomputes them
`batch_size` points at a time, for large point sets) or `"full"` (assembles `G`,
needed by `NGDFull`). For anything else, build a `randngd.Gramian` yourself
(`Gramian.from_jacobians`, `from_full_matrix`, `from_matfree_terms`) from the
building blocks in `randngd.jacobians`.

### 2. A preconditioner: how the NGD system is solved

| Class | Solve of `(G + μI) d = ∇L` | Use it for |
| --- | --- | --- |
| `NystromNGD` | CG + randomized Nyström preconditioner | **good default** for medium and large networks |
| `RPCholNGD` | CG + block randomly pivoted Cholesky preconditioner | alternative to Nyström, built from columns of `G` |
| `NGDMatrixFree` | CG without preconditioner | baseline; cheap steps, many CG iterations |
| `NGDFull` | assemble `G`, Cholesky | small networks (n up to a few thousand) |

`ell_max` is the rank budget of the randomized preconditioners (the sketch size grows
adaptively up to it); the inner CG is set with
`cg=randngd.ConjugateGradient(maxiter=...)`.

### 3. Damping

`damping=randngd.EigenvalueDamping()` (default) sets
`μ = max(factor · eps · λ_max(G), min_mu(loss))`, with strong damping while the loss is
large; `damping=randngd.LevenbergMarquardt()` uses the classic gain-ratio rule.

### 4. The solver

`randngd.ngd_solver(preconditioner)` returns an Optimistix minimiser (preconditioned
gradient descent with Armijo backtracking). Pass `search=` to use another Optimistix
line search, `rtol`/`atol` for a stopping criterion. Use it with `optx.minimise`, or
drive `solver.step` yourself for logging.

### Precision

Importing `randngd` switches JAX to **double precision**, which NGD needs because the
Gramians are very ill-conditioned. Create the parameters after the import (or in
float64). To opt out, set `RANDNGD_ENABLE_X64=0` before the import.

## Examples and reproducing the paper

The repository also contains the scripts of the paper's experiments (they are not part
of the PyPI package):

| Script | Problem |
| --- | --- |
| `poisson3d.py` | Poisson equation, unit cube |
| `poisson3d_large.py` | the same with 10⁵ points, batched matrix-free Gramian |
| `heat3p1d.py` | heat equation, 3+1D space-time |
| `kovasznay2d.py` | Kovasznay flow (steady Navier–Stokes), two networks, LM damping |
| `feinn_deepritz2d.py` | network interpolated on finite elements, Ritz energy |
| `feinn_drt2d.py` | convection–diffusion–reaction, finite elements, dual-norm residual |

```bash
git clone https://github.com/IvanBioli/preconditioned-natural-gradient.git
cd preconditioned-natural-gradient
pip install -e ".[examples]"   # randngd, flax, tensorboardX, scipy, ssbroyden-optimistix

python examples/poisson3d.py --method nystrom_gaussian --seed 0
python examples/poisson3d.py --method rpchol --set gamma=100 ell_max=300
python examples/kovasznay2d.py --method ngd_matfree --maxiter 200
```

Methods: `ngd_full`, `ngd_matfree`, `rpchol`, `nystrom_gaussian`, `nystrom_sampling`
(NGD), and the baselines `bfgs`, `ssbroyden`, `lbfgs` (from
[ssbroyden-optimistix](https://github.com/IvanBioli/ssbroyden_optimistix)) and `adam`.
Each script's `DEFAULTS` block holds the paper's settings for that problem;
`--set FIELD=VALUE` overrides any field of `examples/_common/methods.py:Settings`.
Runs are logged to TensorBoard under `--results-root` (default `results/`). See
[examples/README.md](https://github.com/IvanBioli/preconditioned-natural-gradient/blob/main/examples/README.md)
for all options.

<details>
<summary><b>Optional dependencies of the finite element examples</b></summary>

- the FE data are exported once with DOLFINx 0.9
  (`python examples/fe_assets/build_assets.py --problem poisson_2pi`, and
  `--problem canuto1_smooth`), see [examples/fe_assets](https://github.com/IvanBioli/preconditioned-natural-gradient/tree/main/examples/fe_assets);
- the dual-norm residual example applies `K^{-1}` with NVIDIA cuDSS through
  [spineax](https://github.com/Naruki-Ichihara/spineax) (the paper's runs used commit
  `20f2e692`):
  `pip install "git+https://github.com/Naruki-Ichihara/spineax.git@20f2e692bf8eededc78ecd893c829b79b8f41e62"`.
  `--kinv dense_cholesky` and `--kinv host_splu` work without it (with different
  rounding).

The paper's experiments ran in double precision on an NVIDIA RTX 4090.

</details>

<details>
<summary><b>Paper ↔ code</b></summary>

| Paper | Code |
| --- | --- |
| Alg. 1 (NGD as preconditioned GD) | `randngd.optx.PreconditionedGradientDescent`, `randngd.ngd_solver` |
| Alg. 2 (direct solve) | `randngd.NGDFull` |
| Alg. 3 (matrix-free, CG) | `randngd.NGDMatrixFree` |
| Alg. 4 (Nyström-preconditioned CG) | `randngd.NystromNGD` |
| Alg. 5 (RPCholesky-preconditioned CG) | `randngd.RPCholNGD` |
| Alg. 6 (Nyström sketch) | `randngd.nystrom` |
| Alg. 7–8 (block RPCholesky) | `randngd.rpcholesky` |
| Gramian representations (Table 1) | `randngd.Gramian`, `randngd.metrics`, `randngd.jacobians` |
| Choice of the damping μ (§4.3) | `randngd.damping` |

The examples run the paper's configurations by default, including a few behaviours of
the original code that the library does not use by default (e.g. the step size in the
Levenberg–Marquardt gain ratio, a minimum step size in the Armijo search); each is a
named argument set in `examples/_common/methods.py`.

</details>

## Compatibility

Python ≥ 3.11, JAX ≥ 0.4.38, Optimistix 0.0.11 and 0.1. Install JAX for your hardware
first (e.g. `pip install "jax[cuda13]"`); see the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

Issues and pull requests are welcome.

## Citation

If you use `randngd`, please cite the paper, published in *Computer Methods in Applied
Mechanics and Engineering* ([doi:10.1016/j.cma.2026.119456](https://doi.org/10.1016/j.cma.2026.119456);
preprint: [arXiv:2505.11638](https://arxiv.org/abs/2505.11638)):

```bibtex
@article{bioli2027accelerating,
  title    = {Accelerating natural gradient descent for {PINNs} with randomized numerical linear algebra},
  journal  = {Computer Methods in Applied Mechanics and Engineering},
  volume   = {464},
  pages    = {119456},
  year     = {2027},
  issn     = {0045-7825},
  doi      = {10.1016/j.cma.2026.119456},
  url      = {https://www.sciencedirect.com/science/article/pii/S0045782526007292},
  author   = {Ivan Bioli and Carlo Marcati and Giancarlo Sangalli},
  keywords = {Natural gradient, Randomized Numerical Linear Algebra, Preconditioning, Neural networks, PDEs},
  abstract = {Natural Gradient Descent (NGD) has emerged as a promising optimization algorithm for training neural network-based solvers for partial differential equations (PDEs), such as Physics-Informed Neural Networks (PINNs). However, its practical use is often limited by the high computational cost of solving linear systems involving the Gramian matrix. While matrix-free NGD methods based on the conjugate gradient (CG) method avoid explicit matrix inversion, the ill-conditioning of the Gramian significantly slows the convergence of CG. In this work, we extend matrix-free NGD to broader classes of problems than previously considered and propose the use of Randomized Numerical Linear Algebra (RandNLA) techniques for efficient preconditioning of the inner CG solver. The resulting algorithms demonstrate substantial performance improvements over existing NGD-based methods on a range of PDE problems discretized using neural networks, and offer competitive results compared to other state-of-the-art optimizers.}
}
```

To refer to an exact version of the code, it is archived on Zenodo: version 0.1.0 is
[doi:10.5281/zenodo.23297667](https://doi.org/10.5281/zenodo.23297667); all versions:
[doi:10.5281/zenodo.23297666](https://doi.org/10.5281/zenodo.23297666).

## Acknowledgements

- The collocation-point samplers and differential operators in
  `examples/_common/unified_pinns.py` are taken unchanged from the unified-pinns code
  of Marius Zeinhofer et al. (MIT License,
  [LICENSE-unified-pinns](https://github.com/IvanBioli/preconditioned-natural-gradient/blob/main/examples/_common/LICENSE-unified-pinns)).
- `randngd.optx` contains code adapted from Optimistix (Apache-2.0).

## License

Apache-2.0, see [LICENSE](https://github.com/IvanBioli/preconditioned-natural-gradient/blob/main/LICENSE).
