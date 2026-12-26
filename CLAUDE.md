# CLAUDE.md

RigPI (IROS 2026, arXiv 2606.25212): identifies mass, centre of mass, inertia and Coulomb friction
of a free rigid body or one articulated link by gradient descent through a Newton simulation,
starting from a prior (nominally given by a VLM, here a JSON file). Python, Newton 1.6.1, Warp 1.18.0,
PyTorch. No neural network, no ROS, no robot data in the repository.

## Build and run

```bash
pip install -e ".[dev,viz]"
pytest -q
python examples/identify_revolute.py
python examples/validate_revolute_box.py --check
python examples/identify_free_body.py
```

## Architecture

- `src/rigpi/parameters.py`: raw (softplus, quaternion) to physical parameters; rejects priors whose
  principal moments violate the triangle inequality (equality included).
- `src/rigpi/optimizer.py`: sign-gradient step scaled by the prior range (`relative_step` 1 %), with backtracking.
- `src/rigpi/losses.py`, `bounds.py`: Eqs. 4-6 of the paper.
- `src/rigpi/backends/newton_rigid.py`: free body, semi-implicit solver.
- `src/rigpi/backends/newton_articulated.py`: one link of a URDF, Featherstone solver.
- `configs/`: demo scenarios and illustrative priors (not real VLM output).

## Docker (replication)

- `Dockerfile`: CPU image, non-root; default command `docker/demo.py` (tests, examples, `--check`).
- `docker/random_priors.py`: the same examples from random priors inside the authors' bounds.
- `docker/box_landscape.py`: known-box fit from random starts with other friction smoothing scales.
- `docker/standin_table2.py`: stand-in for Table II on trajectories simulated by the replicators.
- `docker/suggested_fix.patch`: 1 ms time step with smoothing 0.005 for the known-box check (proposed upstream, not applied in the image).
  Only the masses, inertias and initial guesses come from the paper.

```bash
docker build -t osrr/eigenoperator__rigpi:demo .
docker run --rm --cpus=2 --memory=24g -e NVIDIA_VISIBLE_DEVICES=void osrr/eigenoperator__rigpi:demo
```
