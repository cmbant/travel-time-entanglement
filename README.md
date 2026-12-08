# Travel-time entanglement Hamiltonian and entanglement spectrum of one-dimensional inhomogeneous Fermi gases: companion material

**Repository:** <https://github.com/cmbant/travel-time-entanglement> · **Compiled PDF:** [Companion document](companion/free_fermion_companion.pdf) · **Paper:** Hexagon preprint [hexagon:2612.00804v1](https://hexagonmath.org/2612.00804v1)

This repository accompanies the paper *Travel-time entanglement Hamiltonian and entanglement spectrum of one-dimensional inhomogeneous Fermi gases* by Antony
Lewis (Hexagon preprint hexagon:2612.00804v1, https://hexagonmath.org/2612.00804v1). The paper proves that, for one-dimensional free fermions in a smooth inhomogeneous potential,
the entanglement Hamiltonian of a cut on a classical Fermi orbit is the anticommutator of the single-particle Hamiltonian
with the cosine of the classical Fermi travel time, and derives the entropy, counting statistics and spectral consequences.
The companion document collects the longer proofs, sharper rates and extensions (several intervals, rings, turning points,
continuum traps) that the paper cites. The paper itself is on Hexagon and is not part of this repository; the companion's
references to its numbering (theorem, equation and page numbers) are those of the Hexagon version.

## Contents

| folder | contents |
|---|---|
| `companion/` | `free_fermion_companion.tex`, the companion document, and its compiled PDF `free_fermion_companion.pdf` |
| `notes/` | the parts of the companion document: `free_fermion_companion.tex` inputs them unchanged |
| `verifiers/` | the finite computations cited in the paper and in the companion document: Python scripts, their captured output in `logs/`, `MAP.md` (script, log, and the paper and companion labels that name it) and `requirements.txt` |

The PDF is built from exactly the sources in this tree. References from the companion to the paper are fixed to the
numbers of the Hexagon version, so the companion compiles on its own.

## Claim classes

Statements in the paper and in the companion document are proved unless marked otherwise. A statement marked *given* is proved from one named
external theorem; a statement marked *numerical evidence* or *open / conjectural* is not a proof, and **numerical evidence
is never used in a proof**. The verifiers are exact-symbolic identities, finite-dimensional checks of the algebra, or
numerical illustrations of proved statements and of the figures; a verifier backs a proof only where the documents say that
it certifies an exact identity. `explore_*` scripts are numerical exploration only.

## Running the verifiers

Python 3.10 or later (the logs were captured with Python 3.13).

```bash
python3 -m pip install -r verifiers/requirements.txt
cd verifiers
python3 verify_w1_cb_rigidity.py      # a few seconds; exits 0 and prints the same as logs/verify_w1_cb_rigidity.txt
```

Run each script from `verifiers/` (some read their sibling scripts or logs by relative path). Every `verify_*` script
prints its checks and exits with status 0 if all pass; its captured output is `logs/<script>.txt`, and runtime and
floating-point details may differ in the last digits. The scripts cover both the paper and the companion document: the
paper says its figure and numerical-check scripts are distributed with the companion. `MAP.md` lists, for each script,
the labels of the paper and of the companion that cite it. The four `verify_w1_physics_fig*.py` scripts and
`verify_w1_manuscript_figure.py` regenerate the figures of the paper (they write to `paper/figures/`, created if absent).

## Building the PDF

```bash
cd paper
pdflatex free_fermion_companion.tex && pdflatex free_fermion_companion.tex
```

The companion uses only standard packages; no RevTeX is needed.

## Citation

If you use this work, please cite the paper and this repository:

```bibtex
@misc{hexagon:2612.00804v1,
  author       = {Lewis, Antony},
  title        = {Travel-time entanglement Hamiltonian and entanglement spectrum of one-dimensional inhomogeneous Fermi gases},
  key          = {hexagon:2612.00804v1},
  howpublished = {Hexagon preprint hexagon:2612.00804v1},
  url          = {https://hexagonmath.org/2612.00804v1},
  year         = {2026}
}

@software{Lewis_travel_time_entanglement_companion,
  author  = {Lewis, Antony},
  title   = {Companion material for ``Travel-time entanglement Hamiltonian and entanglement spectrum of one-dimensional inhomogeneous Fermi gases''},
  doi     = "{{DOI}}",
  url     = "https://github.com/cmbant/travel-time-entanglement",
  year    = {2026}
}
```

## Licence

The code in `verifiers/` is MIT-licensed and the documents in `companion/` and `notes/` are CC BY 4.0. See `LICENSE`.
