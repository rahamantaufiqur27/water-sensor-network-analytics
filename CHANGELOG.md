# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `examples/quickstart.py`: offline example that runs placement on the EPANET
  example network Net1, the classifier on synthetic records, and the
  scheduler on the result.
- `tests/test_examples.py`: runs the example and checks that it prints output.
- `docs/METHODS.md`: methods note covering formulas, constants, assumptions
  and known failure modes.
- `CHANGELOG.md`: this file.
- README: a "More" section linking to the three files above.

## [0.1.0] - 2026-12-20

Initial release.

### Added

- `sensornet.placement`: contamination scenario simulation with EPANET
  through WNTR, exact budgeted placement as a mixed-integer program, a greedy
  heuristic, a random baseline, and per-sensor criticality.
- `sensornet.data`, `sensornet.inject`, `sensornet.features` and
  `sensornet.classify`: USGS sonde record loading, simulated faults and
  events, window features, and a three-way classifier (normal, instrument
  fault, water-quality event) evaluated on held-out stations.
- `sensornet.schedule`: maintenance scheduling as an integer program, with
  ranked-list baselines.
- `sensornet` command line interface with `place`, `classify` and `schedule`
  subcommands.
- `experiments/run_all.py`, with the result files under `results/` and the
  figures under `docs/figures/`.
- Test suite and a GitHub Actions workflow that runs it.
