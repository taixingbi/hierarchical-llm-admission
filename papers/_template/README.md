# <Venue Year> — <Paper title>

Paper: `paper.pdf` (add when there is a draft). Design: [docs/experiment-design.md](docs/experiment-design.md). Claims: [results/SUMMARY.md](results/SUMMARY.md).

## Status

<Which RQs / experiments are locked, which are open. Name any results that must not be cited.>

## Locked knobs

<Values derived from earlier runs (e.g. C_knee, R_knee, SLO), with the result dir each came from.>

## Reproduce

```bash
E=papers/<slug>/experiments
python scripts/run_experiment.py $E/<spec>.yaml --port 8080
```
