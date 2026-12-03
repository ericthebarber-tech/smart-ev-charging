# Managing the Grid Impact of Growing Electric Vehicle Adoption Through Smart Charging

This repository contains the Python scripts and simulation results accompanying the paper *Managing the Grid Impact of Growing Electric Vehicle Adoption Through Smart Charging* by Eric He, and mentored by Professor Hepeng Li at the University of Maine.

I wrote the study-specific scripts and used [GridAges](https://github.com/hepengli/GridAges), the grid simulation platform developed by Hepeng Li, to run the experiments. The study compares four EV charging strategies on an IEEE 34-node distribution grid over 365 test days. The four strategies are: uncontrolled charging, lowest-price charging, DreamerV3-based smart charging, and a perfect-foresight benchmark. The study also analyzes how the share of vehicles participating in smart charging affects peak grid demand and the fraction of vehicles that reach their charging target before departure.

## Repository contents

- `smart_ev_charging/` contains the training, evaluation, and plotting scripts for the EV charging study.
- `smart_ev_charging/results_selected_methods/` contains CSV results for the comparison of the four charging strategies.
- `smart_ev_charging/results_smart_participation/` contains CSV results for the experiments that varied the share of vehicles participating in smart charging.
- `microgrid_ems/train.py` is a separate script I wrote to train a PPO agent in the GridAges IEEE 13-node microgrid environment.

## Recreate Figures 3–6 from the included CSVs

The plotting scripts read the saved CSVs directly. This means the four figures from the study can be recreated without retraining the controller or rerunning the simulations.

| Paper figure | What it shows | Script |
| --- | --- | --- |
| Figure 4 | Daily peak grid demand across the four charging strategies | `plot_grid_import.py` |
| Figure 5 | EV charging profiles and battery state of charge at departure | `plot_ev_soc.py` |
| Figure 6 | Peak-demand reduction and charging-target success at different participation levels | `plot_participation_hypothesis.py` |
| Figure 7 | How daily charging and grid-import profiles change with participation | `plot_participation_mechanism.py` |

Starting in the repository’s main folder, run:

```bash
cd smart_ev_charging
python3 -m pip install numpy pandas matplotlib
python3 plot_grid_import.py
python3 plot_ev_soc.py
python3 plot_participation_hypothesis.py
python3 plot_participation_mechanism.py
```

## Figure 2 and new simulation runs

Figure 2 shows training progress. Its plotting script, `plot_training_curves.py`, reads a TensorBoard event log from the original training run. 

