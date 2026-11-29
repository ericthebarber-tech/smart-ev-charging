# Managing the Grid Impact of Growing Electric Vehicle Adoption Through Smart Charging

This repository contains the Python scripts I wrote for my study of how
coordinated electric vehicle (EV) charging affects peak electricity demand
and the energy delivered to vehicles.

## Simulation platform

I ran the EV charging experiments using [GridAges](https://github.com/hepengli/GridAges),
the grid simulation platform developed by H. Li. GridAges provided the
simulation environment. My scripts compare charging strategies, evaluate
the effect of EV participation in smart charging, and generate figures
from the simulation results.

## Repository contents

- `smart_ev_charging/` contains the scripts for the paper’s IEEE 34-node
  grid experiments. The study compares uncontrolled charging, lowest-price
  charging, DreamerV3-based smart charging, and a perfect-foresight benchmark.
- `microgrid_ems/train.py` is a separate training script I wrote for a PPO
  agent in the GridAges IEEE 13-node microgrid environment.

## Generating figures

`evaluate_selected_methods_paper.py` writes comparison results to
`results_selected_methods/`. The plotting scripts `plot_grid_import.py`
and `plot_ev_soc.py` read CSV files from that folder to produce figures
for grid import and EV state of charge.
