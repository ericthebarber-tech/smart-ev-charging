# Managing the Grid Impact of Growing Electric Vehicle Adoption Through Smart Charging

This repository contains the Python scripts I wrote for the paper *Managing the Grid Impact of Growing Electric Vehicle Adoption Through Smart Charging*, by Eric He and Hepeng Li.

I used [GridAges](https://github.com/hepengli/GridAges), a grid simulation platform developed by Hepeng Li, to study how electric vehicle (EV) charging affects peak electricity demand on an IEEE 34-node distribution grid. My scripts compare four charging strategies over 365 test days: uncontrolled charging, lowest-price charging, DreamerV3-based smart charging, and a perfect-foresight benchmark. They also evaluate how peak demand and vehicle charging outcomes change as more EVs participate in smart charging.

## Repository contents

- `smart_ev_charging/` contains the training, evaluation, and plotting scripts for the EV charging study.
- `microgrid_ems/train.py` is a separate script I wrote to train a PPO agent in the GridAges IEEE 13-node microgrid environment.

## Recreating Figures 4–7

The plotting scripts use saved simulation results. Keep both results folders inside `smart_ev_charging/` so the scripts can find the CSV files.

| Figure | Plotting script | Results folder | Required CSV files |
| --- | --- | --- | --- |
| 4. Daily peak grid demand | `plot_grid_import.py` | `results_selected_methods/` | `daily_selected_method_reduction_vs_uncontrolled.csv` |
| 5. Charging behavior and state of charge at departure | `plot_ev_soc.py` | `results_selected_methods/` | `uncontrolled_step_metrics.csv`, `lowest_price_step_metrics.csv`, `dreamerv3_step_metrics.csv`, `perfect_foresight_step_metrics.csv`, `drl_daily_departure_soc_statistics.csv` |
| 6. Peak reduction and charging-target success by participation level | `plot_participation_hypothesis.py` | `results_smart_participation/` | `participation_paper_summary.csv` |
| 7. Daily charging and grid-import profiles by participation level | `plot_participation_mechanism.py` | `results_smart_participation/` | `participation_step_metrics.csv` |

From the repository root, run the following commands:

    cd smart_ev_charging
    python3 -m pip install numpy pandas matplotlib
    python3 plot_grid_import.py
    python3 plot_ev_soc.py
    python3 plot_participation_hypothesis.py
    python3 plot_participation_mechanism.py
