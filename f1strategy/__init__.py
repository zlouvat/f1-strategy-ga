"""
f1strategy -- evolve Formula 1 race strategies with a genetic algorithm.

Sub-packages, one per concern:

    core/       the optimisation problem and its solver
                strategy.py (genotype + repair), simulator.py (fitness),
                genetic_algorithm.py (the GA), search.py (brute-force check)
    realdata/   real races: f1_data.py (FastF1 / OpenF1 loading),
                calibration.py (tyre model fitted to the real laps),
                field.py (the real field as rivals, overtaking calibration)
    reporting/  output: formatting.py (text helpers), real_race_report.py
                (console report + plot), visualize.py (HTML race report)

config.py holds every parameter; paths.py says where output and cache go.
The two entry points are run_real_race.py and run_synthetic.py in the
project folder.
"""
