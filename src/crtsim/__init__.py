"""crtsim: a non-stationary customs risk targeting simulator.

Layers (see the simulator specification, section 3):
    world       ground truth: declarations, fraud, outcomes
    env         what customs sees: profiles, weekly budget, decision loop
    agents      targeting policies (talk to the rest only through `interfaces`)
    evaluation  oracle, regret and other metrics (reads the ground truth)
    audit       decision log (v0); rule extraction and fidelity (v4)
    experiments runner and sweeps; viz builds figures from saved results only
"""

__version__ = "1.0.0"
