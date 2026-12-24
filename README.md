# Beat the slime mould — entry

Practice score: 72.2
Recipe: candidate long straight corridors through dense population plus ring arcs and peak-to-peak segments are greedily selected for coverage, then the graph is repaired (connect peaks, eliminate peak-separating bridges, detour shortcuts, constrained pruning) and crossings are planarized. Targets adapt to population density; deterministic, numpy/scipy only.
Biggest saving: swap local search replacing corridor segments under coverage/detour/cut constraints (77.6 -> 72.2).
Likely failure: a final city with very different density or peak layout (e.g. polycentric sprawl) where adaptive targets misjudge the coverage/detour trade-off and one test misses by a hair.

Run: python entry.py city.json network.json
