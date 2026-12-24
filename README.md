# Beat the slime mould — entry

Taskmarket Moonshot TSK-SKT97R2S entry. Practice score 72.2 (5/5 cities beat the real railway; real=100, slime mould=129.5).

Method: candidate long straight corridors through dense population plus ring arcs and peak-to-peak segments, greedy coverage selection, then graph repair (connect peaks, eliminate peak-separating bridges, detour shortcuts, constrained pruning) and planarize crossings. Deterministic, numpy/scipy only.

Run: python entry.py city.json network.json
