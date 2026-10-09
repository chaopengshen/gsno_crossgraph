# Experimental protocols

## River

SepGFNO uses shared temporal weights across graphs. The sequential solver and node-identity model are ablations; GraphSAGE+GRU is the learned spatial/recurrent baseline. Targets are Monte Carlo routing simulations. Full-basin operational cascade evaluation injects reference flows at trunk boundaries; this condition is part of the protocol.

## PDE

**Four-geometry experiments** use the implementations in `scripts/pde/four_geometry/` and the corresponding checkpoint directory. **Expanded scaling** uses `scripts/pde/expanded/`, including a global channel. Pair each evaluator with its protocol's checkpoints.

| Setting | Seeded SepFNO | SepTransolver scaling |
|---|---|---|
| Training pool sizes | 5, 6, 7, 9, 12 | 4, 6, 7, 9, 15 |
| Seeds | 101, 202, 303 | One run per pool |
| Epochs | 100 | 200 |
| Hidden width/layers | 96 / 4 | 128 / 5; 15g uses 6 layers |
| Input/output window | 20 / 20 | 20 / 20 |
| Position features | Disabled | Disabled |
| Spatial operator | Chebyshev order 6, two spatial iterations | Physics-Attention |
| Augmentation | Rotation, boundary dropout 0.3, omega scale 0.2, noise 0.05 | No augmentation in supplied scaling recipe |

Both evaluate on five unseen geometries: car, cup, spiral, pistol and saw. SepFNO's seed variation is distinct from variation across targets. The cosine learning-rate schedule depends on total epochs; later or differently resumed checkpoints do not implement the same schedule. The fifteen-geometry pool contains all named inputs, assembled from component datasets. 

The SepFNO composition controls hold eleven training geometries: A adds `star_shape_7_heads`, B adds `sinusoidal_channel` to a shared ten-geometry base. SepTransolver composition controls add hourglass, sinusoidal channel or star to four base geometries. These are separate from the matched 100-epoch seed curve.

## Cylinder flow

Converted fields represent normalized velocity, evaluated after denormalization in m/s. Preserve task IDs, normalization statistics and the input/prediction window when comparing models. The single-window evaluator uses a 20-step input and predicts the next 20 steps starting at frame 20; longer rollout evaluators use a different protocol.
The available native inputs contain 418 standard and 366 stretched tasks, with missing IDs. 

## Traffic

Traffic transfers from METR-LA to PEMS-BAY with shared temporal weights. 

