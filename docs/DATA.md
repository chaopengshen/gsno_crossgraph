# Data bundle

The data bundle is distributed separately as `deliver_data/`. Set `CROSSGRAPH_DATA_ROOT` to the location of your downloaded copy; the default is `deliver_data/` inside the repository root. The code repository contains no raw datasets or result files.

## Contents

| Directory | Purpose |
|---|---|
| `river/data_folder/` | Yangtze reach attributes, forcing, routing parameters and sparse connectivity |
| `river/data/` | Yangtze D50 partitions, connectivity edges, reach IDs and map metrics |
| `river/missi_data/` | Mississippi attributes, forcing, partitions, targets and map metrics |
| `river/Q_reproduced_icds.npy` | Yangtze Monte Carlo routing target |
| `river/q_prime_20100101_20101230.pt` | Mississippi evaluation forcing |
| `pde/NSE_data_qp/` | Four training geometries and notch target |
| `pde/NSE_data_10geo_clean/` | Ten-geometry evaluation/training pool |
| `pde/NSE_data_qp_all/` | Expanded pool used by the six/seven-geometry SepTransolver recipes |
| `pde/NSE_data_15g/` | Fifteen training geometries plus notch |
| `pde/NSE_data_newgeom5/` | Five held-out geometries: car, cup, spiral, pistol and saw |
| `pde/meshes/` | NSE geometry inputs |
| `pde/Schmocker_std_global/`, `pde/Schmocker_str_global/` | Standard/stretched cylinder tensors and normalization statistics |
| `schmocker/native/`, `schmocker/meshes/` | Native cylinder task arrays, meshes and simulation parameters for conversion/verification |
| `traffic/METR-LA/`, `traffic/pems-bay/`, `traffic/sensor_graph/` | Split NPZs, PEMS-BAY NPZ and adjacency pickles |
| `maps/flowline/` | Basin-filtered river geometry for maps |

Citation MAT files are supplied separately through `--data-dir`; they are not in this bundle.

## Checkpoints and reference outputs

| Directory | Compatible entry |
|---|---|
| `artifacts/river/` | River SepGFNO and GraphSAGE+GRU evaluators |
| `artifacts/river/reported/` | River diagnostics and timing figures |
| `artifacts/pde/four_geometry/` | Four-geometry held-out evaluator and prediction plots |
| `artifacts/pde/seeded/` | Fifteen SepFNO checkpoints, named `<pool>g_s<seed>.pt`, epoch 100 |
| `artifacts/pde/transolver_scaling/` | Cross-geometry SepTransolver checkpoints, named `<pool>g.pt`, epoch 200 |
| `artifacts/pde/composition/` | SepFNO A/B and SepTransolver five-geometry composition controls |
| `artifacts/pde/reported/` | Corresponding raw evaluations and four-geometry metric table |
| `artifacts/pde/scaling/` | Reported scaling CSVs for rendering the final comparison |
| `artifacts/schmocker/` | Cylinder SepFNO, SepTransolver and external native MGN reference checkpoints/results |
| `artifacts/figures/` | Reference verification, gallery and boundary panels |
| `results/` | Newly generated outputs; created by experiment commands |

Reference results are measured or reported outputs, not raw training inputs. Scaling CSVs retain their reported precision; the raw SepFNO JSON supports recomputing seed statistics.

