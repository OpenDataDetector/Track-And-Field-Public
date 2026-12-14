# ColliderML Release 1 — schema cheat-sheet

Source: [CERN/ColliderML-Release-1 on HuggingFace](https://huggingface.co/datasets/CERN/ColliderML-Release-1).

**Paper:** *ColliderML: The First Release of an OpenDataDetector High-Luminosity Physics Benchmark Dataset* (arXiv 2512.15230).

**Solenoid field:** 3 T (`bfield_tesla` default in `tracking_core.eval.dump_eval_histograms`/
`generate_report`) -- not stated in the paper as of this writing.

## Configurations

Naming: `<channel>_<pileup>` (e.g. `ttbar_pu0`, `dihiggs_pu200`).

| Channel          | Notes                                   |
|------------------|-----------------------------------------|
| `ttbar`          | Top–antitop pair production             |
| `ggf`            | Gluon-gluon-fusion Higgs                |
| `dihiggs`        | Di-Higgs                                |
| `hidden_valley`  | BSM                                     |
| `higgs_portal`   | BSM                                     |
| `pileup_only`    | Minimum-bias, no hard scatter           |
| `zee`            | Z → ee                                  |
| `zmumu`          | Z → μμ                                  |
| `zprime`         | Z′ resonance                            |

Pileup: `pu0` (no PU) or `pu200` (HL-LHC target).

## Object levels (parquet tables)

Each `colliderml.load("<channel>_<pileup>")` returns a `dict[str, polars.DataFrame]`
keyed by:

### `particles` — truth-level

| Column              | Type        | Units | Notes                          |
|---------------------|-------------|-------|--------------------------------|
| `event_id`          | uint32      |       | one per event                  |
| `particle_id`       | list<u64>   |       | variable length                |
| `pdg_id`            | list<i64>   |       | PDG code                       |
| `mass`, `energy`    | list<f32>   | GeV   |                                |
| `charge`            | list<f32>   | e     |                                |
| `px`, `py`, `pz`    | list<f32>   | GeV/c |                                |
| `vx`, `vy`, `vz`    | list<f32>   | mm    | production vertex              |
| `time`              | list<f32>   | ns    | production time                |
| `perigee_d0`, `perigee_z0` | list<f32> | mm |                             |
| `num_tracker_hits`, `num_calo_hits` | list<u16> | | per-particle hit counts |
| `primary`           | list<bool>  |       |                                |
| `vertex_primary`    | list<u16>   |       | vertex index; 1 = hard scatter |
| `parent_id`         | list<i64>   |       | −1 if none                     |

### `tracker_hits` — detector-level

| Column          | Type        | Units | Notes                   |
|-----------------|-------------|-------|-------------------------|
| `x, y, z`       | list<f32>   | mm    | digitised position      |
| `true_x, true_y, true_z` | list<f32> | mm | pre-digitisation    |
| `time`          | list<f32>   | ns    |                         |
| `particle_id`   | list<u64>   |       | truth particle          |
| `volume_id`     | list<u8>    |       | detector volume         |
| `layer_id`      | list<u16>   |       |                         |
| `surface_id`    | list<u32>   |       |                         |
| `detector`      | list<u8>    |       | subsystem code          |

### `calo_hits` — calorimeter cells

| Column                  | Type              | Units | Notes                   |
|-------------------------|-------------------|-------|-------------------------|
| `x, y, z`               | list<f32>         | mm    | cell centre             |
| `total_energy`          | list<f32>         | GeV   |                         |
| `detector`              | list<u8>          |       |                         |
| `contrib_particle_ids`  | list<list<u64>>   |       | nested                  |
| `contrib_energies`      | list<list<f32>>   | GeV   | nested                  |
| `contrib_times`         | list<list<f32>>   | ns    | nested                  |

### `tracks` — reconstructed

| Column                  | Type        | Units      | Notes                   |
|-------------------------|-------------|------------|-------------------------|
| `track_id`              | list<u16>   |            |                         |
| `majority_particle_id`  | list<u64>   |            | most-hits truth particle|
| `d0, z0`                | list<f32>   | mm         | perigee                 |
| `phi, theta`            | list<f32>   | rad        |                         |
| `qop`                   | list<f32>   | e/GeV      | charge/momentum         |
| `hit_ids`               | list<list<u32>> |       | nested tracker hit ids  |

Derived (see `tracking_core.physics`):
- `pt = |1/qop| * sin(theta)` (GeV)
- `eta = -log(tan(theta/2))`
- `p = |1/qop|` (GeV)

## Synthesised pileup levels

ColliderML ships only `pu0` and `pu200`. The intermediate levels of this study
(PU5, PU10, PU20, PU50) are derived from full-pileup (PU200) `ttbar` events,
read from the local simulation parquet named by `SOURCE` in
`mltr-stage-raw` (pilot.data.raw_fixture): each PU-k event keeps the hard scatter plus k
pileup primary vertices from one PU200 event, with every descendant particle
and detector hit of those vertices. The
selection is `colliderml.physics.subsample_pileup` with
`target_vertices = k + 1` (primary vertex 1 is the hard scatter), wrapped by
`vertex_subset.select_collision_particles` in
`packages/ml_tracking/src/ml_tracking/experiments/colliderml/vertex_subset.py`,
which also checks that decay ancestry never crosses primary-vertex labels.
`mltr-prepare-shards` (pilot.data.vertex_shards) writes the derived raw shards, one source
event at a time; `mltr-prepare-ladder` (pilot.data.pileup_ladder) drives it for a whole level.

Module-map graphs are not rebuilt at the lower occupancy. The PU-k graph is the
induced subgraph of the PU200 candidate graph on the kept hits
(`vertex_subset.subset_graph`): candidate and truth edges survive only when
both endpoints are kept, and are remapped to the derived hit ids, with the
originals in `source_hit_id`. Consequences: any truth edge the PU200 module
map missed stays missing, so graph efficiency at PU-k is at most the PU200
value on those particles; fake edges among kept hits also stay, so graph
purity at PU-k is that of the PU200 graph restricted to the kept hits, not the
purity a module map built at PU-k occupancy would give. Treat the derived
levels as a controlled occupancy ladder, not as a stand-in for a PU-k module
map. Primary-vertex and decay labels never enter inference features.

## License

CC-BY-4.0. Please cite the dataset when publishing.
