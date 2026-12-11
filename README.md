# Cross-Site IoT Device Identification

Reference code for the paper **"What Transfers in Cross-Site IoT Device Identification:
Identity, Activity, and the Limits of Packet-Header Features"**.

This repository contains the feature extractors and experiment scripts that reproduce every
number, table, and figure in the paper. The method extracts a 302-dimensional identity
feature vector per 128-packet window (38 network-header statistics + 35 behavior statistics
+ 7 time-series statistics + 222 categorical SLD/destination-port/user-agent presence),
optionally augmented with a per-device activity-level feature, and evaluates cross-site
(domain-generalization) device identification on the MonIoTr benchmark (Ren et al., IMC
2019) plus a single-site external check on the UNSW 2016 corpus (Sivanathan et al., IEEE
TMC 2019).

## Data

- **MonIoTr** (Ren et al., IMC 2019): the payload pcaps require a signed Data Sharing
  Agreement (contact moniotr@ccs.neu.edu). The scripts read the dataset from a local path
  and do **not** bundle any capture data.
- **UNSW 2016** (Sivanathan et al., IEEE TMC 2019): publicly available. `src/unsw2016.py`
  routes packets to devices by MAC and reuses the same extractor.

## Dependencies

Python 3.10+ with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Configuration

Dataset paths are read from environment variables (with `path/to/...` placeholders you
should replace, or set the variables directly):

| Variable | Dataset |
|---|---|
| `MONIOTR_ROOT` | MonIoTr `iot-data` directory (DSA required) |
| `UNSW_2016_DATA` | UNSW 2016 `Data` directory (public) |
| `UNSW_IOTRAFFIC_PCAP` | UNSW-IoTraffic 2025 `pcaps` directory |
| `UNSW_IOTRAFFIC_ZIP` | UNSW-IoTraffic 2025 zip archive |
| `CIC_IOT_BASE` | CIC IoT 2022 "CIC Device Type" folder |

Linux/macOS: `export MONIOTR_ROOT=/path/to/iot-data`
Windows: `set MONIOTR_ROOT=C:\path\to\iot-data`

## Usage

Feature caches are written to `cache/` and results to `results/` on first run:

```bash
python src/recompute_8case.py                # eight-case, mean 0.735
python src/significance.py                   # two-case 15-seed: identity 0.765/0.789
python src/source_vocab_ablation.py          # source-only-vocabulary ablation
python src/per_device_f1.py                  # per-device F1
python src/echodot_decomposition.py          # echodot US->UK collapse (302 vs 303)
python src/run_unsw2016.py                   # UNSW single-site ablation (set UNSW_2016_DATA)
```

## File structure

| Module | Purpose |
|---|---|
| `src/moniotr.py` | dataset discovery (three-level layout) and the 26 shared devices |
| `src/features/rich_header_features.py` | the 38 network-header statistics |
| `src/features/behavior_features.py` | the 35 behavior statistics |
| `src/features/rich_features.py` | the 302-dim extractor, vocabulary builder, and time-window variant |
| `src/run_moniotr_8case.py` | the GeMID-fair eight-case protocol |
| `src/recompute_8case.py` | eight-case protocol with overlapping windows (stride 64) |
| `src/run_moniotr_rich_dd.py` | the two-case protocol and ensemble |
| `src/run_moniotr_8case_time.py` | time-window sampling |
| `src/run_moniotr_8case_flow.py` | flow-level sampling |
| `src/run_packet_cnn.py` | the packet-sequence CNN |
| `src/per_device_f1.py` | per-device F1 extraction |
| `src/source_vocab_ablation.py` | the source-only-vocabulary ablation |
| `src/ja3_table.py` | the Echo-family TLS fingerprint table |
| `src/quick_checks.py` | activity-ranking rank-correlation and unbalanced-RF ablation |
| `src/significance.py` | the 15-seed paired t-test and bootstrap CI |
| `src/plot_window_curve.py` | the window-size curve figure |
| `src/plot_per_device.py` | the per-device figure |
| `src/unsw2016.py` | UNSW 2016 ingestion (MAC-to-device routing + 302-dim extractor) |
| `src/run_unsw2016.py` | UNSW 2016 single-site feature-family ablation |
| `src/echodot_decomposition.py` | echodot US->UK collapse decomposition |

Additional supporting and negative-result scripts are also included
(`run_dg.py`, `run_ssl_dg.py`, `run_dre_*.py`, `revision_*.py`, `run_*_baseline.py`,
`dataio.py`, `protocol.py`, `metrics.py`, `category_map.py`, and `src/models/`).

## Citation

If you use this code, please cite the paper.
