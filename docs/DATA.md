# Data: what to download and where to put it

Nothing under `data/` is committed. Each teammate downloads the files by hand.

## PEMS-BAY (the study dataset)
- Get `pems-bay.h5` from the DCRNN repo README (https://github.com/liyaguang/DCRNN),
  "Data Preparation" section (Google Drive / Baidu link). Only this one file is needed.
- Save it as `data/raw/pems-bay.h5`.
- Contents: 325 Bay Area sensors, average speed (mph), 5-min, Jan 1 - Jun 30 2017.
  Zeros mean "missing"; the loader turns them into NaN.
- Window in `configs/base.yaml`: Mon 2017-02-27 to Sun 2017-04-09 (6 weeks, no US holiday).

## PeMS today: not usable for this study (checked 2026-11-21)
PeMS is being upgraded. https://pems.dot.ca.gov now offers a public feed with only the last
~35 minutes of 5-minute files per district, and no login or history. If Caltrans restores
historical daily files, put them in `data/raw/pems/` and set `source: pems` and `start:`.
Do not script repeated downloads of the feed.

Then run `python scripts/prepare_data.py --config configs/base.yaml`.
It writes `data/processed/`: `qc.csv`, `stations/*.parquet`, `calibration.parquet`,
`{validation,test}_seed*.parquet` and `labels_*_seed*.csv`.

## Data use and protection (everyone must follow)
- **Own account each.** Every teammate registers their own PeMS account. Never share a
  login, and never put usernames, passwords or tokens in the repo (`.env` is not committed).
- **No raw or processed data in git.** `/data/` and `/runs/` are git-ignored; the repo is
  public, so share data only privately within the team (e.g. a shared drive), not on GitHub.
- **Download by hand, at low volume.** The PeMS Conditions of Use forbid using the system
  "for other than its intended purposes" and attempts to defeat its security. We do not
  script logins or bulk scraping.
- **Attribution.** The report and README cite "Caltrans Performance Measurement System
  (PeMS), https://pems.dot.ca.gov" and, for PEMS-BAY, Li et al. 2018 (DCRNN, ICLR).
- **No personal data.** PeMS loop-detector data is aggregated speed/flow per station; it
  holds no personal information. Do not join it with any data that does.
- **Results we publish** (tables, plots, metrics) are derived aggregates and fine to share.
