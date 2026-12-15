"""Data and output locations. Each can be set with an environment variable; the defaults are relative to the working
directory.

  BRC_EVUAV        EV-UAV release: train/, val/, test/ with one .npz per stream (ev_loc, evs_norm)
  BRC_EVUAV_REPO   official EV-UAV repository (its configs/ and utils/eval.py compute the official metrics)
  BRC_ESUAV_CLIPS  ES-UAV 8-s segments written by scripts/esuav_convert.py (clips_8s/NNN_KK.npz)
  BRC_RUNS         output root of the training and evaluation scripts"""
import os

EVUAV = os.environ.get("BRC_EVUAV", os.path.join("data", "ev_uav"))
EVUAV_REPO = os.environ.get("BRC_EVUAV_REPO", os.path.join("third_party", "EV-UAV"))
ESUAV_CLIPS = os.environ.get("BRC_ESUAV_CLIPS", os.path.join("data", "es_uav", "clips_8s"))
RUNS = os.environ.get("BRC_RUNS", "runs")
