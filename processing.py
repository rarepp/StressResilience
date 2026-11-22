from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from data_loader import load_wesad_sensor


def load_wesad_labels(subject_folder, start_time):
  """Extragere adevar (samplat la 700 Hz) din SX.pkl si schimbam la 4 Hz."""
  subject_id = Path(subject_folder).name
  pkl_path = Path(subject_folder) / f"{subject_id}.pkl"

  with open(pkl_path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

  raw_labels = data["label"]  # 700 Hz
  time_deltas = pd.to_timedelta(np.arange(len(raw_labels)) / 700.0, unit="s")
  label_series = pd.Series(
      raw_labels, index=start_time + time_deltas, name="label"
  )

  # Resample la 4 Hz (250ms)
  return label_series.resample("250ms").first()


def build_subject_dataframe(subject_folder):
  """Incarcarea, prelucrarea, si extragerea datelor pe subiect (e.g. 'WESAD/S17')."""
  subject_path = Path(subject_folder)
  subject_id = subject_path.name
  e4_dir = subject_path / f"{subject_id}_E4_Data"

  # 1. incarcarea senzorilor
  acc_df = load_wesad_sensor(f"{e4_dir}/ACC.csv", ["ACC_X", "ACC_Y", "ACC_Z"])
  bvp_df = load_wesad_sensor(f"{e4_dir}/BVP.csv", ["BVP"])
  eda_df = load_wesad_sensor(f"{e4_dir}/EDA.csv", ["EDA"])
  temp_df = load_wesad_sensor(f"{e4_dir}/TEMP.csv", ["TEMP"])
  hr_df = load_wesad_sensor(f"{e4_dir}/HR.csv", ["HR"])

  # 2. setam totul la 4Hz (in intervale de 250ms)
  acc_4hz = acc_df.resample("250ms").mean()
  bvp_4hz = bvp_df.resample("250ms").mean()
  eda_4hz = eda_df.resample("250ms").mean()
  temp_4hz = temp_df.resample("250ms").mean()
  hr_4hz = hr_df.resample("250ms").ffill()

  # 3. incarcam etichetele din .pkl folosind timestamp-ul de start al senzorilor
  start_time = eda_4hz.index[0]
  labels_4hz = load_wesad_labels(subject_path, start_time)

  # 4. combinam totul intr-un dataframe
  master_df = pd.concat(
      [acc_4hz, bvp_4hz, eda_4hz, temp_4hz, hr_4hz, labels_4hz], axis=1
  )
  master_df = master_df.dropna()

  # pastram doar starile relevante: 1=Baseline, 2=Stress, 3=Amusement, 4=Meditation
  master_df = master_df[master_df["label"].isin([1, 2, 3, 4])]

  # extragerea caracteristicilor pe semnal
  master_df["ACC_Variance"] = (
      master_df[["ACC_X", "ACC_Y", "ACC_Z"]].var(axis=1).rolling(window=4).mean()
  )
  master_df = master_df.dropna()

  return master_df


def extract_window_features(
    master_df, subject_id, window_sec=30, step_sec=15, fs=4
):
  """Segmenteaza semnalul in ferestre glisante si extrage statistici pentru ML."""
  window_size = window_sec * fs
  step_size = step_sec * fs
  feature_cols = [c for c in master_df.columns if c != "label"]

  rows = []
  for start in range(0, len(master_df) - window_size + 1, step_size):
    window = master_df.iloc[start : start + window_size]

    # Ignoram ferestrele in care eticheta se schimba la mijloc (tranzitii)
    if window["label"].nunique() != 1:
      continue

    row = {
        "subject_id": subject_id,
        "label": int(window["label"].iloc[0]),
    }

    for col in feature_cols:
      series = window[col]
      row[f"{col}_mean"] = series.mean()
      row[f"{col}_std"] = series.std()
      row[f"{col}_min"] = series.min()
      row[f"{col}_max"] = series.max()

    rows.append(row)

  return pd.DataFrame(rows)