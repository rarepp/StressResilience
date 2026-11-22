from pathlib import Path
import pandas as pd
from processing import build_subject_dataframe, extract_window_features
from sklearn.model_selection import GroupShuffleSplit


def build_full_dataset(wesad_dir="WESAD", window_sec=30, step_sec=15):
  """Incarca si proceseaza toti subiectii din folderul WESAD."""
  wesad_path = Path(wesad_dir)
  subject_dirs = sorted(
      [d for d in wesad_path.iterdir() if d.is_dir() and d.name.startswith("S")]
  )

  all_subjects = []
  for sub_dir in subject_dirs:
    print(f"Procesare {sub_dir.name}...")
    master_df = build_subject_dataframe(sub_dir)
    windowed_df = extract_window_features(
        master_df,
        subject_id=sub_dir.name,
        window_sec=window_sec,
        step_sec=step_sec,
    )
    all_subjects.append(windowed_df)

  full_df = pd.concat(all_subjects, ignore_index=True)
  return full_df


def get_subject_independent_split(full_df, test_size=0.20, random_state=42):
  """Imparte datele 80/20 la nivel de subiect (fara data leakage)."""
  X = full_df.drop(columns=["label", "subject_id"])
  y = full_df["label"]
  groups = full_df["subject_id"]

  gss = GroupShuffleSplit(
      n_splits=1, test_size=test_size, random_state=random_state
  )
  train_idx, test_idx = next(gss.split(X, y, groups))

  train_subjects = sorted(groups.iloc[train_idx].unique())
  test_subjects = sorted(groups.iloc[test_idx].unique())
  print(f"\nSubiecti Train ({len(train_subjects)}): {train_subjects}")
  print(f"Subiecti Test  ({len(test_subjects)}): {test_subjects}")

  X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
  y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

  return X_train, X_test, y_train, y_test