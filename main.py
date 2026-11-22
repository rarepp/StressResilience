from pathlib import Path
import pandas as pd
from split import build_full_dataset, get_subject_independent_split
from train import train_and_evaluate


def main():
  pd.set_option("display.max_columns", None)
  cache_file = Path("wesad_windowed_features.csv")

  if cache_file.exists():
    print(f"Incarcare dataset procesat din {cache_file}...")
    full_df = pd.read_csv(cache_file)
  else:
    print("Se construieste dataset-ul pentru toti subiectii...")
    full_df = build_full_dataset(wesad_dir="WESAD", window_sec=30, step_sec=15)
    full_df.to_csv(cache_file, index=False)
    print(f"Dataset salvat in {cache_file} ({len(full_df)} ferestre).")

  X_train, X_test, y_train, y_test = get_subject_independent_split(
      full_df, test_size=0.20, random_state=42
  )

  model = train_and_evaluate(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
  main()