import pandas as pd

def load_wesad_sensor(file_path, column_names):
    """Extragere metadata, returnare dataframe cu datetime indexe."""

    # citirea primelor randuri, timpul la care incepe si frecventa
    metadata = pd.read_csv(file_path, header=None, nrows=2)
    start_timestamp = metadata.iloc[0, 0]
    sample_rate = metadata.iloc[1, 0]

    # data efectiva
    df = pd.read_csv(file_path, skiprows=2, names=column_names)

    # calcularea timpului
    time_deltas = pd.to_timedelta(df.index / sample_rate, unit='s')
    df.index = pd.to_datetime(start_timestamp, unit='s') + time_deltas

    return df