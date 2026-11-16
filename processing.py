import pandas as pd
from data_loader import load_wesad_sensor


def build_subject_dataframe(subject_dir):
    """Incarcarea, prelucrarea, si extragerea datelor pe subiect"""

    # 1. incarcarea senzorilor
    acc_df = load_wesad_sensor(f'{subject_dir}/ACC.csv', ['ACC_X', 'ACC_Y', 'ACC_Z'])
    bvp_df = load_wesad_sensor(f'{subject_dir}/BVP.csv', ['BVP'])
    eda_df = load_wesad_sensor(f'{subject_dir}/EDA.csv', ['EDA'])
    temp_df = load_wesad_sensor(f'{subject_dir}/TEMP.csv', ['TEMP'])
    hr_df = load_wesad_sensor(f'{subject_dir}/HR.csv', ['HR'])

    # 2. setam totul la 4Hz (in intervale de 250ms)
    acc_4hz = acc_df.resample('250ms').mean()
    bvp_4hz = bvp_df.resample('250ms').mean()
    eda_4hz = eda_df.resample('250ms').mean()
    temp_4hz = temp_df.resample('250ms').mean()
    hr_4hz = hr_df.resample('250ms').ffill()

    # 3. combinam totul intr-un dataframe
    master_df = pd.concat([acc_4hz, bvp_4hz, eda_4hz, temp_4hz, hr_4hz], axis=1)
    master_df = master_df.dropna()

    # extragerea caracteristicilor
    master_df['ACC_Variance'] = master_df[['ACC_X', 'ACC_Y', 'ACC_Z']].var(axis=1).rolling(window=4).mean()

    # stergere Nan
    master_df = master_df.dropna()

    return master_df