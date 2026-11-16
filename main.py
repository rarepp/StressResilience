import pandas as pd
from processing import build_subject_dataframe
from plot import plot_grafic


def main():
    # optiunile afisate in consola
    pd.set_option('display.max_columns', None)

    # path-ul subiectului
    cale_subiect = 'WESAD/S17/S17_E4_Data'

    print(f"Se proceseaza datele subiectului : {cale_subiect}...")
    master_df = build_subject_dataframe(cale_subiect)

    print("\nPrevizualizare Dataframe:")
    print(master_df.head())

    print("\nSe generează graficul...")
    plot_grafic(master_df)


if __name__ == "__main__":
    main()