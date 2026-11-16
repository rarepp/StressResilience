import matplotlib.pyplot as plt

def plot_grafic(df, sample_size=2400):
    """Vizualizare monstra din date"""
    sample_plot = df.head(sample_size)

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

    # Grafic EDA
    ax1.plot(sample_plot.index, sample_plot['EDA'], color='blue')
    ax1.set_title('EDA (Activitatea Glandelor Sudoripare / Nivel de Stres)')
    ax1.set_ylabel('μS')

    # Grafic Puls (Heart Rate)
    ax2.plot(sample_plot.index, sample_plot['HR'], color='orange')
    ax2.set_title('Ritm Cardiac (Puls)')
    ax2.set_ylabel('BPM')

    # Grafic BVP
    ax3.plot(sample_plot.index, sample_plot['BVP'], color='red')
    ax3.set_title('BVP (Pulsul Volumului de Sange)')
    ax3.set_ylabel('Amplitudine')

    # Grafic Varianta Miscare
    ax4.plot(sample_plot.index, sample_plot['ACC_Variance'], color='green')
    ax4.set_title('Varianța Accelerometrului (Mișcare / Acțiune)')
    ax4.set_ylabel('Varianta')

    plt.tight_layout()
    plt.show()