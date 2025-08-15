from scipy.stats import gaussian_kde
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from torchmetrics import ConfusionMatrix
import torch

def calculate_accuracy(y_hat: torch.Tensor, y: torch.Tensor):
    results = {}
    for step in range(1, 10):
        d = 0.1 * step
        preds = (y_hat > d).long()
        correct = (preds == y).sum().item()
        total = y.size(0)
        acc = correct / total
        results[f'acc_{d:.1f}'] = acc
    return results

def get_threshold_candidates(df: pl.DataFrame):
    """
    Receives a dataframe with the columns label and distance, estimates the distribution function and gets the intersection x value   
    """

    # Extraer las distancias para label == 1
    df_1_full = df.filter(pl.col("label") == 1)

    # Calcular la media y desviación estándar
    stats = df_1_full.select([
        pl.col("distance").mean().alias("mean"),
        pl.col("distance").std().alias("std")
    ]).to_dict(as_series=False)

    mean_1 = stats["mean"][0]
    std_1 = stats["std"][0]

    threshold_dict = {
        "2_sigma_threshold": mean_1 - 2 * std_1,
        "1.5_sigma_threshold": mean_1 - 1.5 * std_1,
        "3_sigma_threshold": mean_1 - 3 * std_1,
    }

    return threshold_dict

def plot_confussion_matrix(preds, targets, title:str, etiquetas, path, cmap="Blues"):

    confmat = ConfusionMatrix(task="binary", num_classes=2)
    matrix = confmat(preds, targets).cpu().numpy()

    with plt.style.context(style="bmh"):
        fig, ax = plt.subplots(figsize=(6, 5))

        # Mostrar la matrix como una imagen con color
        cax = ax.matshow(matrix, cmap=cmap)

        # Agregar barra de colores
        plt.colorbar(cax)

        # Etiquetas de los ejes
        if etiquetas is None:
            etiquetas = [f"Clase {i}" for i in range(len(matrix))]

        ax.set_xticks(np.arange(len(etiquetas)))
        ax.set_yticks(np.arange(len(etiquetas)))
        ax.set_xticklabels(etiquetas)
        ax.set_yticklabels(etiquetas)

        # Rotar etiquetas del eje X
        plt.xticks(rotation=45)

        # Mostrar los valores en cada celda
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black", fontsize=12)

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Real")
        ax.set_title(title)
        plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def plot_histogram_with_thresholds(df: pl.DataFrame, thresholds: dict, path, dataset_name):
    """
    Plotea la distribución de las distancias para cada clase (label=0 y label=1).
    Intenta usar KDE, y si falla, usa histogramas.
    """
    distances_0 = df.filter(pl.col("label") == 0)["distance"].to_numpy()
    distances_1 = df.filter(pl.col("label") == 1)["distance"].to_numpy()

    _, ax = plt.subplots(figsize=(8, 5))

    x_min = df["distance"].min()
    x_max = df["distance"].max()
    _ = np.linspace(x_min, x_max, 1000)

    all_data = np.concatenate([distances_0, distances_1])
    min_val = np.min(all_data)
    max_val = np.max(all_data)
    n_bins = 15
    bins = np.linspace(min_val, max_val, n_bins + 1)

    # Conteo manual para cada clase usando np.histogram
    counts0, _ = np.histogram(distances_0, bins=bins)
    counts1, _ = np.histogram(distances_1, bins=bins)

    # Centro de cada bin
    bin_centers = (bins[:-1] + bins[1:]) / 2
    width = bins[1] - bins[0]

    # Graficar con plt.bar (uno al lado del otro)
    ax.bar(bin_centers - width/4, counts0, width=width/2, label='Label 1', color='blue')
    ax.bar(bin_centers + width/4, counts1, width=width/2, label='Label 2', color='orange')

    threshold_colors = {
        "1.5_sigma_threshold": "purple",
        "2_sigma_threshold": "green",
        "3_sigma_threshold": "red"
    }
    # Thresholds
    for name, value in thresholds.items():
        color = threshold_colors.get(name, "black")
        ax.axvline(x=value, linestyle='--', alpha=0.7, label=name, color=color)

    ax.set_title(f"Histogram for evaluation in dataset {dataset_name}")
    ax.set_xlabel("Distance")
    ax.set_ylabel("Counts (aprox.)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(path)
