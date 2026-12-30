
from pathlib import Path

import numpy as np
import pandas as pd


ATRIBUTOS = ("SD_front", "SD_left", "SD_right", "SD_back")

CLASSES = (
    "Move-Forward",
    "Slight-Right-Turn",
    "Sharp-Right-Turn",
    "Slight-Left-Turn",
)

CAMINHO_DADOS = Path(__file__).resolve().parent / "data" / "sensor_readings_4.data"


def carregar_dados(caminho=CAMINHO_DADOS):
    dados = pd.read_csv(caminho, header=None, names=[*ATRIBUTOS, "classe"])

    if dados.shape != (5456, 5):
        raise ValueError(f"Dimensões inesperadas: {dados.shape}")

    if dados.isna().any().any():
        raise ValueError("O dataset contém valores ausentes")

    dados[list(ATRIBUTOS)] = dados[list(ATRIBUTOS)].apply(pd.to_numeric, errors="raise")

    if not np.isfinite(dados[list(ATRIBUTOS)].to_numpy(dtype=float)).all():
        raise ValueError("O dataset contém valores numéricos inválidos")

    if set(dados["classe"]) != set(CLASSES):
        raise ValueError("O dataset contém classes inesperadas ou ausentes")

    return dados


if __name__ == "__main__":
    dados = carregar_dados()

    contagens = dados["classe"].value_counts().reindex(CLASSES)
    porcentagens = 100 * contagens / len(dados)

    print(f"Amostras: {len(dados)}")
    print(f"Atributos: {len(ATRIBUTOS)}")
    print(f"Classes: {len(CLASSES)}")
    print(f"Valores ausentes: {int(dados.isna().sum().sum())}")
    print(f"Linhas repetidas: {int(dados.duplicated().sum())}")

    print("\nDistribuição das classes:")

    for classe in CLASSES:
        print(f"{classe}: {contagens[classe]} ({porcentagens[classe]:.2f}%)")
