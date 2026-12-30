
from pathlib import Path

import numpy as np
import pandas as pd


RAIZ = Path(__file__).resolve().parent
CAMINHO_DADOS = RAIZ / "data" / "sensor_readings_24.data"

ATRIBUTOS = tuple(f"US{i}" for i in range(1, 25))

CLASSES = (
    "Move-Forward",
    "Slight-Right-Turn",
    "Sharp-Right-Turn",
    "Slight-Left-Turn",
)


def carregar_dados(caminho=CAMINHO_DADOS):
    dados = pd.read_csv(
        caminho,
        header=None,
        names=[*ATRIBUTOS, "classe"]
    )

    if dados.shape != (5456, 25):
        raise ValueError(f"Dimensões inesperadas: {dados.shape}")

    if dados.isna().any().any():
        raise ValueError("O dataset contém valores ausentes")

    dados[list(ATRIBUTOS)] = dados[list(ATRIBUTOS)].apply(
        pd.to_numeric,
        errors="raise"
    )

    X = dados[list(ATRIBUTOS)].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError("O dataset contém valores numéricos inválidos")

    if set(dados["classe"]) != set(CLASSES):
        raise ValueError("O dataset contém classes inesperadas ou ausentes")

    return dados


def main():
    dados = carregar_dados()

    X = dados[list(ATRIBUTOS)].to_numpy(dtype=float)
    y = dados["classe"].to_numpy()

    print("TC2 - VALIDAÇÃO DO DATASET\n")

    print(f"Instâncias: {len(dados)}")
    print(f"Atributos: {X.shape[1]}")
    print(f"Classes: {len(np.unique(y))}")
    print(f"Dimensão da matriz X: {X.shape}")
    print(f"Dimensão da matriz de covariância: {X.shape[1]} x {X.shape[1]}")
    print(f"Valores ausentes: {int(dados.isna().sum().sum())}")
    print(f"Valores não finitos: {int((~np.isfinite(X)).sum())}")
    print(f"Linhas repetidas: {int(dados.duplicated().sum())}")
    print(f"Atributos constantes: {int(np.sum(np.var(X, axis=0) == 0))}")

    print("\nDistribuição das classes:\n")

    contagens = dados["classe"].value_counts().reindex(CLASSES)

    for classe in CLASSES:
        quantidade = int(contagens[classe])
        percentual = 100 * quantidade / len(dados)

        print(f"{classe}: {quantidade} ({percentual:.2f}%)")

    print("\nIntervalo dos valores dos sensores:")
    print(f"Mínimo: {X.min():.6f}")
    print(f"Máximo: {X.max():.6f}")

    print("\nValidação concluída com sucesso.")


if __name__ == "__main__":
    main()
