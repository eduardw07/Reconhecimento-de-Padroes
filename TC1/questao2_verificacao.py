
from time import perf_counter

import numpy as np

from dados import ATRIBUTOS, CLASSES, carregar_dados
from classificadores import (
    VizinhoMaisProximo,
    DistanciaMinimaCentroide,
    MaximaCorrelacao
)


def dividir_estratificado(y, proporcao_treino, semente):
    rng = np.random.default_rng(semente)
    treino = []
    teste = []

    for classe in CLASSES:
        indices = np.flatnonzero(y == classe)
        indices = rng.permutation(indices)
        quantidade_treino = int(round(len(indices) * proporcao_treino))

        treino.extend(indices[:quantidade_treino])
        teste.extend(indices[quantidade_treino:])

    return rng.permutation(treino), rng.permutation(teste)


def main():
    dados = carregar_dados()
    X = dados[list(ATRIBUTOS)].to_numpy(dtype=float)
    y = dados["classe"].to_numpy()

    indices_treino, indices_teste = dividir_estratificado(
        y, 0.8, 20261221
    )

    X_treino = X[indices_treino]
    X_teste = X[indices_teste]
    y_treino = y[indices_treino]
    y_teste = y[indices_teste]

    medias = X_treino.mean(axis=0)
    desvios = X_treino.std(axis=0)
    desvios = np.where(desvios > 0, desvios, 1.0)

    X_treino = (X_treino - medias) / desvios
    X_teste = (X_teste - medias) / desvios

    modelos = [
        (f"1-NN Minkowski m={m:g}", VizinhoMaisProximo(m))
        for m in (0.5, 2 / 3, 1, 1.5, 2, 2.5)
    ]

    modelos.extend([
        ("DMC média", DistanciaMinimaCentroide()),
        ("DMC robusto (mediana)", DistanciaMinimaCentroide(robusto=True)),
        ("Máxima correlação", MaximaCorrelacao())
    ])

    print(f"Treinamento: {len(indices_treino)} instâncias")
    print(f"Teste: {len(indices_teste)} instâncias")
    print()

    for nome, modelo in modelos:
        inicio = perf_counter()
        modelo.ajustar(X_treino, y_treino)
        tempo_treino = perf_counter() - inicio

        inicio = perf_counter()
        previstos = modelo.prever(X_teste)
        tempo_teste = perf_counter() - inicio

        acuracia = np.mean(previstos == y_teste)

        print(
            f"{nome:27s} | "
            f"acurácia: {acuracia * 100:6.2f}% | "
            f"treino: {tempo_treino:.6f}s | "
            f"teste: {tempo_teste:.6f}s"
        )


if __name__ == "__main__":
    main()
