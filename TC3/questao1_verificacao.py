
from time import perf_counter

import numpy as np

from dados import carregar_dados
from classificadores import (
    VizinhoMaisProximo,
    DistanciaMinimaCentroide
)


SEMENTE = 20261222
IMAGENS_TREINAMENTO = 5


def dividir_por_individuo(y):
    gerador = np.random.default_rng(SEMENTE)

    treino = []
    teste = []

    for individuo in np.unique(y):
        indices = np.flatnonzero(y == individuo)

        if len(indices) != 10:
            raise ValueError(
                f"Quantidade inesperada de imagens: {individuo}"
            )

        sorteados = gerador.permutation(indices)

        treino.extend(
            sorteados[:IMAGENS_TREINAMENTO]
        )

        teste.extend(
            sorteados[IMAGENS_TREINAMENTO:]
        )

    return (
        gerador.permutation(treino),
        gerador.permutation(teste)
    )


def verificar_modelo(nome, modelo, X_treino, y_treino, X_teste, y_teste):
    inicio = perf_counter()
    modelo.ajustar(X_treino, y_treino)
    tempo_treino = perf_counter() - inicio

    inicio = perf_counter()
    previsoes, distancias = modelo.prever_com_distancia(X_teste)
    tempo_teste = perf_counter() - inicio

    if len(previsoes) != len(y_teste):
        raise ValueError("Quantidade de previsões incorreta")

    if not np.isin(previsoes, np.unique(y_treino)).all():
        raise ValueError("O classificador produziu classes inválidas")

    if not np.isfinite(distancias).all():
        raise ValueError("Foram encontradas distâncias inválidas")

    corretos = int(np.sum(previsoes == y_teste))
    erros = len(y_teste) - corretos
    acuracia = 100 * corretos / len(y_teste)

    acertos_por_individuo = np.array([
        np.sum(
            previsoes[y_teste == individuo] == individuo
        )
        for individuo in np.unique(y_teste)
    ])

    print(f"\nClassificador: {nome}")
    print(f"Acurácia: {acuracia:.2f}%")
    print(f"Reconhecimentos corretos: {corretos}")
    print(f"Erros de reconhecimento: {erros}")
    print(f"Tempo de treinamento: {tempo_treino:.6f} s")
    print(f"Tempo de teste: {tempo_teste:.6f} s")
    print(
        f"Indivíduos reconhecidos em todas as imagens: "
        f"{int(np.sum(acertos_por_individuo == 5))}"
    )
    print(
        f"Indivíduos com pelo menos um erro: "
        f"{int(np.sum(acertos_por_individuo < 5))}"
    )


def main():
    X, y = carregar_dados()

    indices_treino, indices_teste = dividir_por_individuo(y)

    X_treino = X[indices_treino]
    y_treino = y[indices_treino]

    X_teste = X[indices_teste]
    y_teste = y[indices_teste]

    print("TC3 - QUESTÃO 1: VERIFICAÇÃO INICIAL\n")

    print(f"Imagens de treinamento: {len(X_treino)}")
    print(f"Imagens de teste: {len(X_teste)}")
    print(f"Indivíduos: {len(np.unique(y))}")
    print(f"Dimensão das imagens: {X.shape[1:]}")
    print(f"Semente aleatória: {SEMENTE}")
    print("Condição: imagens originais, sem ruído")

    modelos = [
        ("1-NN Frobenius", VizinhoMaisProximo()),
        ("DMC imagem média", DistanciaMinimaCentroide())
    ]

    for nome, modelo in modelos:
        verificar_modelo(
            nome,
            modelo,
            X_treino,
            y_treino,
            X_teste,
            y_teste
        )

    print("\nVerificação inicial concluída.")


if __name__ == "__main__":
    main()
