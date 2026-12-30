
import numpy as np


class VizinhoMaisProximo:
    def __init__(self):
        self.imagens_treino = None
        self.rotulos_treino = None

    def ajustar(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)

        if X.ndim != 3 or X.shape[1:] != (112, 92):
            raise ValueError("Dimensões das imagens inválidas")

        if len(X) != len(y) or len(X) == 0:
            raise ValueError("Dados de treinamento inválidos")

        self.imagens_treino = X.copy()
        self.rotulos_treino = y.copy()

        return self

    def prever_com_distancia(self, X):
        if self.imagens_treino is None:
            raise RuntimeError("O classificador não foi ajustado")

        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 3 or X.shape[1:] != (112, 92):
            raise ValueError("Dimensões das imagens inválidas")

        previsoes = np.empty(
            len(X),
            dtype=self.rotulos_treino.dtype
        )

        distancias_minimas = np.empty(len(X), dtype=float)

        for i, imagem in enumerate(X):
            diferencas = self.imagens_treino - imagem

            distancias_quadradas = np.einsum(
                "ijk,ijk->i",
                diferencas,
                diferencas
            )

            indice = int(np.argmin(distancias_quadradas))

            previsoes[i] = self.rotulos_treino[indice]
            distancias_minimas[i] = np.sqrt(
                float(distancias_quadradas[indice])
            )

        return previsoes, distancias_minimas

    def prever(self, X):
        return self.prever_com_distancia(X)[0]


class DistanciaMinimaCentroide:
    def __init__(self):
        self.classes = None
        self.centroides = None

    def ajustar(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)

        if X.ndim != 3 or X.shape[1:] != (112, 92):
            raise ValueError("Dimensões das imagens inválidas")

        if len(X) != len(y) or len(X) == 0:
            raise ValueError("Dados de treinamento inválidos")

        self.classes = np.unique(y)

        self.centroides = np.stack([
            X[y == classe].mean(axis=0)
            for classe in self.classes
        ])

        return self

    def prever_com_distancia(self, X):
        if self.centroides is None:
            raise RuntimeError("O classificador não foi ajustado")

        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 3 or X.shape[1:] != (112, 92):
            raise ValueError("Dimensões das imagens inválidas")

        previsoes = np.empty(
            len(X),
            dtype=self.classes.dtype
        )

        distancias_minimas = np.empty(len(X), dtype=float)

        for i, imagem in enumerate(X):
            diferencas = self.centroides - imagem

            distancias_quadradas = np.einsum(
                "ijk,ijk->i",
                diferencas,
                diferencas
            )

            indice = int(np.argmin(distancias_quadradas))

            previsoes[i] = self.classes[indice]
            distancias_minimas[i] = np.sqrt(
                float(distancias_quadradas[indice])
            )

        return previsoes, distancias_minimas

    def prever(self, X):
        return self.prever_com_distancia(X)[0]
