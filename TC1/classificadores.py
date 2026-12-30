
import numpy as np


class VizinhoMaisProximo:
    def __init__(self, m, tamanho_lote=128):
        if m <= 0:
            raise ValueError("A ordem de Minkowski deve ser positiva")
        self.m = float(m)
        self.tamanho_lote = int(tamanho_lote)
        self.atributos_treino = None
        self.rotulos_treino = None

    def ajustar(self, X, y):
        self.atributos_treino = np.asarray(X, dtype=float).copy()
        self.rotulos_treino = np.asarray(y).copy()
        return self

    def prever(self, X):
        X = np.asarray(X, dtype=float)
        resultados = []

        for inicio in range(0, len(X), self.tamanho_lote):
            lote = X[inicio:inicio + self.tamanho_lote]
            distancias = np.zeros((len(lote), len(self.atributos_treino)))

            for atributo in range(X.shape[1]):
                diferencas = np.abs(
                    lote[:, atributo, None]
                    - self.atributos_treino[None, :, atributo]
                )
                distancias += diferencas ** self.m

            indices = np.argmin(distancias, axis=1)
            resultados.append(self.rotulos_treino[indices])

        return np.concatenate(resultados)


class DistanciaMinimaCentroide:
    def __init__(self, robusto=False):
        self.robusto = robusto
        self.classes = None
        self.centroides = None

    def ajustar(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes = np.unique(y)

        agregacao = np.median if self.robusto else np.mean

        self.centroides = np.vstack([
            agregacao(X[y == classe], axis=0)
            for classe in self.classes
        ])

        return self

    def prever(self, X):
        X = np.asarray(X, dtype=float)

        distancias = np.sum(
            (X[:, None, :] - self.centroides[None, :, :]) ** 2,
            axis=2
        )

        return self.classes[np.argmin(distancias, axis=1)]


class MaximaCorrelacao:
    def __init__(self):
        self.classes = None
        self.representantes = None

    def ajustar(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes = np.unique(y)

        medias = np.vstack([
            np.mean(X[y == classe], axis=0)
            for classe in self.classes
        ])

        normas = np.linalg.norm(medias, axis=1, keepdims=True)

        self.representantes = np.divide(
            medias,
            normas,
            out=np.zeros_like(medias),
            where=normas > 0
        )

        return self

    def prever(self, X):
        X = np.asarray(X, dtype=float)
        normas = np.linalg.norm(X, axis=1, keepdims=True)

        normalizados = np.divide(
            X,
            normas,
            out=np.zeros_like(X),
            where=normas > 0
        )

        similaridades = normalizados @ self.representantes.T

        return self.classes[np.argmax(similaridades, axis=1)]
