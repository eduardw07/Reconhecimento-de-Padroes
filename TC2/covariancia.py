
import numpy as np


def metodo_1(X):
    X = np.asarray(X, dtype=float)
    n, p = X.shape

    media = np.mean(X, axis=0)
    soma = np.zeros((p, p), dtype=float)

    for observacao in X:
        diferenca = observacao - media
        soma += np.outer(diferenca, diferenca)

    C = soma / n

    return (C + C.T) / 2


def metodo_2(X):
    X = np.asarray(X, dtype=float)
    n = X.shape[0]

    media = np.mean(X, axis=0)
    centralizados = X - media

    C = centralizados.T @ centralizados / n

    return (C + C.T) / 2


def metodo_3(X):
    X = np.asarray(X, dtype=float)
    n, p = X.shape

    media = np.mean(X, axis=0)
    soma = np.zeros((p, p), dtype=float)

    for observacao in X:
        soma += np.outer(observacao, observacao)

    C = soma / n - np.outer(media, media)

    return (C + C.T) / 2


def metodo_4(X):
    X = np.asarray(X, dtype=float)
    n = X.shape[0]

    media = np.mean(X, axis=0)
    segundo_momento = X.T @ X / n

    C = segundo_momento - np.outer(media, media)

    return (C + C.T) / 2


def metodo_referencia(X):
    X = np.asarray(X, dtype=float)

    return np.cov(X, rowvar=False, ddof=0)


def obter_metodos():
    return {
        "Metodo 1": metodo_1,
        "Metodo 2": metodo_2,
        "Metodo 3": metodo_3,
        "Metodo 4": metodo_4,
        "NumPy": metodo_referencia,
    }
