
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from dados import ATRIBUTOS, CLASSES


RAIZ = Path(__file__).resolve().parent
DIRETORIO_ORIGEM = RAIZ / "resultados" / "questao3"
DIRETORIO = RAIZ / "resultados" / "questao4"

NOMES_MATRIZES = ("Global", *CLASSES)


def identificador(nome):
    return nome.lower().replace("-", "_")


def carregar_matriz(nome):
    caminho = (
        DIRETORIO_ORIGEM
        / f"covariancia_{identificador(nome)}.csv"
    )

    tabela = pd.read_csv(caminho, index_col=0)

    if (
        tuple(tabela.index) != ATRIBUTOS
        or tuple(tabela.columns) != ATRIBUTOS
    ):
        raise ValueError(f"Atributos inconsistentes: {nome}")

    matriz = tabela.to_numpy(dtype=float)

    if matriz.shape != (24, 24):
        raise ValueError(f"Dimensões inválidas: {nome}")

    if not np.isfinite(matriz).all():
        raise ValueError(f"Valores inválidos: {nome}")

    if not np.allclose(matriz, matriz.T, rtol=0, atol=1e-12):
        raise ValueError(f"Matriz não simétrica: {nome}")

    return matriz


def calcular_pseudoinversa_svd(matriz):
    U, singulares, Vt = np.linalg.svd(
        matriz,
        full_matrices=False
    )

    tolerancia = (
        max(matriz.shape)
        * singulares[0]
        * np.finfo(float).eps
    )

    invertidos = np.divide(
        1.0,
        singulares,
        out=np.zeros_like(singulares),
        where=singulares > tolerancia
    )

    pseudoinversa = (Vt.T * invertidos) @ U.T
    posto = int(np.sum(singulares > tolerancia))

    return pseudoinversa, posto, tolerancia


def norma_frobenius(matriz):
    return float(np.linalg.norm(matriz, ord="fro"))


def salvar_matriz(matriz, nome):
    tabela = pd.DataFrame(
        matriz,
        index=ATRIBUTOS,
        columns=ATRIBUTOS
    )

    tabela.to_csv(
        DIRETORIO / nome,
        float_format="%.17g"
    )


def analisar_inversao(nome, matriz):
    identidade = np.eye(matriz.shape[0])

    pseudoinversa, posto, tolerancia = (
        calcular_pseudoinversa_svd(matriz)
    )

    inversa = np.linalg.inv(matriz) if posto == 24 else None

    residuo_svd = norma_frobenius(
        matriz @ pseudoinversa @ matriz - matriz
    )

    residuo_svd_identidade = norma_frobenius(
        matriz @ pseudoinversa - identidade
    )

    resultado = {
        "matriz": nome,
        "posto": posto,
        "invertivel": inversa is not None,
        "condicionamento_2": float(np.linalg.cond(matriz)),
        "tolerancia_svd": tolerancia,
        "residuo_svd": residuo_svd,
        "residuo_svd_identidade": residuo_svd_identidade,
        "residuo_inversa_esquerda": np.nan,
        "residuo_inversa_direita": np.nan,
        "diferenca_inversa_svd": np.nan,
        "erro_relativo_inversa_svd": np.nan,
    }

    if inversa is not None:
        resultado["residuo_inversa_esquerda"] = norma_frobenius(
            inversa @ matriz - identidade
        )

        resultado["residuo_inversa_direita"] = norma_frobenius(
            matriz @ inversa - identidade
        )

        diferenca = norma_frobenius(
            inversa - pseudoinversa
        )

        resultado["diferenca_inversa_svd"] = diferenca
        resultado["erro_relativo_inversa_svd"] = (
            diferenca / norma_frobenius(inversa)
        )

        salvar_matriz(
            inversa,
            f"inversa_{identificador(nome)}.csv"
        )

    salvar_matriz(
        pseudoinversa,
        f"pseudoinversa_svd_{identificador(nome)}.csv"
    )

    return resultado




def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    metodologia_q3 = json.loads(
        (DIRETORIO_ORIGEM / "metodologia.json").read_text(
            encoding="utf-8"
        )
    )

    registros = []

    print("TC2 - QUESTÃO 4")
    print(
        f"Método de estimação original: "
        f"{metodologia_q3['metodo_estimacao']}"
    )
    print("Inversão convencional e pseudoinversa por SVD\n")

    for nome in NOMES_MATRIZES:
        matriz = carregar_matriz(nome)
        resultado = analisar_inversao(nome, matriz)
        registros.append(resultado)

        print(f"Matriz: {nome}")
        print(f"  Posto: {resultado['posto']}/24")
        print(f"  Invertível: {resultado['invertivel']}")
        print(
            f"  Condicionamento: "
            f"{resultado['condicionamento_2']:.8e}"
        )
        print(
            f"  Resíduo inversa (C @ inv(C)): "
            f"{resultado['residuo_inversa_direita']:.8e}"
        )
        print(
            f"  Resíduo inversa (inv(C) @ C): "
            f"{resultado['residuo_inversa_esquerda']:.8e}"
        )
        print(
            f"  Resíduo pseudoinversa (C @ pinv(C) @ C): "
            f"{resultado['residuo_svd']:.8e}"
        )
        print(
            f"  Diferença inversa vs. SVD: "
            f"{resultado['diferenca_inversa_svd']:.8e}"
        )
        print()

    tabela = pd.DataFrame(registros)

    tabela.to_csv(
        DIRETORIO / "analise_inversoes.csv",
        index=False,
        float_format="%.17g"
    )

    metodologia = {
        "dataset": "sensor_readings_24.data",
        "metodo_covariancia": metodologia_q3["metodo_estimacao"],
        "quantidade_matrizes": len(NOMES_MATRIZES),
        "inversao_convencional": "numpy.linalg.inv",
        "pseudoinversa": "SVD com truncamento por tolerância numérica",
        "criterio_posto": "sigma > max(matriz.shape) * sigma_max * eps",
        "norma_residuos": "Frobenius",
        "regularizacao_adicional": "não aplicada"
    }

    (DIRETORIO / "metodologia.json").write_text(
        json.dumps(
            metodologia,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    if not tabela["invertivel"].all():
        print("Foram identificadas matrizes sem inversa convencional.")

    elif (
        tabela["residuo_inversa_direita"].max() < 1e-8
        and tabela["residuo_inversa_esquerda"].max() < 1e-8
    ):
        print("Todas as inversões convencionais passaram na verificação.")

    else:
        print("Atenção: verificar os resíduos das inversões.")


    print("\nQuestão 4 finalizada.")


if __name__ == "__main__":
    main()
