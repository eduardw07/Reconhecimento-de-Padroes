
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from dados import ATRIBUTOS, carregar_dados
from covariancia import obter_metodos


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao1"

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


def analisar_matriz(nome, matriz, referencia):
    diferenca = matriz - referencia

    norma_absoluta = np.linalg.norm(
        diferenca,
        ord="fro"
    )

    norma_referencia = np.linalg.norm(
        referencia,
        ord="fro"
    )

    norma_relativa = norma_absoluta / norma_referencia

    erro_maximo = np.max(np.abs(diferenca))

    erro_simetria = np.linalg.norm(
        matriz - matriz.T,
        ord="fro"
    )

    return {
        "metodo": nome,
        "norma_erro_frobenius": norma_absoluta,
        "erro_relativo": norma_relativa,
        "erro_maximo_absoluto": erro_maximo,
        "erro_simetria": erro_simetria,
        "equivalente_referencia": np.allclose(
            matriz,
            referencia,
            rtol=1e-10,
            atol=1e-12
        )
    }



def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    dados = carregar_dados()
    X = dados[list(ATRIBUTOS)].to_numpy(dtype=float)

    metodos = obter_metodos()
    referencia = metodos["NumPy"](X)

    resultados = []

    print("TC2 - QUESTAO 1")
    print("\nEstimacao da matriz de covariancia global\n")

    print(f"Observacoes: {X.shape[0]}")
    print(f"Atributos: {X.shape[1]}")
    print(f"Dimensao da covariancia: {referencia.shape}")
    print("Normalizacao: divisao por N")

    for nome, funcao in metodos.items():
        matriz = funcao(X)

        if matriz.shape != referencia.shape:
            raise ValueError(
                f"Dimensoes incorretas no {nome}"
            )

        if not np.isfinite(matriz).all():
            raise ValueError(
                f"Valores invalidos no {nome}"
            )

        identificador = nome.lower().replace(" ", "_")

        salvar_matriz(
            matriz,
            f"covariancia_{identificador}.csv"
        )

        resultados.append(
            analisar_matriz(
                nome,
                matriz,
                referencia
            )
        )

    tabela = pd.DataFrame(resultados)

    tabela.to_csv(
        DIRETORIO / "comparacao_metodos.csv",
        index=False,
        float_format="%.17g"
    )

    print("\nComparacao com NumPy:\n")

    for resultado in resultados:
        print(f"{resultado['metodo']}:")
        print(
            f"  Norma Frobenius: "
            f"{resultado['norma_erro_frobenius']:.12e}"
        )
        print(
            f"  Erro relativo: "
            f"{resultado['erro_relativo']:.12e}"
        )
        print(
            f"  Erro maximo absoluto: "
            f"{resultado['erro_maximo_absoluto']:.12e}"
        )
        print(
            f"  Erro de simetria: "
            f"{resultado['erro_simetria']:.12e}"
        )
        print(
            f"  Equivalente a referencia: "
            f"{resultado['equivalente_referencia']}"
        )
        print()


    print("\nQuestao 1 finalizada.")


if __name__ == "__main__":
    main()
