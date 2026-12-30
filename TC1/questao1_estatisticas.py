
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from dados import ATRIBUTOS, CLASSES, carregar_dados


DIRETORIO_RESULTADOS = Path(__file__).resolve().parent / "resultados" / "questao1"


def calcular_distribuicao_classes(dados):
    contagens = dados["classe"].value_counts().reindex(CLASSES)

    return pd.DataFrame({
        "classe": CLASSES,
        "instancias": contagens.to_numpy(),
        "percentual": (100 * contagens / len(dados)).to_numpy()
    })


def calcular_estatisticas(dados):
    resultados = []

    for classe in CLASSES:
        dados_classe = dados.loc[dados["classe"] == classe]

        for atributo in ATRIBUTOS:
            valores = dados_classe[atributo].to_numpy(dtype=float)

            resultados.append({
                "classe": classe,
                "atributo": atributo,
                "instancias": len(valores),
                "media": np.mean(valores),
                "variancia": np.var(valores, ddof=1),
                "assimetria": skew(valores, bias=False),
                "curtose": kurtosis(valores, fisher=False, bias=False)
            })

    return pd.DataFrame(resultados)


def main():
    dados = carregar_dados()
    DIRETORIO_RESULTADOS.mkdir(parents=True, exist_ok=True)

    distribuicao = calcular_distribuicao_classes(dados)
    estatisticas = calcular_estatisticas(dados)

    distribuicao.to_csv(
        DIRETORIO_RESULTADOS / "distribuicao_classes.csv",
        index=False
    )

    estatisticas.to_csv(
        DIRETORIO_RESULTADOS / "estatisticas_por_classe.csv",
        index=False
    )

    print("\nQUESTAO 1 - ITEM (i)")
    print("\nDistribuicao das classes:\n")
    print(distribuicao.to_string(
        index=False,
        float_format=lambda valor: f"{valor:.2f}"
    ))

    print("\nQUESTAO 1 - ITEM (ii)")

    for classe in CLASSES:
        tabela = estatisticas.loc[
            estatisticas["classe"] == classe,
            ["atributo", "media", "variancia", "assimetria", "curtose"]
        ]

        print(f"\nClasse: {classe}\n")
        print(tabela.to_string(
            index=False,
            float_format=lambda valor: f"{valor:.6f}"
        ))

    print(f"\nResultados salvos em: {DIRETORIO_RESULTADOS}")


if __name__ == "__main__":
    main()
