
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dados import ATRIBUTOS, CLASSES, carregar_dados


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao1"
CORES = dict(zip(CLASSES, ("tab:blue", "tab:orange", "tab:green", "tab:red")))


def salvar_figura(figura, nome):
    figura.savefig(DIRETORIO / nome, dpi=220, bbox_inches="tight")
    plt.close(figura)


def histogramas_gerais(dados):
    figura, eixos = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

    for eixo, atributo in zip(eixos.flat, ATRIBUTOS):
        eixo.hist(
            dados[atributo],
            bins=35,
            density=True,
            color="tab:blue",
            edgecolor="white",
            linewidth=0.3
        )
        eixo.set_title(atributo)
        eixo.set_xlabel("Distância medida")
        eixo.set_ylabel("Densidade")
        eixo.grid(axis="y", alpha=0.2)

    figura.suptitle("Distribuições marginais dos quatro atributos", fontsize=15)
    salvar_figura(figura, "histogramas_gerais.png")


def histogramas_por_classe(dados):
    figura, eixos = plt.subplots(4, 4, figsize=(17, 12), layout="constrained")

    for i, atributo in enumerate(ATRIBUTOS):
        valores_gerais = dados[atributo].to_numpy()
        intervalos = np.linspace(valores_gerais.min(), valores_gerais.max(), 36)

        for j, classe in enumerate(CLASSES):
            eixo = eixos[i, j]
            valores = dados.loc[dados["classe"] == classe, atributo]

            eixo.hist(
                valores,
                bins=intervalos,
                density=True,
                color=CORES[classe],
                edgecolor="white",
                linewidth=0.2
            )
            eixo.set_xlim(valores_gerais.min(), valores_gerais.max())
            eixo.grid(axis="y", alpha=0.2)

            if i == 0:
                eixo.set_title(classe, fontsize=10)
            if j == 0:
                eixo.set_ylabel(f"{atributo}\nDensidade")
            if i == 3:
                eixo.set_xlabel("Distância medida")

    figura.suptitle("Distribuição de cada atributo por classe", fontsize=15)
    salvar_figura(figura, "histogramas_por_classe.png")


def scatterplot_map(dados):
    figura, eixos = plt.subplots(4, 4, figsize=(13, 12), layout="constrained")
    grupos = {
        classe: dados[dados["classe"] == classe]
        for classe in CLASSES
    }

    for i, atributo_y in enumerate(ATRIBUTOS):
        for j, atributo_x in enumerate(ATRIBUTOS):
            eixo = eixos[i, j]

            if i < j:
                eixo.axis("off")
                continue

            if i == j:
                eixo.hist(
                    dados[atributo_x],
                    bins=35,
                    density=True,
                    color="tab:blue",
                    alpha=0.75
                )
            else:
                for classe in CLASSES:
                    grupo = grupos[classe]
                    eixo.scatter(
                        grupo[atributo_x],
                        grupo[atributo_y],
                        s=4,
                        alpha=0.22,
                        color=CORES[classe],
                        rasterized=True
                    )

            if i == 3:
                eixo.set_xlabel(atributo_x)
            if j == 0:
                eixo.set_ylabel("Densidade" if i == j else atributo_y)

            eixo.tick_params(labelsize=8)
            eixo.grid(alpha=0.12)

    legenda = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CORES[classe],
            label=classe,
            markersize=7
        )
        for classe in CLASSES
    ]

    eixos[0, 3].legend(
        handles=legenda,
        loc="center",
        title="Classes",
        fontsize=9,
        frameon=False
    )

    figura.suptitle("Scatterplot map dos quatro atributos", fontsize=15)
    salvar_figura(figura, "scatterplot_map.png")


def matriz_correlacao(dados):
    matriz = dados[list(ATRIBUTOS)].corr(method="pearson")
    matriz.to_csv(DIRETORIO / "matriz_correlacao.csv", float_format="%.8f")

    figura, eixo = plt.subplots(figsize=(8, 7), layout="constrained")
    imagem = eixo.imshow(
        matriz.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    eixo.set_xticks(range(4), ATRIBUTOS, rotation=35, ha="right")
    eixo.set_yticks(range(4), ATRIBUTOS)

    for i in range(4):
        for j in range(4):
            valor = matriz.iloc[i, j]
            eixo.text(
                j,
                i,
                f"{valor:.3f}",
                ha="center",
                va="center",
                color="white" if abs(valor) > 0.65 else "black",
                fontsize=11
            )

    figura.colorbar(imagem, ax=eixo, label="Correlação de Pearson")
    eixo.set_title("Matriz de correlação dos atributos")
    salvar_figura(figura, "matriz_correlacao.png")

    pares = []

    for i in range(4):
        for j in range(i + 1, 4):
            pares.append((ATRIBUTOS[i], ATRIBUTOS[j], matriz.iloc[i, j]))

    pares.sort(key=lambda item: abs(item[2]), reverse=True)

    texto = "Correlações de Pearson, ordenadas por magnitude absoluta\n\n"
    texto += "\n".join(
        f"{a} x {b}: {r:+.6f}"
        for a, b, r in pares
    )

    (DIRETORIO / "resumo_correlacoes.txt").write_text(
        texto + "\n",
        encoding="utf-8"
    )

    print("\nMatriz de correlação:\n")
    print(matriz.to_string(float_format=lambda valor: f"{valor:.6f}"))
    print("\n" + texto)




def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)
    dados = carregar_dados()

    histogramas_gerais(dados)
    histogramas_por_classe(dados)
    scatterplot_map(dados)
    matriz_correlacao(dados)


if __name__ == "__main__":
    main()
