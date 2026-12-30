
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao2"
FIGURAS = DIRETORIO / "figuras"
PACOTE = RAIZ / "resultados" / "TC1_questao2_com_figuras.zip"

MODELOS_NN = [
    "1-NN m=0.5", "1-NN m=2/3", "1-NN m=1",
    "1-NN m=3/2", "1-NN m=2", "1-NN m=5/2"
]

MODELOS_REPRESENTANTES = [
    "DMC média",
    "DMC robusto",
    "Máxima correlação"
]

MODELOS = MODELOS_NN + MODELOS_REPRESENTANTES

CLASSES = [
    "Move-Forward",
    "Slight-Right-Turn",
    "Sharp-Right-Turn",
    "Slight-Left-Turn"
]


def salvar(figura, nome):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    figura.savefig(FIGURAS / nome, dpi=240, bbox_inches="tight")
    plt.close(figura)


def grafico_acuracia(gerais, modelos, nome, titulo):
    figura, eixo = plt.subplots(figsize=(10, 6))

    for modelo in modelos:
        dados = gerais[
            gerais["modelo"] == modelo
        ].sort_values("treino_pct")

        eixo.errorbar(
            dados["treino_pct"],
            dados["acuracia_media"] * 100,
            yerr=dados["acuracia_desvio"] * 100,
            marker="o",
            capsize=3,
            linewidth=1.6,
            label=modelo
        )

    eixo.set_xticks([20, 30, 50, 70, 80])
    eixo.set_xlabel("Proporção de treinamento (%)")
    eixo.set_ylabel("Acurácia média (%)")
    eixo.set_title(titulo)
    eixo.grid(alpha=0.25)
    eixo.legend(loc="best", fontsize=9)

    figura.tight_layout()
    salvar(figura, nome)


def grafico_recall_por_classe(por_classe):
    tabela = por_classe[
        por_classe["treino_pct"] == 80
    ].pivot(
        index="modelo",
        columns="classe",
        values="recall_medio"
    ).reindex(
        index=MODELOS,
        columns=CLASSES
    ) * 100

    figura, eixo = plt.subplots(figsize=(11, 7))

    imagem = eixo.imshow(
        tabela.to_numpy(),
        cmap="viridis",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    eixo.set_xticks(
        range(len(CLASSES)),
        CLASSES,
        rotation=20,
        ha="right"
    )

    eixo.set_yticks(range(len(MODELOS)), MODELOS)
    eixo.set_title("Recall médio por classe — 80% treino / 20% teste")

    for i in range(len(MODELOS)):
        for j in range(len(CLASSES)):
            valor = tabela.iloc[i, j]

            eixo.text(
                j, i, f"{valor:.1f}%",
                ha="center",
                va="center",
                color="white" if valor < 70 else "black",
                fontsize=9
            )

    figura.colorbar(imagem, ax=eixo, label="Recall médio (%)")
    figura.tight_layout()

    salvar(figura, "recall_por_classe_80_20.png")


def grafico_tempos(gerais):
    dados = gerais[
        gerais["treino_pct"] == 80
    ].set_index("modelo").reindex(MODELOS)

    valores = dados[
        "tempo_teste_por_amostra_medio_ms"
    ].to_numpy()

    figura, eixo = plt.subplots(figsize=(11, 6))

    eixo.barh(MODELOS[::-1], valores[::-1])
    eixo.set_xscale("log")
    eixo.set_xlim(0.00003, 0.6)
    eixo.set_xlabel(
        "Tempo médio de teste por amostra (ms, escala logarítmica)"
    )
    eixo.set_title(
        "Custo de classificação — 80% treino / 20% teste"
    )
    eixo.grid(axis="x", alpha=0.25)

    figura.tight_layout()
    salvar(figura, "tempo_teste_por_amostra_80_20.png")


def grafico_distribuicao(rodadas):
    dados = rodadas[rodadas["treino_pct"] == 80]

    distribuicoes = [
        dados[dados["modelo"] == modelo]["acuracia"].to_numpy() * 100
        for modelo in MODELOS
    ]

    figura, eixo = plt.subplots(figsize=(11, 7))

    eixo.boxplot(
        distribuicoes[::-1],
        vert=False,
        showfliers=True
    )

    eixo.set_yticks(
        range(1, len(MODELOS) + 1),
        MODELOS[::-1]
    )
    eixo.set_xlabel("Acurácia nas rodadas (%)")
    eixo.set_title(
        "Distribuição das 100 acurácias — 80% treino / 20% teste"
    )
    eixo.grid(axis="x", alpha=0.25)

    figura.tight_layout()
    salvar(figura, "boxplot_acuracias_80_20.png")


def grafico_matrizes(matrizes, extremos):
    modelo = "1-NN m=2/3"

    figura, eixos = plt.subplots(
        1, 2,
        figsize=(14, 6),
        constrained_layout=True
    )

    for eixo, tipo in zip(eixos, ("melhor", "pior")):
        registros = matrizes[
            (matrizes["treino_pct"] == 80)
            & (matrizes["modelo"] == modelo)
            & (matrizes["tipo"] == tipo)
        ]

        tabela = registros.pivot(
            index="classe_real",
            columns="classe_prevista",
            values="quantidade"
        ).reindex(
            index=CLASSES,
            columns=CLASSES
        )

        contagens = tabela.to_numpy(dtype=int)
        totais = contagens.sum(axis=1, keepdims=True)

        proporcoes = np.divide(
            contagens,
            totais,
            out=np.zeros_like(contagens, dtype=float),
            where=totais > 0
        )

        imagem = eixo.imshow(
            proporcoes,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                eixo.text(
                    j, i, str(contagens[i, j]),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if proporcoes[i, j] > 0.55
                        else "black"
                    ),
                    fontsize=10
                )

        meta = extremos[
            (extremos["treino_pct"] == 80)
            & (extremos["modelo"] == modelo)
            & (extremos["tipo"] == tipo)
        ].iloc[0]

        eixo.set_title(
            f"{tipo.capitalize()} rodada {int(meta['rodada'])} "
            f"— {100 * meta['acuracia']:.2f}%"
        )

        eixo.set_xticks(
            range(len(CLASSES)),
            CLASSES,
            rotation=32,
            ha="right"
        )
        eixo.set_yticks(range(len(CLASSES)), CLASSES)
        eixo.set_xlabel("Classe prevista")
        eixo.set_ylabel("Classe real")

    figura.colorbar(
        imagem,
        ax=eixos,
        label="Proporção por classe real",
        shrink=0.75
    )

    figura.suptitle(
        "Matrizes de confusão — 1-NN m=2/3, divisão 80/20"
    )

    salvar(
        figura,
        "confusao_melhor_pior_1nn_2tercos_80_20.png"
    )


def criar_pacote():
    with ZipFile(
        PACOTE,
        "w",
        compression=ZIP_DEFLATED,
        compresslevel=6
    ) as arquivo:
        for caminho in sorted(DIRETORIO.rglob("*")):
            if caminho.is_file():
                arquivo.write(
                    caminho,
                    arcname=caminho.relative_to(DIRETORIO.parent)
                )

    print("\nPacote gerado:", PACOTE)

    with ZipFile(PACOTE) as arquivo:
        for nome in arquivo.namelist():
            print(nome)


def main():
    gerais = pd.read_csv(
        DIRETORIO / "estatisticas_gerais.csv"
    )
    classes = pd.read_csv(
        DIRETORIO / "estatisticas_por_classe.csv"
    )
    rodadas = pd.read_csv(
        DIRETORIO / "rodadas.csv"
    )
    extremos = pd.read_csv(
        DIRETORIO / "melhores_piores_rodadas.csv"
    )
    matrizes = pd.read_csv(
        DIRETORIO / "matrizes_confusao_extremos.csv"
    )

    if len(rodadas) != 4500 or len(gerais) != 45 or len(extremos) != 90:
        raise ValueError("Os resultados experimentais estão incompletos")

    grafico_acuracia(
        gerais,
        MODELOS_NN,
        "acuracia_1nn_por_proporcao.png",
        "1-NN: acurácia média por proporção de treinamento"
    )

    grafico_acuracia(
        gerais,
        MODELOS_REPRESENTANTES,
        "acuracia_representantes_por_proporcao.png",
        "Classificadores por representantes: acurácia média"
    )

    grafico_recall_por_classe(classes)
    grafico_tempos(gerais)
    grafico_distribuicao(rodadas)
    grafico_matrizes(matrizes, extremos)
    criar_pacote()


if __name__ == "__main__":
    main()
