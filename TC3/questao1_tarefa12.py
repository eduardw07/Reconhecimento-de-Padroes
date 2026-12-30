
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dados import carregar_dados
from classificadores import VizinhoMaisProximo, DistanciaMinimaCentroide


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao1_tarefa12"
ARQUIVO_SEM_RUIDO = RAIZ / "resultados" / "questao1_tarefa11" / "rodadas.csv"

PROPORCOES = (0.50, 0.70, 0.80)
NIVEIS_RUIDO = (5, 15, 30)
RODADAS = 50
SEMENTE_BASE = 20261222
SEMENTE_RUIDO_BASE = 20261223
MODELOS = ("1-NN Frobenius", "DMC imagem média")


def dividir_dados(y, proporcao, semente):
    gerador = np.random.default_rng(semente)
    treino = []
    teste = []
    quantidade_treino = int(round(10 * proporcao))

    for individuo in np.unique(y):
        indices = np.flatnonzero(y == individuo)

        if len(indices) != 10:
            raise ValueError("Quantidade inválida de imagens por indivíduo")

        sorteados = gerador.permutation(indices)
        treino.extend(sorteados[:quantidade_treino])
        teste.extend(sorteados[quantidade_treino:])

    return gerador.permutation(treino), gerador.permutation(teste)


def adicionar_ruido(X, semente):
    gerador = np.random.default_rng(semente)
    quantidade, altura, largura = X.shape
    pixels = altura * largura

    limites = {
        nivel: int(round(pixels * nivel / 100))
        for nivel in NIVEIS_RUIDO
    }

    imagens_ruidosas = {
        nivel: X.copy()
        for nivel in NIVEIS_RUIDO
    }

    for i in range(quantidade):
        posicoes = gerador.choice(
            pixels,
            size=limites[30],
            replace=False
        )

        linhas = posicoes // largura
        colunas = posicoes % largura

        valores = gerador.integers(
            0, 2, size=len(posicoes), dtype=np.uint8
        ) * 255

        originais = X[i, linhas, colunas]

        valores = np.where(
            valores == originais,
            255 - valores,
            valores
        ).astype(np.uint8)

        for nivel in NIVEIS_RUIDO:
            limite = limites[nivel]

            imagens_ruidosas[nivel][
                i, linhas[:limite], colunas[:limite]
            ] = valores[:limite]

    return imagens_ruidosas


def executar(X, y):
    registros = []
    registros_individuais = []
    exemplo = None

    for proporcao in PROPORCOES:
        treino_pct = int(round(proporcao * 100))
        teste_pct = 100 - treino_pct

        print(f"\nTreino {treino_pct}% | Teste {teste_pct}%", flush=True)

        for rodada in range(1, RODADAS + 1):
            semente = SEMENTE_BASE + treino_pct * 1000 + rodada
            semente_ruido = SEMENTE_RUIDO_BASE + treino_pct * 1000 + rodada

            indices_treino, indices_teste = dividir_dados(
                y, proporcao, semente
            )

            X_treino = X[indices_treino]
            X_teste = X[indices_teste]
            y_treino = y[indices_treino]
            y_teste = y[indices_teste]

            imagens_ruidosas = adicionar_ruido(
                X_teste, semente_ruido
            )

            if exemplo is None:
                exemplo = (
                    X_teste[0].copy(),
                    {
                        nivel: imagens_ruidosas[nivel][0].copy()
                        for nivel in NIVEIS_RUIDO
                    }
                )

            modelos = [
                (MODELOS[0], VizinhoMaisProximo()),
                (MODELOS[1], DistanciaMinimaCentroide())
            ]

            for nome, modelo in modelos:
                inicio = perf_counter()
                modelo.ajustar(X_treino, y_treino)
                tempo_treino = perf_counter() - inicio

                for nivel in NIVEIS_RUIDO:
                    inicio = perf_counter()
                    previstos = modelo.prever(imagens_ruidosas[nivel])
                    tempo_teste = perf_counter() - inicio

                    acertos = int(np.sum(previstos == y_teste))

                    registros.append({
                        "treino_pct": treino_pct,
                        "teste_pct": teste_pct,
                        "rodada": rodada,
                        "semente": semente,
                        "semente_ruido": semente_ruido,
                        "modelo": nome,
                        "ruido_pct": nivel,
                        "n_treino": len(y_treino),
                        "n_teste": len(y_teste),
                        "acertos": acertos,
                        "erros": len(y_teste) - acertos,
                        "acuracia": acertos / len(y_teste),
                        "tempo_treino_s": tempo_treino,
                        "tempo_teste_s": tempo_teste,
                        "tempo_teste_por_imagem_ms": (
                            1000 * tempo_teste / len(y_teste)
                        )
                    })

                    for individuo in np.unique(y_teste):
                        mascara = y_teste == individuo
                        quantidade = int(np.sum(mascara))
                        corretos = int(
                            np.sum(previstos[mascara] == individuo)
                        )

                        registros_individuais.append({
                            "treino_pct": treino_pct,
                            "teste_pct": teste_pct,
                            "rodada": rodada,
                            "modelo": nome,
                            "ruido_pct": nivel,
                            "individuo": int(individuo),
                            "n_teste": quantidade,
                            "acertos": corretos,
                            "erros": quantidade - corretos,
                            "acuracia": corretos / quantidade
                        })

            if rodada % 10 == 0:
                print(
                    f"  Rodadas concluídas: {rodada}/{RODADAS}",
                    flush=True
                )

    return (
        pd.DataFrame(registros),
        pd.DataFrame(registros_individuais),
        exemplo
    )


def calcular_estatisticas(rodadas, individuais):
    grupos = [
        "treino_pct", "teste_pct", "modelo", "ruido_pct"
    ]

    globais = rodadas.groupby(
        grupos, as_index=False, sort=False
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
        acuracia_mediana=("acuracia", "median"),
        acuracia_minima=("acuracia", "min"),
        acuracia_maxima=("acuracia", "max"),
        tempo_treino_medio_s=("tempo_treino_s", "mean"),
        tempo_teste_medio_s=("tempo_teste_s", "mean"),
        tempo_teste_por_imagem_medio_ms=(
            "tempo_teste_por_imagem_ms", "mean"
        )
    )

    individuais_resumo = individuais.groupby(
        grupos + ["individuo"],
        as_index=False,
        sort=False
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
        acuracia_mediana=("acuracia", "median"),
        acuracia_minima=("acuracia", "min"),
        acuracia_maxima=("acuracia", "max"),
        total_testes=("n_teste", "sum"),
        total_acertos=("acertos", "sum")
    )

    return globais, individuais_resumo


def comparar_com_sem_ruido(rodadas):
    originais = pd.read_csv(ARQUIVO_SEM_RUIDO)

    if len(originais) != 300:
        raise ValueError("Resultados da Tarefa 1.1 incompletos")

    chaves = [
        "treino_pct", "teste_pct", "rodada", "semente", "modelo"
    ]

    referencia = originais[
        chaves + ["acuracia"]
    ].rename(
        columns={"acuracia": "acuracia_sem_ruido"}
    )

    pareadas = rodadas.merge(
        referencia,
        on=chaves,
        how="left",
        validate="many_to_one"
    )

    if pareadas["acuracia_sem_ruido"].isna().any():
        raise ValueError(
            "Divisões da Tarefa 1.1 não correspondem à Tarefa 1.2"
        )

    pareadas["queda_acuracia_pp"] = 100 * (
        pareadas["acuracia_sem_ruido"] - pareadas["acuracia"]
    )

    combinadas = pd.concat([
        originais.assign(ruido_pct=0),
        rodadas
    ], ignore_index=True)

    resumo = combinadas.groupby(
        ["treino_pct", "teste_pct", "modelo", "ruido_pct"],
        as_index=False
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
        acuracia_mediana=("acuracia", "median"),
        acuracia_minima=("acuracia", "min"),
        acuracia_maxima=("acuracia", "max")
    )

    return pareadas, resumo


def gerar_figuras(resumo, individuais, exemplo):
    figura, eixos = plt.subplots(
        1, 3,
        figsize=(15, 4.6),
        sharey=True,
        layout="constrained"
    )

    for eixo, treino_pct in zip(eixos, (50, 70, 80)):
        for nome in MODELOS:
            tabela = resumo[
                (resumo["treino_pct"] == treino_pct)
                & (resumo["modelo"] == nome)
            ].sort_values("ruido_pct")

            eixo.errorbar(
                tabela["ruido_pct"],
                100 * tabela["acuracia_media"],
                yerr=100 * tabela["acuracia_desvio"],
                marker="o",
                capsize=3,
                label=nome
            )

        eixo.set_title(f"Treino {treino_pct}%")
        eixo.set_xticks([0, 5, 15, 30])
        eixo.set_xlabel("Pixels corrompidos (%)")
        eixo.grid(alpha=0.2)

    eixos[0].set_ylabel("Acurácia média (%)")
    eixos[0].legend(fontsize=9)
    figura.suptitle(
        "Reconhecimento facial sob ruído Salt & Pepper"
    )

    figura.savefig(
        DIRETORIO / "acuracia_por_ruido.png",
        dpi=240,
        bbox_inches="tight"
    )
    plt.close(figura)

    figura, eixos = plt.subplots(
        1, 2,
        figsize=(12, 8),
        layout="constrained"
    )

    for eixo, nome in zip(eixos, MODELOS):
        tabela = individuais[
            (individuais["treino_pct"] == 80)
            & (individuais["modelo"] == nome)
        ].pivot(
            index="individuo",
            columns="ruido_pct",
            values="acuracia_media"
        )

        tabela = tabela.reindex(
            index=range(1, 41),
            columns=NIVEIS_RUIDO
        )

        imagem = eixo.imshow(
            tabela.to_numpy() * 100,
            vmin=0,
            vmax=100,
            cmap="viridis",
            aspect="auto"
        )

        eixo.set_title(nome)
        eixo.set_xticks(
            range(3),
            ["5%", "15%", "30%"]
        )
        eixo.set_yticks(
            range(40),
            range(1, 41),
            fontsize=7
        )
        eixo.set_xlabel("Nível de ruído")
        eixo.set_ylabel("Indivíduo")

    figura.colorbar(
        imagem,
        ax=eixos,
        label="Acurácia média (%)",
        shrink=0.85
    )

    figura.suptitle(
        "Desempenho por indivíduo - treino 80%"
    )

    figura.savefig(
        DIRETORIO / "desempenho_por_individuo_80_20.png",
        dpi=240,
        bbox_inches="tight"
    )
    plt.close(figura)

    original, ruidosas = exemplo

    figura, eixos = plt.subplots(
        1, 4,
        figsize=(10, 3.4),
        layout="constrained"
    )

    exemplos = [("Original", original)] + [
        (f"Ruído {nivel}%", ruidosas[nivel])
        for nivel in NIVEIS_RUIDO
    ]

    for eixo, (nome, imagem) in zip(eixos, exemplos):
        eixo.imshow(
            imagem,
            cmap="gray",
            vmin=0,
            vmax=255
        )
        eixo.set_title(nome)
        eixo.axis("off")

    figura.savefig(
        DIRETORIO / "exemplo_ruido.png",
        dpi=240,
        bbox_inches="tight"
    )
    plt.close(figura)




def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    if not ARQUIVO_SEM_RUIDO.is_file():
        raise FileNotFoundError(
            f"Resultados da Tarefa 1.1 não encontrados: {ARQUIVO_SEM_RUIDO}"
        )

    X, y = carregar_dados()

    print("TC3 - QUESTÃO 1 - TAREFA 1.2")
    print(
        "Treinamento sem ruído, testes com Salt & Pepper de 5%, 15% e 30%"
    )

    rodadas, individuais, exemplo = executar(X, y)

    if len(rodadas) != 900 or len(individuais) != 36000:
        raise ValueError("Quantidade de avaliações incorreta")

    globais, por_individuo = calcular_estatisticas(
        rodadas, individuais
    )

    pareadas, comparacao = comparar_com_sem_ruido(
        rodadas
    )

    if len(comparacao) != 24 or len(pareadas) != 900:
        raise ValueError(
            "Comparação com os resultados sem ruído incompleta"
        )

    arquivos = {
        "rodadas_ruido.csv": rodadas,
        "desempenho_individual_rodadas.csv": individuais,
        "estatisticas_globais_ruido.csv": globais,
        "estatisticas_por_individuo_ruido.csv": por_individuo,
        "diferencas_pareadas.csv": pareadas,
        "comparacao_sem_com_ruido.csv": comparacao
    }

    for nome, tabela in arquivos.items():
        tabela.to_csv(
            DIRETORIO / nome,
            index=False,
            float_format="%.10f"
        )

    gerar_figuras(
        comparacao,
        por_individuo,
        exemplo
    )

    metodologia = {
        "dataset": "AT&T Database of Faces",
        "divisoes": "idênticas às da Tarefa 1.1",
        "niveis_ruido_pct": list(NIVEIS_RUIDO),
        "ruido": "Salt & Pepper, posições sorteadas sem reposição, preto ou branco",
        "quantidade_pixels_por_nivel": {
            str(n): int(round(X.shape[1] * X.shape[2] * n / 100))
            for n in NIVEIS_RUIDO
        },
        "ruido_aplicado": "somente ao teste, mesmas imagens para os dois classificadores",
        "mascaras": "aninhadas entre 5%, 15% e 30% por imagem e rodada",
        "treino": "uma vez por modelo e divisão, reutilizado nos três níveis de ruído",
        "rodadas_por_cenario": RODADAS,
        "semente_divisao": "20261222 + treino_pct * 1000 + rodada",
        "semente_ruido": "20261223 + treino_pct * 1000 + rodada",
        "desvio_padrao": "amostral"
    }

    (
        DIRETORIO / "configuracao.json"
    ).write_text(
        json.dumps(
            metodologia,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nESTATÍSTICAS GLOBAIS COM RUÍDO\n")

    tabela = globais.sort_values([
        "treino_pct", "ruido_pct", "modelo"
    ])

    for _, linha in tabela.iterrows():
        print(
            f"Treino {int(linha['treino_pct'])}% | "
            f"Ruído {int(linha['ruido_pct'])}% | "
            f"{linha['modelo']}: "
            f"{100 * linha['acuracia_media']:.2f}% "
            f"± {100 * linha['acuracia_desvio']:.2f} p.p. | "
            f"mín={100 * linha['acuracia_minima']:.2f}% | "
            f"máx={100 * linha['acuracia_maxima']:.2f}% | "
            f"mediana={100 * linha['acuracia_mediana']:.2f}%"
        )


    print(f"Total de avaliações com ruído: {len(rodadas)}")
    print("Tarefa 1.2 finalizada.")


if __name__ == "__main__":
    main()
