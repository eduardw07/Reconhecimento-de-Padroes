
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
DIRETORIO = RAIZ / "resultados" / "questao1_tarefa11"

PROPORCOES = (0.50, 0.70, 0.80)
RODADAS = 50
SEMENTE_BASE = 20261222

NOMES_MODELOS = ("1-NN Frobenius", "DMC imagem média")


def dividir_dados(y, proporcao, semente):
    gerador = np.random.default_rng(semente)

    treino = []
    teste = []
    quantidade_treino = int(round(10 * proporcao))

    for individuo in np.unique(y):
        indices = np.flatnonzero(y == individuo)

        if len(indices) != 10:
            raise ValueError("Quantidade de imagens por indivíduo inválida")

        sorteados = gerador.permutation(indices)

        treino.extend(sorteados[:quantidade_treino])
        teste.extend(sorteados[quantidade_treino:])

    return (
        gerador.permutation(treino),
        gerador.permutation(teste)
    )


def criar_modelos():
    return [
        ("1-NN Frobenius", VizinhoMaisProximo()),
        ("DMC imagem média", DistanciaMinimaCentroide())
    ]


def executar_experimentos(X, y):
    registros = []
    registros_individuais = []

    individuos = np.unique(y)

    for proporcao in PROPORCOES:
        treino_pct = int(round(100 * proporcao))
        teste_pct = 100 - treino_pct

        print(f"\nTreino {treino_pct}% | Teste {teste_pct}%")

        for rodada in range(1, RODADAS + 1):
            semente = SEMENTE_BASE + treino_pct * 1000 + rodada

            indices_treino, indices_teste = dividir_dados(
                y, proporcao, semente
            )

            if len(np.intersect1d(indices_treino, indices_teste)) != 0:
                raise ValueError("Sobreposição entre treino e teste")

            X_treino = X[indices_treino]
            X_teste = X[indices_teste]
            y_treino = y[indices_treino]
            y_teste = y[indices_teste]

            for nome, modelo in criar_modelos():
                inicio = perf_counter()
                modelo.ajustar(X_treino, y_treino)
                tempo_treino = perf_counter() - inicio

                inicio = perf_counter()
                previsoes = modelo.prever(X_teste)
                tempo_teste = perf_counter() - inicio

                acertos = int(np.sum(previsoes == y_teste))
                acuracia = acertos / len(y_teste)

                registros.append({
                    "treino_pct": treino_pct,
                    "teste_pct": teste_pct,
                    "rodada": rodada,
                    "semente": semente,
                    "modelo": nome,
                    "n_treino": len(y_treino),
                    "n_teste": len(y_teste),
                    "acertos": acertos,
                    "erros": len(y_teste) - acertos,
                    "acuracia": acuracia,
                    "tempo_treino_s": tempo_treino,
                    "tempo_teste_s": tempo_teste,
                    "tempo_teste_por_imagem_ms": (
                        1000 * tempo_teste / len(y_teste)
                    )
                })

                for individuo in individuos:
                    mascara = y_teste == individuo
                    quantidade = int(np.sum(mascara))
                    corretos = int(
                        np.sum(previsoes[mascara] == individuo)
                    )

                    registros_individuais.append({
                        "treino_pct": treino_pct,
                        "teste_pct": teste_pct,
                        "rodada": rodada,
                        "modelo": nome,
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

    return pd.DataFrame(registros), pd.DataFrame(registros_individuais)


def calcular_estatisticas(rodadas, individuais):
    globais = rodadas.groupby(
        ["treino_pct", "teste_pct", "modelo"],
        as_index=False,
        sort=False
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
        acuracia_mediana=("acuracia", "median"),
        acuracia_minima=("acuracia", "min"),
        acuracia_maxima=("acuracia", "max"),
        tempo_treino_medio_s=("tempo_treino_s", "mean"),
        tempo_treino_desvio_s=("tempo_treino_s", "std"),
        tempo_teste_medio_s=("tempo_teste_s", "mean"),
        tempo_teste_desvio_s=("tempo_teste_s", "std"),
        tempo_teste_por_imagem_medio_ms=(
            "tempo_teste_por_imagem_ms", "mean"
        )
    )

    por_individuo = individuais.groupby(
        ["treino_pct", "teste_pct", "modelo", "individuo"],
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

    return globais, por_individuo


def gerar_grafico_acuracias(globais):
    figura, eixo = plt.subplots(figsize=(9, 5.5))

    for nome in NOMES_MODELOS:
        dados = globais[
            globais["modelo"] == nome
        ].sort_values("treino_pct")

        eixo.errorbar(
            dados["treino_pct"],
            100 * dados["acuracia_media"],
            yerr=100 * dados["acuracia_desvio"],
            marker="o",
            capsize=5,
            linewidth=2,
            label=nome
        )

    eixo.set_xticks([50, 70, 80])
    eixo.set_xlabel("Proporção de treinamento (%)")
    eixo.set_ylabel("Acurácia média (%)")
    eixo.set_title("Reconhecimento facial sem ruído")
    eixo.grid(alpha=0.25)
    eixo.legend()

    figura.tight_layout()
    figura.savefig(
        DIRETORIO / "acuracia_por_proporcao.png",
        dpi=240,
        bbox_inches="tight"
    )
    plt.close(figura)


def gerar_grafico_tempos(globais):
    figura, eixo = plt.subplots(figsize=(9, 5.5))

    for nome in NOMES_MODELOS:
        dados = globais[
            globais["modelo"] == nome
        ].sort_values("treino_pct")

        eixo.plot(
            dados["treino_pct"],
            dados["tempo_teste_por_imagem_medio_ms"],
            marker="o",
            linewidth=2,
            label=nome
        )

    eixo.set_xticks([50, 70, 80])
    eixo.set_xlabel("Proporção de treinamento (%)")
    eixo.set_ylabel("Tempo médio de teste por imagem (ms)")
    eixo.set_title("Custo de reconhecimento por imagem")
    eixo.grid(alpha=0.25)
    eixo.legend()

    figura.tight_layout()
    figura.savefig(
        DIRETORIO / "tempo_teste_por_imagem.png",
        dpi=240,
        bbox_inches="tight"
    )
    plt.close(figura)


def salvar_resultados(rodadas, individuais, globais, por_individuo):
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    tabelas = {
        "rodadas.csv": rodadas,
        "desempenho_individual_rodadas.csv": individuais,
        "estatisticas_globais.csv": globais,
        "estatisticas_por_individuo.csv": por_individuo
    }

    for nome, tabela in tabelas.items():
        tabela.to_csv(
            DIRETORIO / nome,
            index=False,
            float_format="%.10f"
        )

    configuracao = {
        "dataset": "AT&T Database of Faces",
        "imagens": 400,
        "individuos": 40,
        "dimensao_imagens": [112, 92],
        "proporcoes_treino": list(PROPORCOES),
        "rodadas_por_proporcao": RODADAS,
        "semente_base": SEMENTE_BASE,
        "semente_por_rodada": "base + treino_pct * 1000 + rodada",
        "condicao": "imagens originais, sem ruido",
        "divisao": "aleatoria por individuo, sem sobreposicao",
        "classificadores": list(NOMES_MODELOS),
        "distancia": "Frobenius entre matrizes de imagens",
        "escala_acuracia": "0 a 1",
        "desvio_padrao": "amostral"
    }

    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(configuracao, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    gerar_grafico_acuracias(globais)
    gerar_grafico_tempos(globais)


def main():
    X, y = carregar_dados()

    print("TC3 - QUESTÃO 1 - TAREFA 1.1")
    print(f"Imagens: {len(X)}")
    print(f"Indivíduos: {len(np.unique(y))}")
    print(f"Dimensão das imagens: {X.shape[1:]}")
    print(f"Rodadas por proporção: {RODADAS}")
    print("Condição: sem ruído")

    rodadas, individuais = executar_experimentos(X, y)

    if len(rodadas) != 300 or len(individuais) != 12000:
        raise ValueError("Quantidade de avaliações incorreta")

    globais, por_individuo = calcular_estatisticas(
        rodadas, individuais
    )

    salvar_resultados(
        rodadas, individuais, globais, por_individuo
    )

    print("\nESTATÍSTICAS GLOBAIS\n")

    for _, linha in globais.iterrows():
        print(
            f"Treino {int(linha['treino_pct'])}% | "
            f"{linha['modelo']}: "
            f"acurácia={100 * linha['acuracia_media']:.2f}% "
            f"± {100 * linha['acuracia_desvio']:.2f} p.p. | "
            f"mín={100 * linha['acuracia_minima']:.2f}% | "
            f"máx={100 * linha['acuracia_maxima']:.2f}% | "
            f"mediana={100 * linha['acuracia_mediana']:.2f}% | "
            f"treino={linha['tempo_treino_medio_s']:.6f}s | "
            f"teste={linha['tempo_teste_medio_s']:.6f}s"
        )

    print("\nINDIVÍDUOS COM MENOR ACURÁCIA MÉDIA\n")

    for nome in NOMES_MODELOS:
        dados = por_individuo[
            (por_individuo["treino_pct"] == 50)
            & (por_individuo["modelo"] == nome)
        ].nsmallest(5, "acuracia_media")

        print(nome)

        for _, linha in dados.iterrows():
            print(
                f"  Indivíduo {int(linha['individuo']):02d}: "
                f"{100 * linha['acuracia_media']:.2f}%"
            )


    print(f"\nTotal de avaliações: {len(rodadas)}")
    print("Tarefa 1.1 finalizada.")


if __name__ == "__main__":
    main()
