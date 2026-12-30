
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from dados import ATRIBUTOS, CLASSES, carregar_dados
from classificadores import (
    VizinhoMaisProximo,
    DistanciaMinimaCentroide,
    MaximaCorrelacao,
)


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao2"
PROPORCOES = (0.20, 0.30, 0.50, 0.70, 0.80)
RODADAS = 100
SEMENTE_BASE = 20261222


def dividir_estratificado(y, proporcao, semente):
    rng = np.random.default_rng(semente)
    treino = []
    teste = []

    for classe in CLASSES:
        indices = rng.permutation(np.flatnonzero(y == classe))
        quantidade = int(round(len(indices) * proporcao))
        treino.extend(indices[:quantidade])
        teste.extend(indices[quantidade:])

    return rng.permutation(treino), rng.permutation(teste)


def criar_modelos():
    ordens = (
        ("0.5", 0.5),
        ("2/3", 2 / 3),
        ("1", 1),
        ("3/2", 1.5),
        ("2", 2),
        ("5/2", 2.5),
    )

    modelos = [
        (f"1-NN m={rotulo}", VizinhoMaisProximo(m))
        for rotulo, m in ordens
    ]

    modelos.extend([
        ("DMC média", DistanciaMinimaCentroide()),
        ("DMC robusto", DistanciaMinimaCentroide(robusto=True)),
        ("Máxima correlação", MaximaCorrelacao()),
    ])

    return modelos


def matriz_confusao(y_real, y_previsto, indices_classes):
    reais = np.fromiter(
        (indices_classes[c] for c in y_real),
        dtype=int,
        count=len(y_real)
    )

    previstos = np.fromiter(
        (indices_classes[c] for c in y_previsto),
        dtype=int,
        count=len(y_previsto)
    )

    matriz = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matriz, (reais, previstos), 1)

    return matriz


def metricas_por_classe(matriz):
    suporte = matriz.sum(axis=1)
    quantidade_prevista = matriz.sum(axis=0)
    corretos = np.diag(matriz)

    recall = np.divide(
        corretos,
        suporte,
        out=np.zeros(len(CLASSES), dtype=float),
        where=suporte > 0
    )

    precisao = np.divide(
        corretos,
        quantidade_prevista,
        out=np.zeros(len(CLASSES), dtype=float),
        where=quantidade_prevista > 0
    )

    f1 = np.divide(
        2 * recall * precisao,
        recall + precisao,
        out=np.zeros(len(CLASSES), dtype=float),
        where=(recall + precisao) > 0
    )

    return suporte, precisao, recall, f1


def registrar_extremo(extremos, chave, acuracia, rodada, semente, matriz):
    registro = {
        "acuracia": acuracia,
        "rodada": rodada,
        "semente": semente,
        "matriz": matriz.copy(),
    }

    if chave not in extremos:
        extremos[chave] = {"melhor": registro, "pior": registro}
        return

    if acuracia > extremos[chave]["melhor"]["acuracia"]:
        extremos[chave]["melhor"] = registro

    if acuracia < extremos[chave]["pior"]["acuracia"]:
        extremos[chave]["pior"] = registro


def salvar_resultados(registros, registros_classe, extremos):
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    rodadas = pd.DataFrame(registros)
    classes = pd.DataFrame(registros_classe)

    gerais = rodadas.groupby(
        ["treino_pct", "teste_pct", "modelo"],
        sort=False,
        as_index=False
    ).agg(
        quantidade_rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
        acuracia_mediana=("acuracia", "median"),
        acuracia_minima=("acuracia", "min"),
        acuracia_maxima=("acuracia", "max"),
        tempo_treino_medio_s=("tempo_treino_s", "mean"),
        tempo_teste_medio_s=("tempo_teste_s", "mean"),
        tempo_teste_por_amostra_medio_ms=(
            "tempo_teste_por_amostra_ms", "mean"
        ),
    )

    por_classe = classes.groupby(
        ["treino_pct", "teste_pct", "modelo", "classe"],
        sort=False,
        as_index=False
    ).agg(
        suporte_medio=("suporte", "mean"),
        precisao_media=("precisao", "mean"),
        precisao_desvio=("precisao", "std"),
        recall_medio=("recall", "mean"),
        recall_desvio=("recall", "std"),
        recall_mediana=("recall", "median"),
        recall_minimo=("recall", "min"),
        recall_maximo=("recall", "max"),
        f1_medio=("f1", "mean"),
        f1_desvio=("f1", "std"),
    )

    registros_extremos = []
    registros_matrizes = []

    for (treino_pct, modelo), extremos_modelo in extremos.items():
        for tipo, item in extremos_modelo.items():
            registros_extremos.append({
                "treino_pct": treino_pct,
                "teste_pct": 100 - treino_pct,
                "modelo": modelo,
                "tipo": tipo,
                "rodada": item["rodada"],
                "semente": item["semente"],
                "acuracia": item["acuracia"],
            })

            for i, classe_real in enumerate(CLASSES):
                for j, classe_prevista in enumerate(CLASSES):
                    registros_matrizes.append({
                        "treino_pct": treino_pct,
                        "teste_pct": 100 - treino_pct,
                        "modelo": modelo,
                        "tipo": tipo,
                        "classe_real": classe_real,
                        "classe_prevista": classe_prevista,
                        "quantidade": int(item["matriz"][i, j]),
                    })

    arquivos = {
        "rodadas.csv": rodadas,
        "estatisticas_gerais.csv": gerais,
        "desempenho_por_rodada_e_classe.csv": classes,
        "estatisticas_por_classe.csv": por_classe,
        "melhores_piores_rodadas.csv": pd.DataFrame(registros_extremos),
        "matrizes_confusao_extremos.csv": pd.DataFrame(registros_matrizes),
    }

    for nome, tabela in arquivos.items():
        tabela.to_csv(
            DIRETORIO / nome,
            index=False,
            float_format="%.9f"
        )

    metodologia = (
        "Dataset: UCI Wall Following Robot Navigation, sensor_readings_4.data\n"
        f"Amostras: 5456; atributos: 4; classes: {len(CLASSES)}\n"
        f"Proporcoes de treino: {PROPORCOES}\n"
        f"Rodadas por proporcao: {RODADAS}\n"
        f"Semente por rodada: {SEMENTE_BASE} + treino_pct * 1000 + rodada\n"
        "Divisoes aleatorias estratificadas, compartilhadas entre modelos na mesma rodada\n"
        "Padronizacao Z-score calculada exclusivamente com dados de treinamento\n"
        "Tempos de ajuste e previsao medidos separadamente, sem incluir padronizacao\n"
        "Acuracia, precisao, recall e F1 apresentados em escala de 0 a 1\n"
        "Desvios-padrao das rodadas: amostrais\n"
        "Empates em melhor/pior: primeira rodada encontrada\n"
        "Linhas duplicadas do dataset original preservadas\n"
    )

    (DIRETORIO / "metodologia.txt").write_text(
        metodologia,
        encoding="utf-8"
    )


    print("\nEstatísticas gerais por proporção:\n")

    for treino_pct in (20, 30, 50, 70, 80):
        print(f"Treino {treino_pct}% | Teste {100 - treino_pct}%")

        atual = gerais.loc[gerais["treino_pct"] == treino_pct]

        for _, linha in atual.iterrows():
            print(
                f"  {linha['modelo']:21s} "
                f"acurácia={100 * linha['acuracia_media']:.2f}% "
                f"± {100 * linha['acuracia_desvio']:.2f} p.p. "
                f"treino={linha['tempo_treino_medio_s']:.6f}s "
                f"teste={linha['tempo_teste_medio_s']:.6f}s"
            )

        print()

    print(f"Total de avaliações: {len(rodadas)}")


def main():
    dados = carregar_dados()
    X = dados[list(ATRIBUTOS)].to_numpy(dtype=float)
    y = dados["classe"].to_numpy()

    indices_classes = {
        classe: i for i, classe in enumerate(CLASSES)
    }

    registros = []
    registros_classe = []
    extremos = {}

    for proporcao in PROPORCOES:
        treino_pct = int(round(100 * proporcao))

        for rodada in range(1, RODADAS + 1):
            semente = SEMENTE_BASE + treino_pct * 1000 + rodada

            indices_treino, indices_teste = dividir_estratificado(
                y, proporcao, semente
            )

            X_treino = X[indices_treino]
            X_teste = X[indices_teste]
            y_treino = y[indices_treino]
            y_teste = y[indices_teste]

            medias = X_treino.mean(axis=0)
            desvios = X_treino.std(axis=0)
            desvios = np.where(desvios > 0, desvios, 1.0)

            X_treino = (X_treino - medias) / desvios
            X_teste = (X_teste - medias) / desvios

            for nome, modelo in criar_modelos():
                inicio = perf_counter()
                modelo.ajustar(X_treino, y_treino)
                tempo_treino = perf_counter() - inicio

                inicio = perf_counter()
                previstos = modelo.prever(X_teste)
                tempo_teste = perf_counter() - inicio

                matriz = matriz_confusao(
                    y_teste,
                    previstos,
                    indices_classes
                )

                acuracia = float(np.trace(matriz) / matriz.sum())
                suporte, precisao, recall, f1 = metricas_por_classe(matriz)

                registros.append({
                    "treino_pct": treino_pct,
                    "teste_pct": 100 - treino_pct,
                    "rodada": rodada,
                    "semente": semente,
                    "modelo": nome,
                    "n_treino": len(y_treino),
                    "n_teste": len(y_teste),
                    "acuracia": acuracia,
                    "tempo_treino_s": tempo_treino,
                    "tempo_teste_s": tempo_teste,
                    "tempo_teste_por_amostra_ms": (
                        1000 * tempo_teste / len(y_teste)
                    ),
                })

                registrar_extremo(
                    extremos,
                    (treino_pct, nome),
                    acuracia,
                    rodada,
                    semente,
                    matriz
                )

                for i, classe in enumerate(CLASSES):
                    registros_classe.append({
                        "treino_pct": treino_pct,
                        "teste_pct": 100 - treino_pct,
                        "rodada": rodada,
                        "modelo": nome,
                        "classe": classe,
                        "suporte": int(suporte[i]),
                        "precisao": float(precisao[i]),
                        "recall": float(recall[i]),
                        "f1": float(f1[i]),
                    })

            if rodada % 20 == 0:
                print(
                    f"Treino {treino_pct}%: "
                    f"{rodada}/{RODADAS} rodadas concluídas",
                    flush=True
                )

    salvar_resultados(registros, registros_classe, extremos)


if __name__ == "__main__":
    main()
