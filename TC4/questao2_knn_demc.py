import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dados import carregar_robo


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao2_knn_demc"
PROPORCOES = (20, 30, 50, 70, 80)
RODADAS = 100
SEMENTE_BASE = 20261222
FRACAO_TREINO_INTERNO = 0.80
CANDIDATOS_K = (1, 3, 5, 7, 9)
LOTE_TESTE = 256


def dividir_estratificado(y, fracao_treino, semente):
    y = np.asarray(y)
    classes, inversos = np.unique(y, return_inverse=True)
    contagens = np.bincount(inversos)
    alvo_total = int(round(len(y) * fracao_treino))
    quantidades_esperadas = contagens * fracao_treino
    quantidades = np.floor(quantidades_esperadas).astype(int)
    restantes = alvo_total - int(quantidades.sum())
    ordem = np.argsort(-(quantidades_esperadas - quantidades), kind="stable")
    quantidades[ordem[:restantes]] += 1

    if np.any(quantidades <= 0) or np.any(quantidades >= contagens):
        raise ValueError("Divisão incompatível com as classes")

    gerador = np.random.default_rng(semente)
    indices_treino = []
    indices_teste = []

    for classe_indice, quantidade in enumerate(quantidades):
        indices = np.flatnonzero(inversos == classe_indice)
        sorteados = gerador.permutation(indices)
        indices_treino.extend(sorteados[:quantidade])
        indices_teste.extend(sorteados[quantidade:])

    treino = gerador.permutation(indices_treino)
    teste = gerador.permutation(indices_teste)

    if len(treino) + len(teste) != len(y):
        raise ValueError("Quantidade de índices inconsistente")

    if np.intersect1d(treino, teste).size:
        raise ValueError("Há sobreposição entre conjuntos")

    return treino, teste


def padronizar(X_treino, X_outro):
    media = X_treino.mean(axis=0)
    desvio = X_treino.std(axis=0)
    desvio = np.where(desvio > 0, desvio, 1.0)
    return (X_treino - media) / desvio, (X_outro - media) / desvio


def prever_knn(X_treino, y_treino, X_teste, valores_k, classes):
    maximo_k = max(valores_k)
    if maximo_k > len(X_treino):
        raise ValueError("k supera a quantidade de treinamento")

    previsoes = {
        k: np.empty(len(X_teste), dtype=y_treino.dtype)
        for k in valores_k
    }

    norma_treino = np.sum(X_treino ** 2, axis=1)

    for inicio in range(0, len(X_teste), LOTE_TESTE):
        fim = min(inicio + LOTE_TESTE, len(X_teste))
        bloco = X_teste[inicio:fim]

        distancias = (
            np.sum(bloco ** 2, axis=1)[:, None]
            + norma_treino[None, :]
            - 2.0 * bloco @ X_treino.T
        )
        np.maximum(distancias, 0.0, out=distancias)

        proximos = np.argpartition(
            distancias,
            kth=maximo_k - 1,
            axis=1
        )[:, :maximo_k]

        ordenacao = np.argsort(
            np.take_along_axis(distancias, proximos, axis=1),
            axis=1,
            kind="stable"
        )

        proximos = np.take_along_axis(
            proximos,
            ordenacao,
            axis=1
        )
        rotulos_proximos = y_treino[proximos]

        for k in valores_k:
            votos = (
                rotulos_proximos[:, :k, None]
                == classes[None, None, :]
            ).sum(axis=1)
            previsoes[k][inicio:fim] = classes[np.argmax(votos, axis=1)]

    return previsoes


def ajustar_dmc(X_treino, y_treino, classes):
    return np.stack([
        X_treino[y_treino == classe].mean(axis=0)
        for classe in classes
    ])


def prever_dmc(X_teste, centroides, classes):
    distancias = (
        np.sum(X_teste ** 2, axis=1)[:, None]
        + np.sum(centroides ** 2, axis=1)[None, :]
        - 2.0 * X_teste @ centroides.T
    )
    return classes[np.argmin(distancias, axis=1)]


def registrar_resultado(registros, individuais, proporcao, rodada, semente,
                       modelo, y_teste, previstos, tempo_treino, tempo_teste,
                       tempo_validacao, k, acuracia_validacao, classes):
    acertos = int(np.count_nonzero(previstos == y_teste))
    registros.append({
        "treino_pct": proporcao,
        "teste_pct": 100 - proporcao,
        "rodada": rodada,
        "semente": semente,
        "modelo": modelo,
        "k_selecionado": k,
        "acuracia_validacao": acuracia_validacao,
        "n_teste": len(y_teste),
        "acertos": acertos,
        "acuracia": acertos / len(y_teste),
        "tempo_validacao_s": tempo_validacao,
        "tempo_treino_s": tempo_treino,
        "tempo_teste_s": tempo_teste,
        "tempo_teste_por_amostra_ms": 1000 * tempo_teste / len(y_teste)
    })

    for classe in classes:
        mascara = y_teste == classe
        n_classe = int(np.count_nonzero(mascara))
        acertos_classe = int(np.count_nonzero(previstos[mascara] == classe))
        individuais.append({
            "treino_pct": proporcao,
            "teste_pct": 100 - proporcao,
            "rodada": rodada,
            "modelo": modelo,
            "classe": classe,
            "n_teste": n_classe,
            "acertos": acertos_classe,
            "acuracia_classe": acertos_classe / n_classe
        })


def executar(X, y):
    classes = np.unique(y)
    registros = []
    individuais = []
    validacoes = []

    for proporcao in PROPORCOES:
        print(f"\nTreino {proporcao}% | Teste {100 - proporcao}%", flush=True)

        for rodada in range(1, RODADAS + 1):
            semente = SEMENTE_BASE + proporcao * 1000 + rodada
            treino, teste = dividir_estratificado(
                y,
                proporcao / 100,
                semente
            )

            X_externo = X[treino]
            y_externo = y[treino]
            X_teste = X[teste]
            y_teste = y[teste]

            interno, validacao = dividir_estratificado(
                y_externo,
                FRACAO_TREINO_INTERNO,
                semente + 999983
            )

            X_interno, X_validacao = padronizar(
                X_externo[interno],
                X_externo[validacao]
            )

            inicio_validacao = perf_counter()
            previsoes_validacao = prever_knn(
                X_interno,
                y_externo[interno],
                X_validacao,
                CANDIDATOS_K,
                classes
            )
            tempo_validacao = perf_counter() - inicio_validacao

            acuracias_k = {
                k: float(np.mean(previsoes_validacao[k] == y_externo[validacao]))
                for k in CANDIDATOS_K
            }

            melhor_k = max(
                CANDIDATOS_K,
                key=lambda k: (acuracias_k[k], -k)
            )

            for k in CANDIDATOS_K:
                validacoes.append({
                    "treino_pct": proporcao,
                    "rodada": rodada,
                    "k": k,
                    "acuracia_validacao": acuracias_k[k],
                    "selecionado": k == melhor_k
                })

            X_treino_padronizado, X_teste_padronizado = padronizar(
                X_externo,
                X_teste
            )

            inicio = perf_counter()
            X_knn = X_treino_padronizado.copy()
            y_knn = y_externo.copy()
            tempo_treino_knn = perf_counter() - inicio

            inicio = perf_counter()
            previstos_knn = prever_knn(
                X_knn,
                y_knn,
                X_teste_padronizado,
                (melhor_k,),
                classes
            )[melhor_k]
            tempo_teste_knn = perf_counter() - inicio

            registrar_resultado(
                registros,
                individuais,
                proporcao,
                rodada,
                semente,
                "kNN",
                y_teste,
                previstos_knn,
                tempo_treino_knn,
                tempo_teste_knn,
                tempo_validacao,
                melhor_k,
                acuracias_k[melhor_k],
                classes
            )

            inicio = perf_counter()
            centroides = ajustar_dmc(
                X_treino_padronizado,
                y_externo,
                classes
            )
            tempo_treino_dmc = perf_counter() - inicio

            inicio = perf_counter()
            previstos_dmc = prever_dmc(
                X_teste_padronizado,
                centroides,
                classes
            )
            tempo_teste_dmc = perf_counter() - inicio

            registrar_resultado(
                registros,
                individuais,
                proporcao,
                rodada,
                semente,
                "DEMC",
                y_teste,
                previstos_dmc,
                tempo_treino_dmc,
                tempo_teste_dmc,
                0.0,
                None,
                None,
                classes
            )

            if rodada % 20 == 0:
                print(f"  Rodadas concluídas: {rodada}/{RODADAS}", flush=True)

    return (
        pd.DataFrame(registros),
        pd.DataFrame(individuais),
        pd.DataFrame(validacoes)
    )


def salvar_resultados(rodadas, individuais, validacoes):
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    globais = rodadas.groupby(
        ["treino_pct", "teste_pct", "modelo"],
        as_index=False
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
        acuracia_mediana=("acuracia", "median"),
        acuracia_minima=("acuracia", "min"),
        acuracia_maxima=("acuracia", "max"),
        tempo_validacao_medio_s=("tempo_validacao_s", "mean"),
        tempo_treino_medio_s=("tempo_treino_s", "mean"),
        tempo_teste_medio_s=("tempo_teste_s", "mean"),
        tempo_teste_por_amostra_medio_ms=("tempo_teste_por_amostra_ms", "mean")
    )

    por_classe = individuais.groupby(
        ["treino_pct", "teste_pct", "modelo", "classe"],
        as_index=False
    ).agg(
        rodadas=("acuracia_classe", "size"),
        acuracia_media=("acuracia_classe", "mean"),
        acuracia_desvio=("acuracia_classe", "std"),
        acuracia_mediana=("acuracia_classe", "median"),
        acuracia_minima=("acuracia_classe", "min"),
        acuracia_maxima=("acuracia_classe", "max"),
        total_testes=("n_teste", "sum"),
        total_acertos=("acertos", "sum")
    )

    frequencia_k = (
        validacoes[validacoes["selecionado"]]
        .groupby(["treino_pct", "k"], as_index=False)
        .size()
        .rename(columns={"size": "rodadas"})
    )

    tabelas = {
        "rodadas.csv": rodadas,
        "desempenho_por_classe_rodadas.csv": individuais,
        "validacao_hiperparametro_k.csv": validacoes,
        "estatisticas_globais.csv": globais,
        "estatisticas_por_classe.csv": por_classe,
        "frequencia_k.csv": frequencia_k
    }

    for nome, tabela in tabelas.items():
        tabela.to_csv(
            DIRETORIO / nome,
            index=False,
            float_format="%.12g"
        )

    figura, eixo = plt.subplots(figsize=(9, 5), layout="constrained")

    for modelo in ("kNN", "DEMC"):
        dados = globais[globais["modelo"] == modelo].sort_values("treino_pct")
        eixo.errorbar(
            dados["treino_pct"],
            100 * dados["acuracia_media"],
            yerr=100 * dados["acuracia_desvio"],
            marker="o",
            capsize=4,
            label=modelo
        )

    eixo.set_xticks(PROPORCOES)
    eixo.set_xlabel("Proporção de treinamento (%)")
    eixo.set_ylabel("Acurácia média (%)")
    eixo.set_title("Classificação por kNN e DEMC")
    eixo.grid(alpha=0.25)
    eixo.legend()
    figura.savefig(DIRETORIO / "acuracia_por_proporcao.png", dpi=220)
    plt.close(figura)

    configuracao = {
        "dataset": "sensor_readings_4.data",
        "instancias": 5456,
        "atributos": 4,
        "classes": 4,
        "proporcoes_externas_treino_pct": list(PROPORCOES),
        "rodadas_por_proporcao": RODADAS,
        "semente_externa": "20261222 + treino_pct * 1000 + rodada",
        "divisao_externa": "estratificada, com alocacao de restos maiores por classe",
        "divisao_interna": "80% para ajuste e 20% para validacao, dentro do treino externo",
        "semente_interna": "semente_externa + 999983",
        "candidatos_k": list(CANDIDATOS_K),
        "criterio_k": "maior acuracia na validacao interna, empate pelo menor k",
        "metricas": "distancia euclidiana apos padronizacao z-score",
        "padronizacao": "ajustada apenas no treinamento aplicavel a cada etapa",
        "reajuste_final": "ajuste em todo o treino externo, teste externo somente para avaliar",
        "comparacao_TC1": "mesmas porcentagens e quantidade de rodadas, sem garantia de mesmos indices",
        "desvio_padrao": "amostral"
    }

    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(configuracao, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return globais, por_classe


def main():
    X, y = carregar_robo()
    print("TC4 - QUESTÃO 2: kNN E DEMC")
    print(f"Instâncias: {len(y)} | Atributos: {X.shape[1]} | Classes: {len(np.unique(y))}")
    print(f"Proporções de treinamento: {PROPORCOES}")
    print(f"Rodadas por proporção: {RODADAS}")
    print(f"Candidatos k: {CANDIDATOS_K}")
    print("Validação: 20% do treinamento externo, sem uso do teste")

    rodadas, individuais, validacoes = executar(X, y)

    if len(rodadas) != 1000 or len(individuais) != 4000 or len(validacoes) != 2500:
        raise ValueError("Quantidade de medições inesperada")

    globais, por_classe = salvar_resultados(rodadas, individuais, validacoes)

    print("\nESTATÍSTICAS GLOBAIS\n")
    for _, linha in globais.sort_values(["treino_pct", "modelo"]).iterrows():
        print(
            f"Treino {int(linha['treino_pct'])}% | {linha['modelo']}: "
            f"acurácia={100 * linha['acuracia_media']:.2f}% "
            f"± {100 * linha['acuracia_desvio']:.2f} p.p. | "
            f"teste={linha['tempo_teste_medio_s']:.6f}s"
        )

    print("\nFREQUÊNCIA DE ESCOLHA DE k\n")
    selecoes = validacoes[validacoes["selecionado"]]
    for proporcao in PROPORCOES:
        dados = selecoes[selecoes["treino_pct"] == proporcao]
        contagens = dados["k"].value_counts().sort_index()
        print(f"Treino {proporcao}%: " + ", ".join(
            f"k={int(k)}: {int(n)}" for k, n in contagens.items()
        ))

    print("\nEtapa kNN e DEMC concluída.")


if __name__ == "__main__":
    main()
