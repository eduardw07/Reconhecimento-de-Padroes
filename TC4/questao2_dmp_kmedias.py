import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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
from questao2_knn_demc import (
    PROPORCOES,
    RODADAS,
    SEMENTE_BASE,
    FRACAO_TREINO_INTERNO,
    dividir_estratificado,
    padronizar,
)


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao2_dmp_kmedias"
REFERENCIA_KNN_DEMC = RAIZ / "resultados" / "questao2_knn_demc" / "rodadas.csv"
REFERENCIA_DMMC = RAIZ / "resultados" / "questao2_dmmc" / "rodadas.csv"
CANDIDATOS_K = (1, 2, 4, 8, 16, 32)
INICIALIZACOES = 2
MAX_ITERACOES = 50
TOLERANCIA = 1e-5
SEMENTE_PROTOTIPOS = 20261224


def distancias_quadradas(X, centros):
    distancias = (
        np.sum(X * X, axis=1)[:, None]
        + np.sum(centros * centros, axis=1)[None, :]
        - 2.0 * (X @ centros.T)
    )
    np.maximum(distancias, 0.0, out=distancias)
    return distancias


def inicializar_kmedias_mais_mais(X, k, gerador):
    n, p = X.shape
    centros = np.empty((k, p), dtype=np.float64)
    escolhidos = np.zeros(n, dtype=bool)
    indice = int(gerador.integers(n))
    centros[0] = X[indice]
    escolhidos[indice] = True
    menor_distancia = np.sum((X - centros[0]) ** 2, axis=1)

    for j in range(1, k):
        pesos = menor_distancia.copy()
        pesos[escolhidos] = 0.0
        total = float(pesos.sum())

        if total <= 0:
            disponiveis = np.flatnonzero(~escolhidos)
            indice = int(gerador.choice(disponiveis))
        else:
            indice = int(gerador.choice(n, p=pesos / total))

        centros[j] = X[indice]
        escolhidos[indice] = True
        novas_distancias = np.sum((X - centros[j]) ** 2, axis=1)
        menor_distancia = np.minimum(menor_distancia, novas_distancias)

    return centros


def ajustar_kmedias(X, k, semente):
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Amostras inválidas para K-médias")
    if not (1 <= k <= len(X)):
        raise ValueError("Quantidade de protótipos incompatível com as amostras")

    if k == 1:
        centro = X.mean(axis=0, keepdims=True)
        inercia = float(np.sum((X - centro) ** 2))
        return centro, inercia, 1, True, 1

    melhor = None

    for reinicio in range(INICIALIZACOES):
        gerador = np.random.default_rng(semente + 1009 * reinicio)
        centros = inicializar_kmedias_mais_mais(X, k, gerador)
        convergiu = False
        iteracoes = 0

        for iteracao in range(1, MAX_ITERACOES + 1):
            distancias = distancias_quadradas(X, centros)
            atribuicoes = np.argmin(distancias, axis=1)
            contagens = np.bincount(atribuicoes, minlength=k)
            somas = np.column_stack([
                np.bincount(atribuicoes, weights=X[:, j], minlength=k)
                for j in range(X.shape[1])
            ])
            novos_centros = centros.copy()
            ocupados = contagens > 0
            novos_centros[ocupados] = (
                somas[ocupados] / contagens[ocupados, None]
            )
            vazios = np.flatnonzero(~ocupados)

            if len(vazios):
                proximidades = distancias[np.arange(len(X)), atribuicoes]
                candidatos = np.argsort(-proximidades, kind="stable")
                selecionados = set()

                for j in vazios:
                    indice = next(
                        int(i) for i in candidatos
                        if int(i) not in selecionados
                    )
                    selecionados.add(indice)
                    novos_centros[j] = X[indice]

            deslocamento = float(np.max(np.linalg.norm(
                novos_centros - centros,
                axis=1,
            )))
            centros = novos_centros
            iteracoes = iteracao

            if deslocamento <= TOLERANCIA and not len(vazios):
                convergiu = True
                break

        distancias_finais = distancias_quadradas(X, centros)
        atribuicoes_finais = np.argmin(distancias_finais, axis=1)
        inercia = float(np.sum(
            distancias_finais[np.arange(len(X)), atribuicoes_finais]
        ))
        utilizados = int(np.unique(atribuicoes_finais).size)
        resultado = (centros.copy(), inercia, iteracoes, convergiu, utilizados)

        if melhor is None or inercia < melhor[1]:
            melhor = resultado

    return melhor


def ajustar_prototipos(X, y, classes, k, semente):
    prototipos = []
    rotulos = []
    diagnosticos = []

    for indice_classe, classe in enumerate(classes):
        dados_classe = X[y == classe]
        centros, inercia, iteracoes, convergiu, utilizados = ajustar_kmedias(
            dados_classe,
            k,
            semente + indice_classe * 1000003,
        )
        prototipos.append(centros)
        rotulos.extend([classe] * k)
        diagnosticos.append({
            "classe": str(classe),
            "n_treino_classe": len(dados_classe),
            "k": k,
            "inercia": inercia,
            "iteracoes": iteracoes,
            "convergiu": convergiu,
            "prototipos_utilizados": utilizados,
        })

    return np.concatenate(prototipos), np.asarray(rotulos), diagnosticos


def prever_dmp(X, prototipos, rotulos):
    distancias = distancias_quadradas(X, prototipos)
    return rotulos[np.argmin(distancias, axis=1)]


def executar(X, y):
    classes = np.unique(y)
    rodadas = []
    individuais = []
    validacoes = []
    diagnosticos = []

    for proporcao in PROPORCOES:
        print(f"\nTreino {proporcao}% | Teste {100 - proporcao}%", flush=True)

        for rodada in range(1, RODADAS + 1):
            semente = SEMENTE_BASE + proporcao * 1000 + rodada
            treino, teste = dividir_estratificado(y, proporcao / 100, semente)
            X_externo, y_externo = X[treino], y[treino]
            X_teste, y_teste = X[teste], y[teste]

            interno, validacao = dividir_estratificado(
                y_externo,
                FRACAO_TREINO_INTERNO,
                semente + 999983,
            )
            X_interno, X_validacao = padronizar(
                X_externo[interno],
                X_externo[validacao],
            )
            y_interno = y_externo[interno]
            y_validacao = y_externo[validacao]
            acuracias_k = {}
            inicio_validacao = perf_counter()

            for k in CANDIDATOS_K:
                inicio = perf_counter()
                prototipos, rotulos, _ = ajustar_prototipos(
                    X_interno,
                    y_interno,
                    classes,
                    k,
                    SEMENTE_PROTOTIPOS + semente * 31 + k * 503,
                )
                tempo_ajuste = perf_counter() - inicio
                inicio = perf_counter()
                previstos = prever_dmp(X_validacao, prototipos, rotulos)
                tempo_predicao = perf_counter() - inicio
                acuracia = float(np.mean(previstos == y_validacao))
                acuracias_k[k] = acuracia

                validacoes.append({
                    "treino_pct": proporcao,
                    "rodada": rodada,
                    "semente": semente,
                    "k_por_classe": k,
                    "acuracia_validacao": acuracia,
                    "tempo_ajuste_s": tempo_ajuste,
                    "tempo_predicao_s": tempo_predicao,
                })

            tempo_validacao = perf_counter() - inicio_validacao
            melhor_k = min(CANDIDATOS_K, key=lambda k: (-acuracias_k[k], k))
            X_treino_padronizado, X_teste_padronizado = padronizar(
                X_externo,
                X_teste,
            )

            inicio = perf_counter()
            prototipos, rotulos, resumo_classe = ajustar_prototipos(
                X_treino_padronizado,
                y_externo,
                classes,
                melhor_k,
                SEMENTE_PROTOTIPOS + semente * 31 + melhor_k * 503 + 7000001,
            )
            tempo_treino = perf_counter() - inicio

            inicio = perf_counter()
            previstos = prever_dmp(X_teste_padronizado, prototipos, rotulos)
            tempo_teste = perf_counter() - inicio

            acertos = int(np.sum(previstos == y_teste))
            rodadas.append({
                "treino_pct": proporcao,
                "teste_pct": 100 - proporcao,
                "rodada": rodada,
                "semente": semente,
                "modelo": "DMP-Kmedias",
                "k_por_classe": melhor_k,
                "prototipos_totais": len(prototipos),
                "acuracia_validacao": acuracias_k[melhor_k],
                "n_treino": len(treino),
                "n_teste": len(teste),
                "acertos": acertos,
                "erros": len(teste) - acertos,
                "acuracia": acertos / len(teste),
                "tempo_validacao_s": tempo_validacao,
                "tempo_treino_s": tempo_treino,
                "tempo_teste_s": tempo_teste,
                "tempo_teste_por_amostra_ms": 1000 * tempo_teste / len(teste),
            })

            for classe in classes:
                mascara = y_teste == classe
                n_classe = int(np.sum(mascara))
                acertos_classe = int(np.sum(previstos[mascara] == classe))
                individuais.append({
                    "treino_pct": proporcao,
                    "teste_pct": 100 - proporcao,
                    "rodada": rodada,
                    "modelo": "DMP-Kmedias",
                    "classe": classe,
                    "n_teste": n_classe,
                    "acertos": acertos_classe,
                    "acuracia_classe": acertos_classe / n_classe,
                })

            for item in resumo_classe:
                diagnosticos.append({
                    "treino_pct": proporcao,
                    "rodada": rodada,
                    "semente": semente,
                    **item,
                })

            if rodada % 20 == 0:
                print(f"  Rodadas concluídas: {rodada}/{RODADAS}", flush=True)

    dados_rodadas = pd.DataFrame(rodadas)
    dados_individuais = pd.DataFrame(individuais)
    dados_validacoes = pd.DataFrame(validacoes)
    dados_diagnosticos = pd.DataFrame(diagnosticos)

    if (
        len(dados_rodadas) != len(PROPORCOES) * RODADAS
        or len(dados_individuais) != len(PROPORCOES) * RODADAS * len(classes)
        or len(dados_validacoes) != len(PROPORCOES) * RODADAS * len(CANDIDATOS_K)
        or len(dados_diagnosticos) != len(PROPORCOES) * RODADAS * len(classes)
    ):
        raise ValueError("Quantidade de registros experimentais incorreta")

    dados_validacoes["selecionado"] = (
        dados_validacoes["k_por_classe"].to_numpy()
        == dados_rodadas["k_por_classe"].repeat(len(CANDIDATOS_K)).to_numpy()
    )

    return dados_rodadas, dados_individuais, dados_validacoes, dados_diagnosticos


def calcular_resumos(rodadas, individuais, validacoes):
    globais = rodadas.groupby(
        ["treino_pct", "teste_pct", "modelo"],
        as_index=False,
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
        tempo_teste_por_amostra_medio_ms=("tempo_teste_por_amostra_ms", "mean"),
    )

    por_classe = individuais.groupby(
        ["treino_pct", "teste_pct", "modelo", "classe"],
        as_index=False,
    ).agg(
        rodadas=("acuracia_classe", "size"),
        acuracia_media=("acuracia_classe", "mean"),
        acuracia_desvio=("acuracia_classe", "std"),
        total_testes=("n_teste", "sum"),
        total_acertos=("acertos", "sum"),
    )

    frequencias = (
        validacoes[validacoes["selecionado"]]
        .groupby(["treino_pct", "k_por_classe"], as_index=False)
        .size()
        .rename(columns={"size": "rodadas"})
    )

    return globais, por_classe, frequencias


def comparar_referencias(rodadas):
    chaves = ["treino_pct", "teste_pct", "rodada", "semente", "n_teste"]
    conjuntos = []

    for caminho, esperados in [
        (REFERENCIA_KNN_DEMC, {"kNN", "DEMC"}),
        (REFERENCIA_DMMC, {"DMMC"}),
    ]:
        if not caminho.is_file():
            raise FileNotFoundError(f"Resultados anteriores não encontrados: {caminho}")

        tabela = pd.read_csv(caminho)

        if set(tabela["modelo"]) != esperados:
            raise ValueError(f"Classificadores divergentes em {caminho.name}")

        conjuntos.append(tabela[chaves + ["modelo", "acuracia"]])

    referencia = pd.concat(conjuntos, ignore_index=True)
    pareados = referencia.merge(
        rodadas[chaves + ["acuracia"]],
        on=chaves,
        how="left",
        validate="many_to_one",
        suffixes=("_referencia", "_dmp_kmedias"),
    )

    if len(pareados) != 3 * len(rodadas) or pareados["acuracia_dmp_kmedias"].isna().any():
        raise ValueError("As divisões externas não correspondem às referências")

    pareados["diferenca_dmp_kmedias_pp"] = 100 * (
        pareados["acuracia_dmp_kmedias"] - pareados["acuracia_referencia"]
    )

    resumo = pareados.groupby(
        ["treino_pct", "modelo"], as_index=False,
    ).agg(
        rodadas=("diferenca_dmp_kmedias_pp", "size"),
        diferenca_media_pp=("diferenca_dmp_kmedias_pp", "mean"),
        diferenca_desvio_pp=("diferenca_dmp_kmedias_pp", "std"),
    )

    todos = pd.concat([
        referencia.rename(columns={"acuracia": "acuracia"})[
            ["treino_pct", "modelo", "acuracia"]
        ],
        rodadas[["treino_pct", "modelo", "acuracia"]],
    ], ignore_index=True)

    conjunto = todos.groupby(
        ["treino_pct", "modelo"], as_index=False,
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
    )

    return pareados, resumo, conjunto


def gerar_graficos(globais, frequencias, comparativo):
    figura, eixo = plt.subplots(figsize=(9, 5.2), layout="constrained")

    for nome in ("kNN", "DEMC", "DMMC", "DMP-Kmedias"):
        tabela = comparativo[comparativo["modelo"] == nome].sort_values("treino_pct")
        eixo.errorbar(
            tabela["treino_pct"],
            100 * tabela["acuracia_media"],
            yerr=100 * tabela["acuracia_desvio"],
            marker="o",
            capsize=4,
            label=nome,
        )

    eixo.set_xticks(PROPORCOES)
    eixo.set_xlabel("Proporção de treinamento (%)")
    eixo.set_ylabel("Acurácia média (%)")
    eixo.set_title("Comparação pareada de quatro classificadores")
    eixo.grid(alpha=0.25)
    eixo.legend()
    figura.savefig(DIRETORIO / "acuracia_quatro_classificadores.png", dpi=220)
    plt.close(figura)

    tabela = frequencias.pivot_table(
        index="treino_pct",
        columns="k_por_classe",
        values="rodadas",
        fill_value=0,
    ).reindex(index=PROPORCOES, columns=CANDIDATOS_K, fill_value=0)

    figura, eixo = plt.subplots(figsize=(9, 5.2), layout="constrained")
    x = np.arange(len(PROPORCOES))
    inicio = np.zeros(len(PROPORCOES))

    for k in CANDIDATOS_K:
        alturas = tabela[k].to_numpy(dtype=float)
        eixo.bar(x, alturas, bottom=inicio, label=f"K={k}")
        inicio += alturas

    eixo.set_xticks(x, [f"{p}%" for p in PROPORCOES])
    eixo.set_xlabel("Proporção de treinamento")
    eixo.set_ylabel("Rodadas")
    eixo.set_title("Frequência dos protótipos por classe selecionados")
    eixo.legend(title="Protótipos por classe", ncol=5)
    figura.savefig(DIRETORIO / "frequencia_prototipos.png", dpi=220)
    plt.close(figura)



def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)
    X, y = carregar_robo()

    print("TC4 - QUESTÃO 2: DMP POR K-MÉDIAS")
    print(f"Instâncias: {len(y)} | Atributos: {X.shape[1]} | Classes: {len(np.unique(y))}")
    print(f"Proporções de treinamento: {PROPORCOES}")
    print(f"Rodadas por proporção: {RODADAS}")
    print(f"Candidatos de protótipos por classe: {CANDIDATOS_K}")
    print(f"Inicializações: {INICIALIZACOES} | Iterações máximas: {MAX_ITERACOES}")
    print("Validação interna: 20% do treinamento externo")

    rodadas, individuais, validacoes, diagnosticos = executar(X, y)
    globais, por_classe, frequencias = calcular_resumos(
        rodadas, individuais, validacoes,
    )
    pareadas, diferencas, quatro = comparar_referencias(rodadas)

    tabelas = {
        "rodadas.csv": rodadas,
        "desempenho_por_classe_rodadas.csv": individuais,
        "validacao_prototipos.csv": validacoes,
        "diagnostico_prototipos.csv": diagnosticos,
        "estatisticas_globais.csv": globais,
        "estatisticas_por_classe.csv": por_classe,
        "frequencia_prototipos.csv": frequencias,
        "comparacao_pareada.csv": pareadas,
        "resumo_comparacao_pareada.csv": diferencas,
        "estatisticas_quatro_classificadores.csv": quatro,
    }

    for nome, tabela in tabelas.items():
        tabela.to_csv(DIRETORIO / nome, index=False, float_format="%.12g")

    gerar_graficos(globais, frequencias, quatro)

    configuracao = {
        "dataset": "sensor_readings_4.data",
        "instancias": len(y),
        "atributos": X.shape[1],
        "classes": len(np.unique(y)),
        "proporcoes_externas_treino_pct": list(PROPORCOES),
        "rodadas_por_proporcao": RODADAS,
        "semente_externa": "20261222 + treino_pct * 1000 + rodada",
        "semente_interna": "semente_externa + 999983",
        "fracao_treino_interno": FRACAO_TREINO_INTERNO,
        "candidatos_prototipos_por_classe": list(CANDIDATOS_K),
        "inicializacao": "K-médias++ dentro de cada classe",
        "reinicios_por_classe": INICIALIZACOES,
        "maximo_iteracoes": MAX_ITERACOES,
        "tolerancia_deslocamento": TOLERANCIA,
        "semente_prototipos": SEMENTE_PROTOTIPOS,
        "criterio_prototipos": "maior acurácia de validação, desempate pelo menor K",
        "distancia": "euclidiana quadrática ao protótipo mais próximo",
        "padronizacao": "Z-score ajustado apenas no treino de cada etapa",
        "treinamento": "K-médias independente em cada classe, seleção da menor inércia",
        "comparacao": "mesmas divisões externas de kNN, DEMC e DMMC",
        "desvio_padrao": "amostral",
    }

    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(configuracao, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nESTATÍSTICAS GLOBAIS\n")
    for _, linha in globais.sort_values("treino_pct").iterrows():
        print(
            f"Treino {int(linha['treino_pct'])}% | DMP-Kmedias: "
            f"acurácia={100 * linha['acuracia_media']:.2f}% "
            f"± {100 * linha['acuracia_desvio']:.2f} p.p. | "
            f"treino={linha['tempo_treino_medio_s']:.6f}s | "
            f"teste={linha['tempo_teste_medio_s']:.6f}s"
        )

    print("\nFREQUÊNCIA DE ESCOLHA DE PROTÓTIPOS POR CLASSE\n")
    for proporcao in PROPORCOES:
        tabela = frequencias[frequencias["treino_pct"] == proporcao]
        print(
            f"Treino {proporcao}%: "
            + ", ".join(
                f"K={int(linha['k_por_classe'])}: {int(linha['rodadas'])}"
                for _, linha in tabela.sort_values("k_por_classe").iterrows()
            )
        )

    print("\nCONVERGÊNCIA\n")
    print(
        f"Modelos por classe convergidos: "
        f"{int(diagnosticos['convergiu'].sum())}/{len(diagnosticos)}"
    )
    print(
        f"Protótipos efetivamente utilizados: "
        f"{int(diagnosticos['prototipos_utilizados'].sum())}/"
        f"{int(diagnosticos['k'].sum())}"
    )

    print("\nEtapa DMP por K-médias concluída.")


if __name__ == "__main__":
    main()
