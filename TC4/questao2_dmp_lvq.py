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
from questao2_dmp_kmedias import (
    inicializar_kmedias_mais_mais,
    distancias_quadradas,
)

try:
    from numba import njit
    NUMBA_DISPONIVEL = True
except ImportError:
    NUMBA_DISPONIVEL = False


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao2_dmp_lvq"
REFERENCIAS = (
    (RAIZ / "resultados" / "questao2_knn_demc" / "rodadas.csv", {"kNN", "DEMC"}),
    (RAIZ / "resultados" / "questao2_dmmc" / "rodadas.csv", {"DMMC"}),
    (RAIZ / "resultados" / "questao2_dmp_kmedias" / "rodadas.csv", {"DMP-Kmedias"}),
)
CANDIDATOS_K = (1, 2, 4, 8, 16, 32)
CANDIDATOS_EPOCAS = (5, 10, 20, 30)
EPOCAS_MAXIMAS = max(CANDIDATOS_EPOCAS)
TAXA_INICIAL = 0.08
TAXA_FINAL = 0.008
SEMENTE_LVQ = 20261225


def atualizacao_python(prototipos, rotulos, X, y_codificado, ordem, taxa):
    for indice in ordem:
        diferencas = prototipos - X[indice]
        distancias = np.einsum("ij,ij->i", diferencas, diferencas)
        vencedor = int(np.argmin(distancias))
        direcao = 1.0 if rotulos[vencedor] == y_codificado[indice] else -1.0
        prototipos[vencedor] += direcao * taxa * (X[indice] - prototipos[vencedor])


def atualizacao_numerica(prototipos, rotulos, X, y_codificado, ordem, taxa):
    for a in range(len(ordem)):
        indice = ordem[a]
        vencedor = 0
        menor_distancia = 1e300
        for j in range(prototipos.shape[0]):
            distancia = 0.0
            for coluna in range(prototipos.shape[1]):
                diferenca = X[indice, coluna] - prototipos[j, coluna]
                distancia += diferenca * diferenca
            if distancia < menor_distancia:
                menor_distancia = distancia
                vencedor = j
        direcao = 1.0 if rotulos[vencedor] == y_codificado[indice] else -1.0
        for coluna in range(prototipos.shape[1]):
            prototipos[vencedor, coluna] += (
                direcao * taxa * (X[indice, coluna] - prototipos[vencedor, coluna])
            )


if NUMBA_DISPONIVEL:
    atualizar_epoca = njit(cache=True)(atualizacao_numerica)
else:
    atualizar_epoca = atualizacao_python


def preparar_motor():
    if NUMBA_DISPONIVEL:
        atualizar_epoca(
            np.zeros((1, 4), dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.zeros((1, 4), dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.array([0], dtype=np.int64),
            0.01,
        )


def inicializar_lvq(X, y, classes, k, semente):
    gerador = np.random.default_rng(semente)
    prototipos = []
    rotulos = []
    for indice_classe, classe in enumerate(classes):
        subconjunto = X[y == classe]
        if len(subconjunto) < k:
            raise ValueError(f"K={k} excede as amostras da classe {classe}")
        centros = inicializar_kmedias_mais_mais(subconjunto, k, gerador)
        prototipos.append(centros)
        rotulos.extend([indice_classe] * k)
    return (
        np.ascontiguousarray(np.concatenate(prototipos), dtype=np.float64),
        np.asarray(rotulos, dtype=np.int64),
    )


def prever_lvq(X, prototipos, rotulos, classes):
    distancias = distancias_quadradas(X, prototipos)
    vencedores = np.argmin(distancias, axis=1)
    return classes[rotulos[vencedores]]


def treinar_lvq(X, y, classes, k, semente, max_epocas, X_validacao=None, y_validacao=None):
    prototipos, rotulos = inicializar_lvq(X, y, classes, k, semente)
    y_codificado = np.searchsorted(classes, y).astype(np.int64)
    gerador = np.random.default_rng(semente + 770003)
    registros = []

    for epoca in range(1, max_epocas + 1):
        progresso = (epoca - 1) / max(1, EPOCAS_MAXIMAS - 1)
        taxa = TAXA_INICIAL + (TAXA_FINAL - TAXA_INICIAL) * progresso
        ordem = gerador.permutation(len(y)).astype(np.int64)
        atualizar_epoca(prototipos, rotulos, X, y_codificado, ordem, float(taxa))

        if X_validacao is not None and epoca in CANDIDATOS_EPOCAS:
            previstos = prever_lvq(X_validacao, prototipos, rotulos, classes)
            registros.append({
                "k_por_classe": k,
                "epocas": epoca,
                "acuracia_validacao": float(np.mean(previstos == y_validacao)),
                "taxa_aprendizado_final": float(taxa),
            })

        if not np.isfinite(prototipos).all():
            raise ValueError("Treinamento LVQ produziu protótipos inválidos")

    return prototipos, rotulos, registros


def executar(X, y):
    classes = np.unique(y)
    rodadas = []
    por_classe = []
    validacoes = []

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
                X_externo[interno], X_externo[validacao]
            )
            y_interno = y_externo[interno]
            y_validacao = y_externo[validacao]

            inicio_validacao = perf_counter()
            avaliacoes = []
            for k in CANDIDATOS_K:
                inicio = perf_counter()
                _, _, resultados = treinar_lvq(
                    X_interno,
                    y_interno,
                    classes,
                    k,
                    SEMENTE_LVQ + semente * 31 + k * 503,
                    EPOCAS_MAXIMAS,
                    X_validacao,
                    y_validacao,
                )
                duracao = perf_counter() - inicio
                for item in resultados:
                    avaliacoes.append({
                        "treino_pct": proporcao,
                        "rodada": rodada,
                        "semente": semente,
                        "tempo_treino_completo_candidato_s": duracao,
                        **item,
                    })

            tempo_validacao = perf_counter() - inicio_validacao
            melhor = min(
                avaliacoes,
                key=lambda item: (
                    -item["acuracia_validacao"],
                    item["k_por_classe"],
                    item["epocas"],
                ),
            )
            k_escolhido = int(melhor["k_por_classe"])
            epocas_escolhidas = int(melhor["epocas"])

            for item in avaliacoes:
                item["selecionado"] = (
                    item["k_por_classe"] == k_escolhido
                    and item["epocas"] == epocas_escolhidas
                )
            validacoes.extend(avaliacoes)

            X_treino_padronizado, X_teste_padronizado = padronizar(
                X_externo, X_teste
            )
            inicio = perf_counter()
            prototipos, rotulos, _ = treinar_lvq(
                X_treino_padronizado,
                y_externo,
                classes,
                k_escolhido,
                SEMENTE_LVQ + semente * 31 + k_escolhido * 503 + 7000001,
                epocas_escolhidas,
            )
            tempo_treino = perf_counter() - inicio

            inicio = perf_counter()
            previstos = prever_lvq(X_teste_padronizado, prototipos, rotulos, classes)
            tempo_teste = perf_counter() - inicio

            acertos = int(np.count_nonzero(previstos == y_teste))
            rodadas.append({
                "treino_pct": proporcao,
                "teste_pct": 100 - proporcao,
                "rodada": rodada,
                "semente": semente,
                "modelo": "DMP-LVQ",
                "k_por_classe": k_escolhido,
                "epocas": epocas_escolhidas,
                "prototipos_totais": len(prototipos),
                "acuracia_validacao": melhor["acuracia_validacao"],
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
                n_classe = int(np.count_nonzero(mascara))
                acertos_classe = int(np.count_nonzero(previstos[mascara] == classe))
                por_classe.append({
                    "treino_pct": proporcao,
                    "teste_pct": 100 - proporcao,
                    "rodada": rodada,
                    "modelo": "DMP-LVQ",
                    "classe": classe,
                    "n_teste": n_classe,
                    "acertos": acertos_classe,
                    "acuracia_classe": acertos_classe / n_classe,
                })

            if rodada % 20 == 0:
                print(f"  Rodadas concluídas: {rodada}/{RODADAS}", flush=True)

    tabelas = (
        pd.DataFrame(rodadas),
        pd.DataFrame(por_classe),
        pd.DataFrame(validacoes),
    )
    esperado = len(PROPORCOES) * RODADAS
    if (len(tabelas[0]), len(tabelas[1]), len(tabelas[2])) != (
        esperado,
        esperado * len(classes),
        esperado * len(CANDIDATOS_K) * len(CANDIDATOS_EPOCAS),
    ):
        raise ValueError("Quantidade de avaliações inesperada")
    if int(tabelas[2]["selecionado"].sum()) != esperado:
        raise ValueError("Cada rodada deve selecionar um único hiperparâmetro")

    return tabelas


def estatisticas(rodadas, individuais, validacoes):
    globais = rodadas.groupby(
        ["treino_pct", "teste_pct", "modelo"], as_index=False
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
    classes = individuais.groupby(
        ["treino_pct", "teste_pct", "modelo", "classe"], as_index=False
    ).agg(
        rodadas=("acuracia_classe", "size"),
        acuracia_media=("acuracia_classe", "mean"),
        acuracia_desvio=("acuracia_classe", "std"),
        total_testes=("n_teste", "sum"),
        total_acertos=("acertos", "sum"),
    )
    frequencias = validacoes[validacoes["selecionado"]].groupby(
        ["treino_pct", "k_por_classe", "epocas"], as_index=False
    ).size().rename(columns={"size": "rodadas"})
    return globais, classes, frequencias


def comparar_referencias(rodadas):
    chaves = ["treino_pct", "teste_pct", "rodada", "semente", "n_teste"]
    partes = []
    for caminho, esperados in REFERENCIAS:
        if not caminho.is_file():
            raise FileNotFoundError(f"Resultado anterior não encontrado: {caminho}")
        tabela = pd.read_csv(caminho)
        if set(tabela["modelo"]) != esperados:
            raise ValueError(f"Modelos inesperados em {caminho}")
        partes.append(tabela[chaves + ["modelo", "acuracia"]])

    referencias = pd.concat(partes, ignore_index=True)
    pareadas = referencias.merge(
        rodadas[chaves + ["acuracia"]],
        on=chaves,
        how="left",
        validate="many_to_one",
        suffixes=("_referencia", "_dmp_lvq"),
    )
    if len(pareadas) != 4 * len(rodadas) or pareadas["acuracia_dmp_lvq"].isna().any():
        raise ValueError("As divisões externas não correspondem às referências")
    pareadas["diferenca_lvq_pp"] = 100 * (
        pareadas["acuracia_dmp_lvq"] - pareadas["acuracia_referencia"]
    )
    diferencas = pareadas.groupby(
        ["treino_pct", "modelo"], as_index=False
    ).agg(
        rodadas=("diferenca_lvq_pp", "size"),
        diferenca_media_pp=("diferenca_lvq_pp", "mean"),
        diferenca_desvio_pp=("diferenca_lvq_pp", "std"),
    )
    cinco = pd.concat([
        referencias[["treino_pct", "modelo", "acuracia"]],
        rodadas[["treino_pct", "modelo", "acuracia"]],
    ], ignore_index=True).groupby(
        ["treino_pct", "modelo"], as_index=False
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
    )
    return pareadas, diferencas, cinco


def gerar_graficos(cinco, frequencias, validacoes):
    figura, eixo = plt.subplots(figsize=(9.5, 5.6), layout="constrained")
    for nome in ("kNN", "DEMC", "DMMC", "DMP-Kmedias", "DMP-LVQ"):
        dados = cinco[cinco["modelo"] == nome].sort_values("treino_pct")
        eixo.errorbar(
            dados["treino_pct"], 100 * dados["acuracia_media"],
            yerr=100 * dados["acuracia_desvio"],
            marker="o", capsize=3, linewidth=1.8, label=nome,
        )
    eixo.set_xticks(PROPORCOES)
    eixo.set_xlabel("Proporção de treinamento (%)")
    eixo.set_ylabel("Acurácia média (%)")
    eixo.set_title("Comparação pareada dos cinco classificadores")
    eixo.grid(alpha=0.25)
    eixo.legend()
    figura.savefig(DIRETORIO / "acuracia_cinco_classificadores.png", dpi=220)
    plt.close(figura)

    figura, eixos = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    for eixo, coluna, candidatos, rotulo in (
        (eixos[0], "k_por_classe", CANDIDATOS_K, "Protótipos por classe"),
        (eixos[1], "epocas", CANDIDATOS_EPOCAS, "Épocas"),
    ):
        tabela = (
            frequencias.groupby(["treino_pct", coluna])["rodadas"]
            .sum()
            .unstack(fill_value=0)
            .reindex(index=PROPORCOES, columns=candidatos, fill_value=0)
        )
        inicio = np.zeros(len(PROPORCOES))
        for candidato in candidatos:
            alturas = tabela[candidato].to_numpy(dtype=float)
            eixo.bar(np.arange(len(PROPORCOES)), alturas, bottom=inicio, label=str(candidato))
            inicio += alturas
        eixo.set_xticks(range(len(PROPORCOES)), [f"{p}%" for p in PROPORCOES])
        eixo.set_xlabel("Treinamento externo")
        eixo.set_ylabel("Rodadas")
        eixo.set_title(f"Frequência de {rotulo.lower()}")
        eixo.legend(title=rotulo, ncol=2)
    figura.savefig(DIRETORIO / "frequencia_hiperparametros.png", dpi=220)
    plt.close(figura)

    tabela = validacoes.groupby(
        ["k_por_classe", "epocas"], as_index=False
    )["acuracia_validacao"].mean().pivot(
        index="k_por_classe", columns="epocas", values="acuracia_validacao"
    ).reindex(index=CANDIDATOS_K, columns=CANDIDATOS_EPOCAS)
    figura, eixo = plt.subplots(figsize=(8, 5.2), layout="constrained")
    imagem = eixo.imshow(tabela.to_numpy() * 100, aspect="auto", cmap="viridis")
    eixo.set_xticks(range(len(CANDIDATOS_EPOCAS)), CANDIDATOS_EPOCAS)
    eixo.set_yticks(range(len(CANDIDATOS_K)), CANDIDATOS_K)
    eixo.set_xlabel("Épocas de treinamento")
    eixo.set_ylabel("Protótipos por classe")
    eixo.set_title("Acurácia média de validação do LVQ (%)")
    figura.colorbar(imagem, ax=eixo, label="Acurácia (%)")
    figura.savefig(DIRETORIO / "mapa_validacao_lvq.png", dpi=220)
    plt.close(figura)


def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)
    X, y = carregar_robo()
    preparar_motor()

    print("TC4 - QUESTÃO 2: DMP POR LVQ")
    print(f"Instâncias: {len(y)} | Atributos: {X.shape[1]} | Classes: {len(np.unique(y))}")
    print(f"Proporções de treinamento: {PROPORCOES}")
    print(f"Rodadas por proporção: {RODADAS}")
    print(f"Candidatos de protótipos por classe: {CANDIDATOS_K}")
    print(f"Candidatos de épocas: {CANDIDATOS_EPOCAS}")
    print(f"Taxa de aprendizado: {TAXA_INICIAL} até {TAXA_FINAL}")
    print(f"Aceleração Numba: {NUMBA_DISPONIVEL}")
    print("Validação interna: 20% do treinamento externo")

    rodadas, individuais, validacoes = executar(X, y)
    globais, classes, frequencias = estatisticas(rodadas, individuais, validacoes)
    pareadas, diferencas, cinco = comparar_referencias(rodadas)

    tabelas = {
        "rodadas.csv": rodadas,
        "desempenho_por_classe_rodadas.csv": individuais,
        "validacao_hiperparametros.csv": validacoes,
        "estatisticas_globais.csv": globais,
        "estatisticas_por_classe.csv": classes,
        "frequencia_prototipos_epocas.csv": frequencias,
        "comparacao_pareada.csv": pareadas,
        "resumo_comparacao_pareada.csv": diferencas,
        "estatisticas_cinco_classificadores.csv": cinco,
    }
    for nome, tabela in tabelas.items():
        tabela.to_csv(DIRETORIO / nome, index=False, float_format="%.12g")
    gerar_graficos(cinco, frequencias, validacoes)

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
        "candidatos_epocas": list(CANDIDATOS_EPOCAS),
        "taxa_inicial": TAXA_INICIAL,
        "taxa_final": TAXA_FINAL,
        "tipo_lvq": "LVQ1 supervisionado, atualização sequencial do protótipo mais próximo",
        "atualizacao": "aproxima se rótulo correto, afasta caso contrário",
        "inicializacao": "K-médias++ por classe, sem executar agrupamento K-médias",
        "criterio_hiperparametros": "maior acurácia de validação; desempate menor K e menor número de épocas",
        "distancia": "euclidiana quadrática ao protótipo mais próximo",
        "padronizacao": "Z-score calculado somente no treino de cada etapa",
        "numba_disponivel": NUMBA_DISPONIVEL,
        "desvio_padrao": "amostral",
        "comparacao": "mesmas divisões externas e internas dos quatro classificadores anteriores",
    }
    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(configuracao, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nESTATÍSTICAS GLOBAIS\n")
    for _, linha in globais.sort_values("treino_pct").iterrows():
        print(
            f"Treino {int(linha['treino_pct'])}% | DMP-LVQ: "
            f"acurácia={100 * linha['acuracia_media']:.2f}% "
            f"± {100 * linha['acuracia_desvio']:.2f} p.p. | "
            f"treino={linha['tempo_treino_medio_s']:.6f}s | "
            f"teste={linha['tempo_teste_medio_s']:.6f}s"
        )

    print("\nFREQUÊNCIA DE ESCOLHA DE PROTÓTIPOS E ÉPOCAS\n")
    for proporcao in PROPORCOES:
        tabela = frequencias[frequencias["treino_pct"] == proporcao]
        print(f"Treino {proporcao}%:")
        print("  Protótipos: " + ", ".join(
            f"K={k}: {int(tabela.loc[tabela['k_por_classe'] == k, 'rodadas'].sum())}"
            for k in CANDIDATOS_K
        ))
        print("  Épocas: " + ", ".join(
            f"E={epoca}: {int(tabela.loc[tabela['epocas'] == epoca, 'rodadas'].sum())}"
            for epoca in CANDIDATOS_EPOCAS
        ))

    print(f"Total de avaliações finais: {len(rodadas)}")
    print(f"Total de avaliações de validação: {len(validacoes)}")
    print("Etapa DMP por LVQ concluída.")


if __name__ == "__main__":
    main()
