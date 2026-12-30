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
DIRETORIO = RAIZ / "resultados" / "questao2_dmmc"
REFERENCIA = RAIZ / "resultados" / "questao2_knn_demc" / "rodadas.csv"
CANDIDATOS_ALPHA = (0.0, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.2)


def estimar_covariancias(X, y, classes):
    medias = []
    covariancias = []
    quantidades = []

    for classe in classes:
        dados_classe = X[y == classe]

        if len(dados_classe) <= X.shape[1]:
            raise ValueError(f"Amostras insuficientes na classe {classe}")

        media = dados_classe.mean(axis=0)
        centralizados = dados_classe - media
        covariancia = centralizados.T @ centralizados / len(dados_classe)
        covariancia = (covariancia + covariancia.T) / 2

        medias.append(media)
        covariancias.append(covariancia)
        quantidades.append(len(dados_classe))

    return (
        np.stack(medias),
        np.stack(covariancias),
        np.asarray(quantidades),
    )


def preparar_modelo(medias, covariancias, alpha):
    dimensao = covariancias.shape[1]
    identidade = np.eye(dimensao)
    inversas = []
    diagnosticos = []

    for covariancia in covariancias:
        escala = np.trace(covariancia) / dimensao
        regularizada = (
            (1.0 - alpha) * covariancia
            + alpha * escala * identidade
        )
        regularizada = (regularizada + regularizada.T) / 2

        valores_originais = np.linalg.svd(covariancia, compute_uv=False)
        valores_regulares = np.linalg.svd(regularizada, compute_uv=False)

        maior_original = float(valores_originais[0])
        menor_original = float(valores_originais[-1])
        maior_regular = float(valores_regulares[0])
        menor_regular = float(valores_regulares[-1])

        posto_original = int(np.sum(
            valores_originais > maior_original * dimensao * np.finfo(float).eps
        ))
        posto_regular = int(np.sum(
            valores_regulares > maior_regular * dimensao * np.finfo(float).eps
        ))

        usar_pseudoinversa = (
            maior_regular <= 0
            or menor_regular <= maior_regular * 1e-12
        )

        inversa = (
            np.linalg.pinv(regularizada, rcond=1e-12)
            if usar_pseudoinversa
            else np.linalg.inv(regularizada)
        )

        inversas.append(inversa)
        diagnosticos.append({
            "posto_original": posto_original,
            "posto_regularizado": posto_regular,
            "condicionamento_original": (
                maior_original / menor_original
                if menor_original > 0 else float("inf")
            ),
            "condicionamento_regularizado": (
                maior_regular / menor_regular
                if menor_regular > 0 else float("inf")
            ),
            "menor_singular_original": menor_original,
            "menor_singular_regularizado": menor_regular,
            "pseudoinversa_utilizada": bool(usar_pseudoinversa),
        })

    return medias, np.stack(inversas), diagnosticos


def prever_dmmc(X, modelo, classes):
    medias, inversas, _ = modelo
    distancias = np.empty((len(X), len(classes)), dtype=np.float64)

    for indice in range(len(classes)):
        diferencas = X - medias[indice]
        valores = np.einsum(
            "ni,ij,nj->n",
            diferencas,
            inversas[indice],
            diferencas,
            optimize=True,
        )
        distancias[:, indice] = np.maximum(valores, 0.0)

    if not np.isfinite(distancias).all():
        raise ValueError("Foram encontradas distâncias inválidas")

    return classes[np.argmin(distancias, axis=1)]


def executar(X, y):
    classes = np.unique(y)
    registros = []
    individuais = []
    validacoes = []
    diagnosticos = []

    for proporcao in PROPORCOES:
        print(f"\nTreino {proporcao}% | Teste {100 - proporcao}%", flush=True)

        for rodada in range(1, RODADAS + 1):
            semente = SEMENTE_BASE + proporcao * 1000 + rodada
            treino, teste = dividir_estratificado(y, proporcao / 100, semente)

            X_externo = X[treino]
            y_externo = y[treino]
            X_teste = X[teste]
            y_teste = y[teste]

            interno, validacao = dividir_estratificado(
                y_externo,
                FRACAO_TREINO_INTERNO,
                semente + 999983,
            )

            X_interno, X_validacao = padronizar(
                X_externo[interno],
                X_externo[validacao],
            )

            inicio_validacao = perf_counter()
            medias_internas, covariancias_internas, _ = estimar_covariancias(
                X_interno,
                y_externo[interno],
                classes,
            )

            acuracias_alpha = {}

            for alpha in CANDIDATOS_ALPHA:
                modelo = preparar_modelo(
                    medias_internas,
                    covariancias_internas,
                    alpha,
                )
                previstos = prever_dmmc(X_validacao, modelo, classes)
                acuracias_alpha[alpha] = float(np.mean(
                    previstos == y_externo[validacao]
                ))

            tempo_validacao = perf_counter() - inicio_validacao

            melhor_alpha = min(
                CANDIDATOS_ALPHA,
                key=lambda alpha: (-acuracias_alpha[alpha], alpha),
            )

            for alpha in CANDIDATOS_ALPHA:
                validacoes.append({
                    "treino_pct": proporcao,
                    "rodada": rodada,
                    "semente": semente,
                    "alpha": alpha,
                    "acuracia_validacao": acuracias_alpha[alpha],
                    "selecionado": alpha == melhor_alpha,
                })

            X_treino_padronizado, X_teste_padronizado = padronizar(
                X_externo,
                X_teste,
            )

            inicio_treino = perf_counter()
            medias, covariancias, quantidades = estimar_covariancias(
                X_treino_padronizado,
                y_externo,
                classes,
            )
            modelo_final = preparar_modelo(
                medias,
                covariancias,
                melhor_alpha,
            )
            tempo_treino = perf_counter() - inicio_treino

            inicio_teste = perf_counter()
            previstos = prever_dmmc(X_teste_padronizado, modelo_final, classes)
            tempo_teste = perf_counter() - inicio_teste

            acertos = int(np.sum(previstos == y_teste))
            registros.append({
                "treino_pct": proporcao,
                "teste_pct": 100 - proporcao,
                "rodada": rodada,
                "semente": semente,
                "modelo": "DMMC",
                "alpha_selecionado": melhor_alpha,
                "acuracia_validacao": acuracias_alpha[melhor_alpha],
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

            for indice, classe in enumerate(classes):
                mascara = y_teste == classe
                quantidade_teste = int(np.sum(mascara))
                acertos_classe = int(np.sum(previstos[mascara] == classe))
                individuais.append({
                    "treino_pct": proporcao,
                    "teste_pct": 100 - proporcao,
                    "rodada": rodada,
                    "modelo": "DMMC",
                    "classe": classe,
                    "n_teste": quantidade_teste,
                    "acertos": acertos_classe,
                    "acuracia_classe": acertos_classe / quantidade_teste,
                })

                diagnosticos.append({
                    "treino_pct": proporcao,
                    "rodada": rodada,
                    "classe": classe,
                    "n_treino_classe": int(quantidades[indice]),
                    "alpha_selecionado": melhor_alpha,
                    **modelo_final[2][indice],
                })

            if rodada % 20 == 0:
                print(f"  Rodadas concluídas: {rodada}/{RODADAS}", flush=True)

    return (
        pd.DataFrame(registros),
        pd.DataFrame(individuais),
        pd.DataFrame(validacoes),
        pd.DataFrame(diagnosticos),
    )


def calcular_resumos(rodadas, individuais, validacoes, diagnosticos):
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

    por_classe = individuais.groupby(
        ["treino_pct", "teste_pct", "modelo", "classe"], as_index=False
    ).agg(
        rodadas=("acuracia_classe", "size"),
        acuracia_media=("acuracia_classe", "mean"),
        acuracia_desvio=("acuracia_classe", "std"),
        total_testes=("n_teste", "sum"),
        total_acertos=("acertos", "sum"),
    )

    frequencia = (
        validacoes[validacoes["selecionado"]]
        .groupby(["treino_pct", "alpha"], as_index=False)
        .size()
        .rename(columns={"size": "rodadas"})
    )

    condicoes = diagnosticos.groupby(
        ["treino_pct", "classe"], as_index=False
    ).agg(
        cond_original_mediano=("condicionamento_original", "median"),
        cond_regularizado_mediano=("condicionamento_regularizado", "median"),
        posto_original_minimo=("posto_original", "min"),
        posto_regularizado_minimo=("posto_regularizado", "min"),
        frequencia_pseudoinversa=("pseudoinversa_utilizada", "sum"),
    )

    return globais, por_classe, frequencia, condicoes


def comparar_baselines(rodadas):
    if not REFERENCIA.is_file():
        raise FileNotFoundError(
            f"É necessário manter os resultados anteriores: {REFERENCIA}"
        )

    referencia = pd.read_csv(REFERENCIA)
    esperadas = {"kNN", "DEMC"}

    if set(referencia["modelo"]) != esperadas or len(referencia) != 1000:
        raise ValueError("Arquivo de referência incompleto")

    chaves = ["treino_pct", "teste_pct", "rodada", "semente", "n_teste"]
    pareadas = referencia.merge(
        rodadas[chaves + ["acuracia"]],
        on=chaves,
        how="left",
        validate="many_to_one",
        suffixes=("_referencia", "_dmmc"),
    )

    if pareadas["acuracia_dmmc"].isna().any():
        raise ValueError("As rodadas não correspondem aos resultados anteriores")

    pareadas["diferenca_dmmc_pp"] = 100 * (
        pareadas["acuracia_dmmc"] - pareadas["acuracia_referencia"]
    )

    resumo_pareado = pareadas.groupby(
        ["treino_pct", "modelo"], as_index=False
    ).agg(
        rodadas=("diferenca_dmmc_pp", "size"),
        diferenca_media_pp=("diferenca_dmmc_pp", "mean"),
        diferenca_desvio_pp=("diferenca_dmmc_pp", "std"),
    )

    tres_modelos = pd.concat([
        referencia[["treino_pct", "modelo", "rodada", "acuracia"]],
        rodadas[["treino_pct", "modelo", "rodada", "acuracia"]],
    ], ignore_index=True)

    resumo_tres = tres_modelos.groupby(
        ["treino_pct", "modelo"], as_index=False
    ).agg(
        rodadas=("acuracia", "size"),
        acuracia_media=("acuracia", "mean"),
        acuracia_desvio=("acuracia", "std"),
    )

    return pareadas, resumo_pareado, resumo_tres


def gerar_graficos(resumo_tres, frequencia):
    figura, eixo = plt.subplots(figsize=(9, 5.5), layout="constrained")

    for modelo in ("kNN", "DEMC", "DMMC"):
        tabela = resumo_tres[
            resumo_tres["modelo"] == modelo
        ].sort_values("treino_pct")
        eixo.errorbar(
            tabela["treino_pct"],
            100 * tabela["acuracia_media"],
            yerr=100 * tabela["acuracia_desvio"],
            marker="o",
            capsize=4,
            linewidth=1.7,
            label=modelo,
        )

    eixo.set_xticks(PROPORCOES)
    eixo.set_xlabel("Proporção de treinamento (%)")
    eixo.set_ylabel("Acurácia média (%)")
    eixo.set_title("Classificação: kNN, DEMC e DMMC")
    eixo.grid(alpha=0.25)
    eixo.legend()
    figura.savefig(DIRETORIO / "acuracia_tres_classificadores.png", dpi=220)
    plt.close(figura)

    matriz = frequencia.pivot(
        index="treino_pct",
        columns="alpha",
        values="rodadas",
    ).reindex(index=PROPORCOES, columns=CANDIDATOS_ALPHA).fillna(0)

    figura, eixo = plt.subplots(figsize=(10, 4.8), layout="constrained")
    visual = eixo.imshow(matriz.to_numpy(), cmap="Blues", aspect="auto", vmin=0)
    eixo.set_xticks(range(len(CANDIDATOS_ALPHA)), [f"{a:g}" for a in CANDIDATOS_ALPHA])
    eixo.set_yticks(range(len(PROPORCOES)), [str(p) for p in PROPORCOES])
    eixo.set_xlabel("Intensidade da regularização (alpha)")
    eixo.set_ylabel("Proporção de treinamento (%)")
    eixo.set_title("Frequência de seleção de regularização por validação")
    figura.colorbar(visual, ax=eixo, label="Rodadas")
    figura.savefig(DIRETORIO / "frequencia_regularizacao.png", dpi=220)
    plt.close(figura)



def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)
    X, y = carregar_robo()

    print("TC4 - QUESTÃO 2: DMMC")
    print(f"Instâncias: {len(y)} | Atributos: {X.shape[1]} | Classes: {len(np.unique(y))}")
    print(f"Proporções de treinamento: {PROPORCOES}")
    print(f"Rodadas por proporção: {RODADAS}")
    print(f"Candidatos alpha: {CANDIDATOS_ALPHA}")
    print("Covariância específica por classe e regularização selecionada na validação")

    rodadas, individuais, validacoes, diagnosticos = executar(X, y)

    if not (
        len(rodadas) == 500
        and len(individuais) == 2000
        and len(validacoes) == 3500
        and len(diagnosticos) == 2000
    ):
        raise ValueError("Quantidade de medições inesperada")

    globais, por_classe, frequencia, condicoes = calcular_resumos(
        rodadas, individuais, validacoes, diagnosticos
    )
    pareadas, resumo_pareado, resumo_tres = comparar_baselines(rodadas)

    tabelas = {
        "rodadas.csv": rodadas,
        "desempenho_por_classe_rodadas.csv": individuais,
        "validacao_hiperparametro_alpha.csv": validacoes,
        "diagnostico_covariancias.csv": diagnosticos,
        "estatisticas_globais.csv": globais,
        "estatisticas_por_classe.csv": por_classe,
        "frequencia_alpha.csv": frequencia,
        "condicionamento_por_classe.csv": condicoes,
        "comparacao_pareada.csv": pareadas,
        "resumo_comparacao_pareada.csv": resumo_pareado,
        "estatisticas_tres_classificadores.csv": resumo_tres,
    }

    for nome, tabela in tabelas.items():
        tabela.to_csv(DIRETORIO / nome, index=False, float_format="%.12g")

    gerar_graficos(resumo_tres, frequencia)

    configuracao = {
        "dataset": "sensor_readings_4.data",
        "instancias": int(len(y)),
        "atributos": int(X.shape[1]),
        "classes": int(len(np.unique(y))),
        "proporcoes_externas_treino_pct": list(PROPORCOES),
        "rodadas_por_proporcao": RODADAS,
        "semente_externa": "20261222 + treino_pct * 1000 + rodada",
        "divisao_externa": "mesma função e sementes do experimento kNN/DEMC",
        "divisao_interna": "80% de ajuste e 20% de validação dentro do treino externo",
        "semente_interna": "semente_externa + 999983",
        "candidatos_alpha": list(CANDIDATOS_ALPHA),
        "criterio_alpha": "maior acurácia de validação, empate pelo menor alpha",
        "covariancia": "específica por classe, divisão pelo tamanho da classe",
        "regularizacao": "(1-alpha)*C + alpha*(traco(C)/p)*I",
        "padronizacao": "z-score somente com estatísticas de treinamento",
        "distancia": "Mahalanobis ao centroide com covariancia por classe",
        "inversao": "inversa convencional; pseudoinversa SVD se condicionamento >= 1e12",
        "comparacao": "pareada com kNN e DEMC sobre as mesmas divisões externas",
        "desvio_padrao": "amostral",
    }

    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(configuracao, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nESTATÍSTICAS GLOBAIS\n")

    for _, linha in globais.sort_values("treino_pct").iterrows():
        print(
            f"Treino {int(linha['treino_pct'])}% | DMMC: "
            f"acurácia={100 * linha['acuracia_media']:.2f}% "
            f"± {100 * linha['acuracia_desvio']:.2f} p.p. | "
            f"treino={linha['tempo_treino_medio_s']:.6f}s | "
            f"teste={linha['tempo_teste_medio_s']:.6f}s"
        )

    print("\nFREQUÊNCIA DE ESCOLHA DE alpha\n")

    for proporcao in PROPORCOES:
        tabela = frequencia[frequencia["treino_pct"] == proporcao]
        print(
            f"Treino {proporcao}%: "
            + ", ".join(
                f"alpha={linha['alpha']:g}: {int(linha['rodadas'])}"
                for _, linha in tabela.sort_values("alpha").iterrows()
            )
        )

    print("\nCONDIÇÕES NUMÉRICAS\n")
    print(
        "Menor posto original observado: "
        f"{int(diagnosticos['posto_original'].min())}/{X.shape[1]}"
    )
    print(
        "Maior condicionamento original observado: "
        f"{diagnosticos['condicionamento_original'].max():.6e}"
    )
    print(
        "Pseudoinversas utilizadas: "
        f"{int(diagnosticos['pseudoinversa_utilizada'].sum())}"
    )

    print("\nEtapa DMMC concluída.")


if __name__ == "__main__":
    main()
