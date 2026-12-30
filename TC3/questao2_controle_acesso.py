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
from classificadores import DistanciaMinimaCentroide


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao2"

RODADAS = 50
N_INTRUSOS = 10
SEMENTE_INTRUSOS = 20261222
SEMENTE_RODADAS = 20261224
QUANTIL_ACEITACAO = 0.95


INDICADORES = {
    "concessao_correta": "Concessão correta (conhecidos)",
    "concessao_incorreta": "Concessão incorreta (intrusos)",
    "negacao_correta": "Negação correta (intrusos)",
    "negacao_incorreta": "Negação incorreta (conhecidos)"
}


def selecionar_individuos(y):
    individuos = np.unique(y)
    gerador = np.random.default_rng(SEMENTE_INTRUSOS)
    intrusos = np.sort(gerador.choice(individuos, N_INTRUSOS, replace=False))
    conhecidos = np.setdiff1d(individuos, intrusos)

    if len(individuos) != 40 or len(conhecidos) != 30:
        raise ValueError("A divisão dos indivíduos é inválida")

    return conhecidos, intrusos


def selecionar_treino_teste(y, conhecidos, rodada):
    gerador = np.random.default_rng(SEMENTE_RODADAS + rodada)
    treino = []
    teste = []

    for individuo in conhecidos:
        indices = np.flatnonzero(y == individuo)

        if len(indices) != 10:
            raise ValueError("Quantidade de imagens inválida")

        sorteados = gerador.permutation(indices)
        treino.extend(sorteados[:9])
        teste.append(int(sorteados[9]))

    return np.asarray(treino), np.asarray(teste)


def calibrar_limiar(X_treino, y_treino):
    X_treino = np.asarray(X_treino, dtype=np.float32)
    distancias = []

    for individuo in np.unique(y_treino):
        imagens = X_treino[y_treino == individuo]

        if len(imagens) != 9:
            raise ValueError("Cada conhecido deve possuir nove imagens de treino")

        soma = imagens.sum(axis=0, dtype=np.float64)
        centroides_sem_imagem = (soma[None, :, :] - imagens) / 8.0
        diferencas = imagens - centroides_sem_imagem
        quadrados = np.einsum("ijk,ijk->i", diferencas, diferencas)
        distancias.extend(np.sqrt(quadrados).tolist())

    if len(distancias) != 270:
        raise ValueError("Quantidade de distâncias de calibração incorreta")

    return float(np.quantile(distancias, QUANTIL_ACEITACAO))


def executar(X, y, conhecidos, intrusos):
    indices_intrusos = np.flatnonzero(np.isin(y, intrusos))

    if len(indices_intrusos) != 100:
        raise ValueError("São esperadas cem imagens de intrusos")

    registros_rodadas = []
    registros_imagens = []

    for rodada in range(1, RODADAS + 1):
        indices_treino, indices_teste_conhecidos = selecionar_treino_teste(
            y, conhecidos, rodada
        )

        if len(indices_treino) != 270 or len(indices_teste_conhecidos) != 30:
            raise ValueError("Tamanho incorreto de treino ou teste")

        if np.intersect1d(indices_treino, indices_intrusos).size:
            raise ValueError("Foram detectados intrusos no treinamento")

        indices_teste = np.concatenate([
            indices_teste_conhecidos,
            indices_intrusos
        ])

        if np.intersect1d(indices_treino, indices_teste).size:
            raise ValueError("Há sobreposição entre treino e teste")

        X_treino = X[indices_treino]
        y_treino = y[indices_treino]
        X_teste = X[indices_teste]
        y_teste = y[indices_teste]

        inicio = perf_counter()
        modelo = DistanciaMinimaCentroide().ajustar(X_treino, y_treino)
        tempo_treino = perf_counter() - inicio

        inicio = perf_counter()
        limiar = calibrar_limiar(X_treino, y_treino)
        tempo_calibracao = perf_counter() - inicio

        inicio = perf_counter()
        previsoes, distancias = modelo.prever_com_distancia(X_teste)
        tempo_teste = perf_counter() - inicio

        conhecidos_teste = np.isin(y_teste, conhecidos)
        concedidos = distancias <= limiar
        identificacoes_corretas = previsoes == y_teste

        concessao_correta = int(np.sum(conhecidos_teste & concedidos))
        concessao_incorreta = int(np.sum(~conhecidos_teste & concedidos))
        negacao_correta = int(np.sum(~conhecidos_teste & ~concedidos))
        negacao_incorreta = int(np.sum(conhecidos_teste & ~concedidos))

        if concessao_correta + negacao_incorreta != 30:
            raise ValueError("Inconsistência nas decisões dos conhecidos")

        if concessao_incorreta + negacao_correta != 100:
            raise ValueError("Inconsistência nas decisões dos intrusos")

        registros_rodadas.append({
            "rodada": rodada,
            "semente_rodada": SEMENTE_RODADAS + rodada,
            "n_treino": 270,
            "n_teste_conhecidos": 30,
            "n_teste_intrusos": 100,
            "limiar": limiar,
            "concessao_correta": concessao_correta / 30,
            "concessao_incorreta": concessao_incorreta / 100,
            "negacao_correta": negacao_correta / 100,
            "negacao_incorreta": negacao_incorreta / 30,
            "identificacao_correta_conhecidos": float(
                np.mean(identificacoes_corretas[conhecidos_teste])
            ),
            "identificacao_correta_e_acesso_concedido": float(
                np.mean((identificacoes_corretas & concedidos)[conhecidos_teste])
            ),
            "tempo_treino_s": tempo_treino,
            "tempo_calibracao_s": tempo_calibracao,
            "tempo_teste_s": tempo_teste
        })

        for indice, rotulo, previsao, distancia, conhecido, concedido in zip(
            indices_teste,
            y_teste,
            previsoes,
            distancias,
            conhecidos_teste,
            concedidos
        ):
            registros_imagens.append({
                "rodada": rodada,
                "indice_imagem": int(indice),
                "individuo_real": int(rotulo),
                "individuo_previsto": int(previsao),
                "grupo": "conhecido" if conhecido else "intruso",
                "distancia": float(distancia),
                "limiar": limiar,
                "acesso_concedido": bool(concedido),
                "identidade_correta": bool(conhecido and previsao == rotulo)
            })

        if rodada % 10 == 0:
            print(f"Rodadas concluídas: {rodada}/{RODADAS}", flush=True)

    return pd.DataFrame(registros_rodadas), pd.DataFrame(registros_imagens)


def resumir_indicadores(rodadas):
    registros = []

    for coluna, nome in INDICADORES.items():
        valores = rodadas[coluna]
        registros.append({
            "indicador": coluna,
            "descricao": nome,
            "denominador_por_rodada": 30 if "conhecidos" in nome else 100,
            "rodadas": len(valores),
            "media": valores.mean(),
            "desvio_padrao": valores.std(ddof=1),
            "mediana": valores.median(),
            "minimo": valores.min(),
            "maximo": valores.max()
        })

    return pd.DataFrame(registros)


def resumir_individuos(imagens, conhecidos):
    dados = imagens[imagens["grupo"] == "conhecido"]

    resumo = dados.groupby("individuo_real", as_index=False).agg(
        avaliacoes=("acesso_concedido", "size"),
        taxa_concessao=("acesso_concedido", "mean"),
        taxa_identificacao=("identidade_correta", "mean"),
        distancia_media=("distancia", "mean")
    )

    if len(resumo) != 30 or not (resumo["avaliacoes"] == RODADAS).all():
        raise ValueError("Estatísticas individuais incompletas")

    if set(resumo["individuo_real"]) != set(conhecidos):
        raise ValueError("Indivíduos conhecidos inconsistentes")

    return resumo


def gerar_figuras(rodadas, imagens, resumo):
    figura, eixo = plt.subplots(figsize=(10, 5), layout="constrained")

    posicoes = np.arange(len(resumo))
    eixo.bar(posicoes, 100 * resumo["media"])
    eixo.errorbar(
        posicoes,
        100 * resumo["media"],
        yerr=100 * resumo["desvio_padrao"],
        fmt="none",
        capsize=5,
        ecolor="black"
    )
    eixo.set_xticks(posicoes, [
        "Concessão\ncorreta",
        "Concessão\nincorreta",
        "Negação\ncorreta",
        "Negação\nincorreta"
    ])
    eixo.set_ylim(0, 105)
    eixo.set_ylabel("Taxa média (%)")
    eixo.set_title("Controle de acesso com DMC - 50 rodadas")
    eixo.grid(axis="y", alpha=0.2)
    figura.savefig(
        DIRETORIO / "indicadores_controle_acesso.png",
        dpi=230,
        bbox_inches="tight"
    )
    plt.close(figura)

    conhecidos = imagens[imagens["grupo"] == "conhecido"]["distancia"]
    intrusos = imagens[imagens["grupo"] == "intruso"]["distancia"]

    figura, eixo = plt.subplots(figsize=(9, 5), layout="constrained")
    eixo.hist(conhecidos, bins=35, density=True, alpha=0.55, label="Conhecidos")
    eixo.hist(intrusos, bins=35, density=True, alpha=0.55, label="Intrusos")
    eixo.axvline(
        rodadas["limiar"].median(),
        linestyle="--",
        linewidth=2,
        color="black",
        label="Mediana do limiar"
    )
    eixo.set_xlabel("Distância de Frobenius ao centróide mais próximo")
    eixo.set_ylabel("Densidade")
    eixo.set_title("Distâncias observadas e limiar de acesso")
    eixo.legend()
    eixo.grid(alpha=0.2)
    figura.savefig(
        DIRETORIO / "distancias_e_limite.png",
        dpi=230,
        bbox_inches="tight"
    )
    plt.close(figura)

    matriz = np.array([
        [rodadas["concessao_correta"].mean(), rodadas["negacao_incorreta"].mean()],
        [rodadas["concessao_incorreta"].mean(), rodadas["negacao_correta"].mean()]
    ]) * 100

    figura, eixo = plt.subplots(figsize=(6.5, 4.8), layout="constrained")
    mapa = eixo.imshow(matriz, vmin=0, vmax=100, cmap="Blues")
    eixo.set_xticks([0, 1], ["Concedido", "Negado"])
    eixo.set_yticks([0, 1], ["Conhecido", "Intruso"])
    eixo.set_xlabel("Decisão do sistema")
    eixo.set_ylabel("Grupo real")
    eixo.set_title("Decisões médias de acesso (%)")

    for linha in range(2):
        for coluna in range(2):
            valor = matriz[linha, coluna]
            eixo.text(
                coluna,
                linha,
                f"{valor:.1f}%",
                ha="center",
                va="center",
                color="white" if valor >= 50 else "black"
            )

    figura.colorbar(mapa, ax=eixo, label="Percentual do grupo (%)")
    figura.savefig(
        DIRETORIO / "matriz_decisoes.png",
        dpi=230,
        bbox_inches="tight"
    )
    plt.close(figura)



def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)
    X, y = carregar_dados()
    conhecidos, intrusos = selecionar_individuos(y)

    print("TC3 - QUESTÃO 2: CONTROLE DE ACESSO")
    print("Classificador: DMC")
    print(f"Indivíduos conhecidos: {len(conhecidos)}")
    print(f"Indivíduos intrusos: {len(intrusos)}")
    print(f"Identificadores dos intrusos: {', '.join(map(str, intrusos))}")
    print("Treino por rodada: 270 imagens dos conhecidos")
    print("Teste por rodada: 30 imagens conhecidas e 100 de intrusos")
    print(f"Rodadas: {RODADAS}")
    print(f"Limiar: quantil {QUANTIL_ACEITACAO:.0%} de distâncias genuínas leave-one-out")
    print()

    rodadas, imagens = executar(X, y, conhecidos, intrusos)

    if len(rodadas) != 50 or len(imagens) != 6500:
        raise ValueError("Quantidade total de resultados incorreta")

    indicadores = resumir_indicadores(rodadas)
    individuos = resumir_individuos(imagens, conhecidos)

    arquivos = {
        "indicadores_rodadas.csv": rodadas,
        "decisoes_por_imagem.csv": imagens,
        "estatisticas_indicadores.csv": indicadores,
        "estatisticas_conhecidos.csv": individuos
    }

    for nome, tabela in arquivos.items():
        tabela.to_csv(
            DIRETORIO / nome,
            index=False,
            float_format="%.12g"
        )

    configuracao = {
        "dataset": "AT&T Database of Faces",
        "classificador": "DMC",
        "rodadas": RODADAS,
        "individuos_conhecidos": conhecidos.tolist(),
        "individuos_intrusos": intrusos.tolist(),
        "semente_intrusos": SEMENTE_INTRUSOS,
        "semente_rodadas": SEMENTE_RODADAS,
        "imagens_treino_por_conhecido": 9,
        "imagens_teste_por_conhecido": 1,
        "imagens_teste_intrusos": 100,
        "calibracao": "quantil 95 das 270 distâncias genuínas leave-one-out do treinamento",
        "quantil": QUANTIL_ACEITACAO,
        "regra": "conceder se distância ao centróide mais próximo <= limiar",
        "calibracao_sem_intrusos": True,
        "denominador_concessao_correta": 30,
        "denominador_negacao_incorreta": 30,
        "denominador_concessao_incorreta": 100,
        "denominador_negacao_correta": 100,
        "distancias": "Frobenius em matrizes 112 x 92",
        "desvio_padrao": "amostral",
        "observacao": "Indicadores de concessão/negação avaliam autorização; acerto de identidade é uma métrica complementar"
    }

    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(configuracao, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    gerar_figuras(rodadas, imagens, indicadores)

    print("ESTATÍSTICAS DOS QUATRO INDICADORES\n")

    for _, linha in indicadores.iterrows():
        print(
            f"{linha['descricao']}: "
            f"{100 * linha['media']:.2f}% "
            f"± {100 * linha['desvio_padrao']:.2f} p.p. "
            f"(denominador por rodada: {int(linha['denominador_por_rodada'])})"
        )

    print("\nINDICADORES COMPLEMENTARES")
    print(
        f"Identidade correta entre conhecidos: "
        f"{100 * rodadas['identificacao_correta_conhecidos'].mean():.2f}%"
    )
    print(
        f"Identidade correta com acesso concedido: "
        f"{100 * rodadas['identificacao_correta_e_acesso_concedido'].mean():.2f}%"
    )
    print(f"Limiar médio: {rodadas['limiar'].mean():.4f}")
    print(f"Treino médio: {rodadas['tempo_treino_s'].mean():.6f} s")
    print(f"Calibração média: {rodadas['tempo_calibracao_s'].mean():.6f} s")
    print(f"Teste médio: {rodadas['tempo_teste_s'].mean():.6f} s")

    print(f"Total de decisões: {len(imagens)}")
    print("Questão 2 finalizada.")


if __name__ == "__main__":
    main()
