
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from dados import P, carregar_imagem, extrair_blocos, reconstruir_blocos


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao1_pca"
VARIANCIAS_ALVO = (85, 90, 95, 98, 99)


def ajustar_pca(X):
    media = np.mean(X, axis=1, keepdims=True)
    centralizada = X - media
    covariancia = (centralizada @ centralizada.T) / X.shape[1]

    autovalores, autovetores = np.linalg.eigh(covariancia)
    ordem = np.argsort(autovalores)[::-1]

    autovalores = np.maximum(autovalores[ordem], 0.0)
    autovetores = autovetores[:, ordem]

    total = float(np.sum(autovalores))

    if total <= 0:
        raise ValueError("A variância total da imagem é nula")

    proporcoes = autovalores / total
    acumulada = np.cumsum(proporcoes)
    acumulada[-1] = 1.0

    embeddings = autovetores.T @ centralizada

    return media, autovetores, embeddings, autovalores, proporcoes, acumulada


def calcular_psnr(original, reconstruida):
    diferenca = (
        original.astype(np.float64)
        - reconstruida.astype(np.float64)
    )

    mse = float(np.mean(diferenca ** 2))

    psnr = (
        float("inf")
        if mse == 0
        else float(10 * np.log10((255 ** 2) / mse))
    )

    return mse, psnr


def gerar_graficos(original, imagens, resultados, acumulada):
    figura, eixos = plt.subplots(
        2, 3,
        figsize=(12, 9),
        layout="constrained"
    )

    eixos[0, 0].imshow(
        original,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    eixos[0, 0].set_title(
        f"Original - {original.shape[0]} × {original.shape[1]}"
    )
    eixos[0, 0].axis("off")

    for eixo, resultado in zip(eixos.flat[1:], resultados):
        alvo = int(resultado["variancia_alvo_pct"])

        eixo.imshow(
            imagens[alvo],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        eixo.set_title(
            f"S={alvo}% | q={int(resultado['q'])}\n"
            f"PSNR={resultado['psnr_db']:.2f} dB"
        )

        eixo.axis("off")

    figura.suptitle(
        f"Reconstruções por PCA em blocos de {P} × {P} pixels"
    )

    figura.savefig(
        DIRETORIO / "reconstrucoes_pca.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close(figura)

    figura, eixo = plt.subplots(
        figsize=(8, 5),
        layout="constrained"
    )

    pontos = {}

    for item in resultados:
        if np.isfinite(item["psnr_db"]):
            chave = (
                int(item["q"]),
                float(item["psnr_db"])
            )

            pontos.setdefault(chave, []).append(
                int(item["variancia_alvo_pct"])
            )

    if pontos:
        eixo.plot(
            [chave[0] for chave in pontos],
            [chave[1] for chave in pontos],
            marker="o",
            linewidth=2
        )

        for (q, psnr), alvos in pontos.items():
            rotulo = "/".join(
                str(alvo) for alvo in alvos
            ) + "%"

            eixo.annotate(
                rotulo,
                (q, psnr),
                textcoords="offset points",
                xytext=(6, 7),
                fontsize=9
            )
    else:
        eixo.text(
            0.5,
            0.5,
            "Reconstrução exata: PSNR infinito",
            ha="center",
            va="center",
            transform=eixo.transAxes
        )

    eixo.set_xlabel("Dimensão do embedding (q)")
    eixo.set_ylabel("PSNR (dB)")
    eixo.set_title("Qualidade da reconstrução em função de q")
    eixo.grid(alpha=0.25)

    figura.savefig(
        DIRETORIO / "psnr_vs_q.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close(figura)

    figura, eixo = plt.subplots(
        figsize=(8, 5),
        layout="constrained"
    )

    eixo.plot(
        np.arange(1, len(acumulada) + 1),
        acumulada * 100,
        linewidth=2
    )

    for alvo in VARIANCIAS_ALVO:
        q_alvo = int(
            np.searchsorted(acumulada, alvo / 100) + 1
        )

        eixo.scatter(
            q_alvo,
            100 * acumulada[q_alvo - 1]
        )

    eixo.set_xlabel("Número de componentes principais (q)")
    eixo.set_ylabel("Variância acumulada (%)")
    eixo.set_title("Variância explicada pelas componentes principais")
    eixo.set_ylim(0, 101)
    eixo.grid(alpha=0.25)

    figura.savefig(
        DIRETORIO / "variancia_acumulada_pca.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close(figura)



def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    imagem = carregar_imagem()
    altura, largura = imagem.shape
    X = extrair_blocos(imagem, p=P)

    media, componentes, embeddings, autovalores, proporcoes, acumulada = (
        ajustar_pca(X)
    )

    resultados = []
    imagens = {}
    embeddings_salvar = {}

    Image.fromarray(imagem).save(
        DIRETORIO / "imagem_original.png"
    )

    print("TC4 - QUESTÃO 1: COMPRESSÃO COM PCA")
    print(f"Resolução: {altura} x {largura}")
    print(f"Blocos: {P} x {P}")
    print(f"Matriz X: {X.shape}")
    print(f"Componentes disponíveis: {len(autovalores)}")
    print("PSNR calculado após arredondamento para uint8\n")

    for alvo in VARIANCIAS_ALVO:
        q = int(
            np.searchsorted(
                acumulada,
                alvo / 100,
                side="left"
            ) + 1
        )

        base = componentes[:, :q]
        Z = embeddings[:q, :]

        X_reconstruida = media + base @ Z

        reconstruida = reconstruir_blocos(
            X_reconstruida,
            altura,
            largura,
            p=P
        )

        reconstruida = np.rint(
            np.clip(reconstruida, 0, 255)
        ).astype(np.uint8)

        mse, psnr = calcular_psnr(
            imagem,
            reconstruida
        )

        nome = f"pca_S{alvo}_q{q}.png"

        Image.fromarray(reconstruida).save(
            DIRETORIO / nome
        )

        imagens[alvo] = reconstruida
        embeddings_salvar[f"Z_S{alvo}"] = Z

        resultados.append({
            "variancia_alvo_pct": alvo,
            "q": q,
            "dimensao_original": int(X.shape[0]),
            "blocos": int(X.shape[1]),
            "variancia_preservada_pct": (
                100 * float(acumulada[q - 1])
            ),
            "mse": mse,
            "psnr_db": psnr,
            "arquivo": nome
        })

        print(
            f"S={alvo}% | q={q:2d} | "
            f"variância preservada={100 * acumulada[q - 1]:.4f}% | "
            f"MSE={mse:.6f} | PSNR={psnr:.4f} dB"
        )

    pd.DataFrame(resultados).to_csv(
        DIRETORIO / "resultados_pca.csv",
        index=False,
        float_format="%.12g"
    )

    pd.DataFrame({
        "componente": np.arange(1, len(autovalores) + 1),
        "autovalor": autovalores,
        "variancia_explicada_pct": 100 * proporcoes,
        "variancia_acumulada_pct": 100 * acumulada
    }).to_csv(
        DIRETORIO / "componentes_pca.csv",
        index=False,
        float_format="%.15g"
    )

    np.savez_compressed(
        DIRETORIO / "embeddings_pca.npz",
        media=media,
        componentes=componentes,
        autovalores=autovalores,
        **embeddings_salvar
    )

    gerar_graficos(
        imagem,
        imagens,
        resultados,
        acumulada
    )

    configuracao = {
        "imagem": "cameraman.tif",
        "resolucao": [altura, largura],
        "tamanho_bloco": P,
        "quantidade_blocos": int(X.shape[1]),
        "dimensao_original_dos_blocos": int(X.shape[0]),
        "variancia_alvo_pct": list(VARIANCIAS_ALVO),
        "algoritmo": "PCA por autodecomposição de matriz de covariância",
        "centragem": "média de cada posição do bloco removida antes da projeção",
        "normalizacao_covariancia": "divisão pelo número de blocos",
        "calculo_psnr": "MAX=255, MSE após clipping e arredondamento para uint8",
        "processamento": "blocos sem sobreposição"
    }

    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(
            configuracao,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


    print("\nEtapa PCA concluída.")


if __name__ == "__main__":
    main()
