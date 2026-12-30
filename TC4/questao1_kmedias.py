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
from PIL import Image

from dados import P, carregar_imagem, extrair_blocos, reconstruir_blocos


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao1_kmedias"
VALORES_K = (16, 32, 64, 128, 256)
REINICIOS = 3
MAX_ITERACOES = 100
SEMENTE_BASE = 20261222


def inicializar_prototipos(X, K, gerador):
    n, d = X.shape
    prototipos = np.empty((K, d), dtype=np.float64)
    primeiro = int(gerador.integers(n))
    prototipos[0] = X[primeiro]

    diferencas = X - prototipos[0]
    minimas = np.einsum("ij,ij->i", diferencas, diferencas)

    for indice in range(1, K):
        soma = float(np.sum(minimas))

        if soma <= 0:
            escolhido = int(gerador.integers(n))
        else:
            escolhido = int(gerador.choice(n, p=minimas / soma))

        prototipos[indice] = X[escolhido]
        diferencas = X - X[escolhido]
        distancias = np.einsum("ij,ij->i", diferencas, diferencas)
        np.minimum(minimas, distancias, out=minimas)

    return prototipos


def atribuir_prototipos(X, prototipos, normas_X):
    normas_centros = np.einsum("ij,ij->i", prototipos, prototipos)
    distancias = normas_X[:, None] + normas_centros[None, :] - 2 * (X @ prototipos.T)
    np.maximum(distancias, 0, out=distancias)
    indices = np.argmin(distancias, axis=1)
    menores = distancias[np.arange(len(X)), indices]
    return indices, menores


def ajustar_uma_vez(X, K, semente, normas_X):
    gerador = np.random.default_rng(semente)
    prototipos = inicializar_prototipos(X, K, gerador)
    rotulos_anteriores = None
    convergiu = False

    for iteracao in range(1, MAX_ITERACOES + 1):
        rotulos, distancias = atribuir_prototipos(X, prototipos, normas_X)
        contagens = np.bincount(rotulos, minlength=K)
        somas = np.zeros_like(prototipos)
        np.add.at(somas, rotulos, X)

        ocupados = contagens > 0
        novos = prototipos.copy()
        novos[ocupados] = somas[ocupados] / contagens[ocupados, None]

        vazios = np.flatnonzero(~ocupados)

        if len(vazios):
            ordem = np.argsort(distancias)[::-1]
            for centro, indice_ponto in zip(vazios, ordem):
                novos[centro] = X[indice_ponto]

        if len(vazios) == 0 and rotulos_anteriores is not None and np.array_equal(rotulos, rotulos_anteriores):
            prototipos = novos
            convergiu = True
            break

        prototipos = novos
        rotulos_anteriores = rotulos

    rotulos, _ = atribuir_prototipos(X, prototipos, normas_X)
    diferencas = X - prototipos[rotulos]
    inercia = float(np.einsum("ij,ij->", diferencas, diferencas))

    return prototipos, rotulos, inercia, iteracao, convergiu


def ajustar_kmedias(X, K):
    normas_X = np.einsum("ij,ij->i", X, X)
    melhor = None
    historico = []

    for reinicio in range(1, REINICIOS + 1):
        semente = SEMENTE_BASE + 1000 * K + reinicio
        inicio = perf_counter()
        prototipos, rotulos, inercia, iteracoes, convergiu = ajustar_uma_vez(
            X, K, semente, normas_X
        )
        tempo = perf_counter() - inicio

        historico.append({
            "K": K,
            "reinicio": reinicio,
            "semente": semente,
            "iteracoes": iteracoes,
            "convergiu": convergiu,
            "inercia": inercia,
            "tempo_s": tempo
        })

        print(
            f"  Inicialização {reinicio}/{REINICIOS} | "
            f"iterações={iteracoes} | "
            f"inércia={inercia:.2f} | "
            f"tempo={tempo:.2f}s | "
            f"convergiu={convergiu}",
            flush=True
        )

        if melhor is None or inercia < melhor[2]:
            melhor = (prototipos, rotulos, inercia, iteracoes, convergiu, reinicio)

    return melhor, historico


def calcular_psnr(original, reconstruida):
    diferenca = original.astype(np.float64) - reconstruida.astype(np.float64)
    mse = float(np.mean(diferenca ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
    return mse, psnr


def gerar_graficos(original, imagens, resultados):
    figura, eixos = plt.subplots(2, 3, figsize=(12, 9), layout="constrained")
    eixos[0, 0].imshow(original, cmap="gray", vmin=0, vmax=255)
    eixos[0, 0].set_title("Imagem original")
    eixos[0, 0].axis("off")

    for eixo, resultado in zip(eixos.flat[1:], resultados):
        K = int(resultado["K"])
        eixo.imshow(imagens[K], cmap="gray", vmin=0, vmax=255)
        eixo.set_title(f"K={K} | PSNR={resultado['psnr_db']:.2f} dB")
        eixo.axis("off")

    figura.suptitle(f"Reconstruções por K-médias - blocos {P} × {P}")
    figura.savefig(DIRETORIO / "reconstrucoes_kmedias.png", dpi=220, bbox_inches="tight")
    plt.close(figura)

    figura, eixo = plt.subplots(figsize=(8, 5), layout="constrained")
    ks = [int(resultado["K"]) for resultado in resultados]
    psnrs = [float(resultado["psnr_db"]) for resultado in resultados]
    eixo.plot(ks, psnrs, marker="o", linewidth=2)
    eixo.set_xticks(ks)
    eixo.set_xlabel("Número de protótipos (K)")
    eixo.set_ylabel("PSNR (dB)")
    eixo.set_title("Qualidade de reconstrução em função de K")
    eixo.grid(alpha=0.25)
    figura.savefig(DIRETORIO / "psnr_vs_k.png", dpi=220, bbox_inches="tight")
    plt.close(figura)




def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)
    imagem = carregar_imagem()
    altura, largura = imagem.shape
    X = np.ascontiguousarray(extrair_blocos(imagem, p=P).T)

    resultados = []
    historico = []
    imagens = {}
    prototipos_salvar = {}

    Image.fromarray(imagem).save(DIRETORIO / "imagem_original.png")

    print("TC4 - QUESTÃO 1: COMPRESSÃO COM K-MÉDIAS")
    print(f"Resolução: {altura} x {largura}")
    print(f"Blocos: {P} x {P}")
    print(f"Matriz de treinamento: {X.shape}")
    print(f"Valores de K: {VALORES_K}")
    print(f"Inicializações por K: {REINICIOS}")
    print(f"Máximo de iterações: {MAX_ITERACOES}")
    print("PSNR calculado após arredondamento para uint8")

    for K in VALORES_K:
        print(f"\nK={K}", flush=True)
        melhor, registros = ajustar_kmedias(X, K)
        historico.extend(registros)
        prototipos, rotulos, inercia, iteracoes, convergiu, reinicio = melhor

        X_reconstruida = prototipos[rotulos].T
        reconstruida = reconstruir_blocos(X_reconstruida, altura, largura, p=P)
        reconstruida = np.rint(np.clip(reconstruida, 0, 255)).astype(np.uint8)
        mse, psnr = calcular_psnr(imagem, reconstruida)
        nome = f"kmedias_K{K}.png"
        Image.fromarray(reconstruida).save(DIRETORIO / nome)
        imagens[K] = reconstruida

        prototipos_salvar[f"centroides_K{K}"] = prototipos
        prototipos_salvar[f"indices_K{K}"] = rotulos.astype(np.uint16)

        resultados.append({
            "K": K,
            "p": P,
            "blocos": X.shape[0],
            "dimensao_bloco": X.shape[1],
            "inercia": inercia,
            "mse": mse,
            "psnr_db": psnr,
            "reinicio_selecionado": reinicio,
            "iteracoes": iteracoes,
            "convergiu": convergiu,
            "prototipos_utilizados": int(len(np.unique(rotulos))),
            "arquivo": nome
        })

        print(
            f"  Selecionado reinício {reinicio} | "
            f"MSE={mse:.6f} | PSNR={psnr:.4f} dB | "
            f"protótipos utilizados={len(np.unique(rotulos))}",
            flush=True
        )

    pd.DataFrame(resultados).to_csv(
        DIRETORIO / "resultados_kmedias.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(historico).to_csv(
        DIRETORIO / "inicializacoes_kmedias.csv", index=False, float_format="%.12g"
    )
    np.savez_compressed(DIRETORIO / "prototipos_kmedias.npz", **prototipos_salvar)
    gerar_graficos(imagem, imagens, resultados)

    configuracao = {
        "imagem": "cameraman.tif",
        "resolucao": [altura, largura],
        "tamanho_bloco": P,
        "quantidade_blocos": len(X),
        "dimensao_dos_blocos": X.shape[1],
        "valores_K": list(VALORES_K),
        "algoritmo": "K-médias implementado com NumPy",
        "inicializacao": "K-médias++",
        "inicializacoes_por_K": REINICIOS,
        "selecionar_melhor_por": "menor inércia",
        "maximo_iteracoes": MAX_ITERACOES,
        "criterio_convergencia": "atribuições idênticas em iterações consecutivas",
        "semente": "20261222 + 1000 * K + reinicio",
        "reconstrucao": "substituição de cada bloco por seu protótipo",
        "calculo_psnr": "MAX=255, MSE após clipping e arredondamento para uint8",
        "processamento": "blocos sem sobreposição"
    }
    (DIRETORIO / "configuracao.json").write_text(
        json.dumps(configuracao, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nEtapa K-médias concluída.")


if __name__ == "__main__":
    main()
