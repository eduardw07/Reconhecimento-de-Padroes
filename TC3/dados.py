
from pathlib import Path
from hashlib import sha256

import numpy as np
from PIL import Image


RAIZ = Path(__file__).resolve().parent
DIRETORIO_IMAGENS = RAIZ / "data" / "faces"

INDIVIDUOS = tuple(range(1, 41))
IMAGENS_POR_INDIVIDUO = 10
ALTURA = 112
LARGURA = 92


def carregar_dados(diretorio=DIRETORIO_IMAGENS):
    diretorio = Path(diretorio)

    if not diretorio.is_dir():
        raise FileNotFoundError(f"Diretório não encontrado: {diretorio}")

    imagens = []
    rotulos = []

    for individuo in INDIVIDUOS:
        pasta = diretorio / f"s{individuo}"

        if not pasta.is_dir():
            raise FileNotFoundError(f"Pasta não encontrada: {pasta}")

        arquivos = sorted(
            pasta.glob("*.pgm"),
            key=lambda arquivo: int(arquivo.stem)
        )

        identificadores = [int(arquivo.stem) for arquivo in arquivos]

        if identificadores != list(range(1, IMAGENS_POR_INDIVIDUO + 1)):
            raise ValueError(f"Imagens inconsistentes: {pasta.name}")

        for arquivo in arquivos:
            with Image.open(arquivo) as imagem:
                if imagem.mode != "L":
                    raise ValueError(f"Formato inválido: {arquivo}")

                if imagem.size != (LARGURA, ALTURA):
                    raise ValueError(f"Dimensões inválidas: {arquivo}")

                matriz = np.array(imagem, dtype=np.uint8)

            imagens.append(matriz)
            rotulos.append(individuo)

    X = np.stack(imagens)
    y = np.asarray(rotulos, dtype=np.int64)

    if X.shape != (400, ALTURA, LARGURA):
        raise ValueError(f"Dimensões inesperadas: {X.shape}")

    if y.shape != (400,):
        raise ValueError(f"Dimensões inesperadas dos rótulos: {y.shape}")

    return X, y


def main():
    X, y = carregar_dados()

    individuos, contagens = np.unique(y, return_counts=True)

    imagens_unicas = len({
        sha256(imagem.tobytes()).digest()
        for imagem in X
    })

    print("TC3 - VALIDAÇÃO DO DATASET\n")

    print(f"Total de imagens: {len(X)}")
    print(f"Indivíduos: {len(individuos)}")
    print(f"Imagens por indivíduo: {IMAGENS_POR_INDIVIDUO}")
    print(f"Dimensão de X: {X.shape}")
    print(f"Dimensão de y: {y.shape}")
    print(f"Dimensão de cada imagem: {X.shape[1:]}")
    print(f"Tipo dos pixels: {X.dtype}")
    print(f"Intensidade mínima: {X.min()}")
    print(f"Intensidade máxima: {X.max()}")
    print(f"Imagens duplicadas: {len(X) - imagens_unicas}")
    print(f"Distribuição uniforme: {bool(np.all(contagens == 10))}")

    print("\nDistribuição por indivíduo:\n")

    for individuo, quantidade in zip(individuos, contagens):
        print(f"Indivíduo {individuo:02d}: {quantidade} imagens")

    print("\nValidação concluída com sucesso.")


if __name__ == "__main__":
    main()
