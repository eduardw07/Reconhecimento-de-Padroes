
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parent
CAMINHO_IMAGEM = RAIZ / "data" / "cameraman.tif"
CAMINHO_ROBO = RAIZ.parent / "TC1" / "data" / "sensor_readings_4.data"
P = 8
ATRIBUTOS = ("SD_front", "SD_left", "SD_right", "SD_back")
CLASSES = (
    "Move-Forward",
    "Slight-Right-Turn",
    "Sharp-Right-Turn",
    "Slight-Left-Turn",
)


def carregar_imagem(caminho=CAMINHO_IMAGEM):
    caminho = Path(caminho)

    if not caminho.is_file():
        raise FileNotFoundError(f"Imagem não encontrada: {caminho}")

    with Image.open(caminho) as arquivo:
        if arquivo.mode != "L":
            raise ValueError(
                f"A imagem deve ser em escala de cinza: {arquivo.mode}"
            )

        imagem = np.asarray(arquivo, dtype=np.uint8).copy()

    if imagem.shape not in ((256, 256), (512, 512)):
        raise ValueError(f"Resolução inválida: {imagem.shape}")

    return imagem


def extrair_blocos(imagem, p=P):
    altura, largura = imagem.shape

    if altura % p != 0 or largura % p != 0:
        raise ValueError("As dimensões precisam ser múltiplas de p")

    blocos = imagem.reshape(altura // p, p, largura // p, p)
    blocos = blocos.transpose(0, 2, 1, 3)

    return blocos.reshape(-1, p * p).T.astype(np.float64)


def reconstruir_blocos(X, altura, largura, p=P):
    n_blocos = (altura // p) * (largura // p)

    if X.shape != (p * p, n_blocos):
        raise ValueError(
            f"Dimensão inválida da matriz de blocos: {X.shape}"
        )

    blocos = X.T.reshape(altura // p, largura // p, p, p)

    return blocos.transpose(0, 2, 1, 3).reshape(altura, largura)


def carregar_robo(caminho=CAMINHO_ROBO):
    caminho = Path(caminho)

    if not caminho.is_file():
        raise FileNotFoundError(
            f"Dataset do TC1 não encontrado: {caminho}"
        )

    tabela = pd.read_csv(
        caminho,
        header=None,
        names=[*ATRIBUTOS, "classe"]
    )

    if tabela.shape != (5456, 5) or tabela.isna().any().any():
        raise ValueError(
            "Dimensões ou valores ausentes no dataset do robô"
        )

    X = tabela[list(ATRIBUTOS)].to_numpy(dtype=np.float64)
    y = tabela["classe"].to_numpy()

    if not np.isfinite(X).all() or set(y) != set(CLASSES):
        raise ValueError("Dados ou classes inconsistentes")

    return X, y


def main():
    imagem = carregar_imagem()
    X_blocos = extrair_blocos(imagem)
    reconstruida = reconstruir_blocos(X_blocos, *imagem.shape)
    X_robo, y_robo = carregar_robo()

    print("TC4 - VALIDAÇÃO DOS DADOS\n")

    print("QUESTÃO 1 - IMAGEM")
    print(f"Resolução: {imagem.shape}")
    print(f"Tipo: {imagem.dtype}")
    print(f"Intensidade mínima: {imagem.min()}")
    print(f"Intensidade máxima: {imagem.max()}")
    print(f"Blocos: {P} x {P}")
    print(f"Quantidade de blocos: {X_blocos.shape[1]}")
    print(f"Matriz X (p² x N): {X_blocos.shape}")
    print(
        f"Reconstrução sem compressão exata: "
        f"{np.array_equal(imagem, reconstruida)}"
    )

    print("\nQUESTÃO 2 - DATASET DO TC1")
    print(f"Instâncias: {len(X_robo)}")
    print(f"Atributos: {X_robo.shape[1]}")
    print(f"Classes: {len(np.unique(y_robo))}")

    for classe in CLASSES:
        print(f"{classe}: {np.count_nonzero(y_robo == classe)}")

    print("\nValidação concluída com sucesso.")


if __name__ == "__main__":
    main()
