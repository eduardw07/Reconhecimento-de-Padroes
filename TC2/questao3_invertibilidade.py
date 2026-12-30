
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from dados import ATRIBUTOS, CLASSES, carregar_dados
from covariancia import obter_metodos


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao3"
ARQUIVO_ESCOLHA = (
    RAIZ / "resultados" / "questao2" / "metodo_mais_rapido.json"
)


def selecionar_metodo():
    escolha = json.loads(ARQUIVO_ESCOLHA.read_text(encoding="utf-8"))
    nome = escolha["metodo"]

    metodos = obter_metodos()

    if nome not in ("Metodo 1", "Metodo 2", "Metodo 3", "Metodo 4"):
        raise ValueError("Método selecionado inválido")

    return nome, metodos[nome]


def avaliar_matriz(nome, X, funcao):
    matriz = funcao(X)
    referencia = np.cov(X, rowvar=False, ddof=0)

    if matriz.shape != (24, 24):
        raise ValueError(f"Dimensões inválidas: {nome}")

    if not np.isfinite(matriz).all():
        raise ValueError(f"Valores inválidos: {nome}")

    if not np.allclose(matriz, referencia, rtol=1e-10, atol=1e-12):
        raise ValueError(f"Covariância divergente: {nome}")

    valores_singulares = np.linalg.svd(
        matriz,
        compute_uv=False
    )

    autovalores = np.linalg.eigvalsh(matriz)

    maior = float(valores_singulares[0])
    menor = float(valores_singulares[-1])

    tolerancia = (
        max(matriz.shape)
        * maior
        * np.finfo(float).eps
    )

    posto = int(np.sum(valores_singulares > tolerancia))

    condicionamento = maior / menor if menor > 0 else float("inf")
    rcond = menor / maior if maior > 0 else 0.0

    resultado = {
        "matriz": nome,
        "instancias": len(X),
        "dimensao": matriz.shape[0],
        "posto": posto,
        "posto_completo": bool(posto == matriz.shape[0]),
        "condicionamento_2": condicionamento,
        "rcond_2": rcond,
        "maior_valor_singular": maior,
        "menor_valor_singular": menor,
        "menor_autovalor": float(autovalores[0]),
        "maior_autovalor": float(autovalores[-1]),
        "tolerancia_posto": tolerancia,
        "erro_simetria": float(
            np.linalg.norm(matriz - matriz.T, ord="fro")
        ),
        "erro_referencia": float(
            np.linalg.norm(matriz - referencia, ord="fro")
        )
    }

    return matriz, valores_singulares, resultado


def salvar_matriz(nome, matriz):
    identificador = nome.lower().replace("-", "_")

    tabela = pd.DataFrame(
        matriz,
        index=ATRIBUTOS,
        columns=ATRIBUTOS
    )

    tabela.to_csv(
        DIRETORIO / f"covariancia_{identificador}.csv",
        float_format="%.17g"
    )




def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    dados = carregar_dados()
    metodo_nome, metodo = selecionar_metodo()

    conjuntos = [
        ("Global", dados)
    ]

    conjuntos.extend([
        (classe, dados[dados["classe"] == classe])
        for classe in CLASSES
    ])

    registros = []
    registros_singulares = []

    print("TC2 - QUESTÃO 3")
    print(f"\nMétodo selecionado: {metodo_nome}")
    print("Normalização da covariância: divisão por N")
    print("Condicionamento: norma 2, calculado por SVD\n")

    for nome, subconjunto in conjuntos:
        X = subconjunto[list(ATRIBUTOS)].to_numpy(dtype=float)

        matriz, singulares, resultado = avaliar_matriz(
            nome,
            X,
            metodo
        )

        registros.append(resultado)
        salvar_matriz(nome, matriz)

        for indice, valor in enumerate(singulares, start=1):
            registros_singulares.append({
                "matriz": nome,
                "indice": indice,
                "valor_singular": float(valor)
            })

        print(f"Matriz: {nome}")
        print(f"  Instâncias: {resultado['instancias']}")
        print(f"  Dimensão: {resultado['dimensao']} x {resultado['dimensao']}")
        print(f"  Posto: {resultado['posto']}")
        print(f"  Posto completo: {resultado['posto_completo']}")
        print(
            f"  Condicionamento 2: "
            f"{resultado['condicionamento_2']:.8e}"
        )
        print(f"  rcond 2: {resultado['rcond_2']:.8e}")
        print(
            f"  Menor autovalor: "
            f"{resultado['menor_autovalor']:.8e}"
        )
        print(
            f"  Maior autovalor: "
            f"{resultado['maior_autovalor']:.8e}"
        )
        print()

    resumo = pd.DataFrame(registros)

    resumo.to_csv(
        DIRETORIO / "analise_invertibilidade.csv",
        index=False,
        float_format="%.17g"
    )

    pd.DataFrame(registros_singulares).to_csv(
        DIRETORIO / "valores_singulares.csv",
        index=False,
        float_format="%.17g"
    )

    metodologia = {
        "dataset": "sensor_readings_24.data",
        "metodo_estimacao": metodo_nome,
        "divisor_covariancia": "N",
        "matrizes_analisadas": len(conjuntos),
        "metrica_condicionamento": "norma 2",
        "calculo_condicionamento": "SVD",
        "rcond_2": "menor valor singular / maior valor singular",
        "criterio_posto": "sigma > max(matriz.shape) * sigma_max * eps"
    }

    (DIRETORIO / "metodologia.json").write_text(
        json.dumps(metodologia, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\nQuestão 3 finalizada.")


if __name__ == "__main__":
    main()
