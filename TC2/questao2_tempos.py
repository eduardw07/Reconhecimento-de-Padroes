
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gc
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dados import ATRIBUTOS, carregar_dados
from covariancia import obter_metodos


RAIZ = Path(__file__).resolve().parent
DIRETORIO = RAIZ / "resultados" / "questao2"

RODADAS = 100
AQUECIMENTOS = 10
SEMENTE = 20261222


def executar_benchmark(X):
    metodos = obter_metodos()
    referencia = metodos["NumPy"](X)

    for nome, metodo in metodos.items():
        resultado = metodo(X)

        if not np.allclose(resultado, referencia, rtol=1e-10, atol=1e-12):
            raise ValueError(f"O resultado de {nome} difere da referência")

    for _ in range(AQUECIMENTOS):
        for metodo in metodos.values():
            metodo(X)

    gerador = np.random.default_rng(SEMENTE)
    registros = []
    nomes = tuple(metodos)

    gc_ativo = gc.isenabled()
    gc.disable()

    try:
        for rodada in range(1, RODADAS + 1):
            ordem = gerador.permutation(nomes)

            for posicao, nome in enumerate(ordem, start=1):
                inicio = perf_counter_ns()
                matriz = metodos[nome](X)
                duracao_ns = perf_counter_ns() - inicio

                if not np.allclose(
                    matriz,
                    referencia,
                    rtol=1e-10,
                    atol=1e-12
                ):
                    raise ValueError(
                        f"Resultado inválido de {nome} na rodada {rodada}"
                    )

                registros.append({
                    "rodada": rodada,
                    "metodo": str(nome),
                    "ordem_execucao": posicao,
                    "tempo_ms": duracao_ns / 1_000_000
                })

            if rodada % 20 == 0:
                print(
                    f"Rodadas concluídas: {rodada}/{RODADAS}",
                    flush=True
                )
    finally:
        if gc_ativo:
            gc.enable()

    return pd.DataFrame(registros)


def resumir_tempos(tempos):
    resumo = tempos.groupby(
        "metodo",
        as_index=False,
        sort=False
    ).agg(
        execucoes=("tempo_ms", "size"),
        media_ms=("tempo_ms", "mean"),
        desvio_padrao_ms=("tempo_ms", "std"),
        mediana_ms=("tempo_ms", "median"),
        minimo_ms=("tempo_ms", "min"),
        maximo_ms=("tempo_ms", "max")
    )

    if len(resumo) != 5 or not (resumo["execucoes"] == RODADAS).all():
        raise ValueError("Quantidade de medições incorreta")

    referencia = float(
        resumo.loc[
            resumo["metodo"] == "NumPy", "media_ms"
        ].iloc[0]
    )

    resumo["razao_tempo_vs_numpy"] = resumo["media_ms"] / referencia

    return resumo.sort_values("media_ms").reset_index(drop=True)


def gerar_histogramas(tempos):
    nomes = [
        "Metodo 1",
        "Metodo 2",
        "Metodo 3",
        "Metodo 4",
        "NumPy"
    ]

    figura, eixos = plt.subplots(
        3, 2,
        figsize=(12, 11),
        layout="constrained"
    )

    for eixo, nome in zip(eixos.flat, nomes):
        valores = tempos.loc[
            tempos["metodo"] == nome,
            "tempo_ms"
        ].to_numpy()

        eixo.hist(
            valores,
            bins=18,
            edgecolor="white",
            linewidth=0.5
        )

        eixo.axvline(
            valores.mean(),
            linestyle="--",
            linewidth=1.5,
            label="Média"
        )

        eixo.set_title(nome)
        eixo.set_xlabel("Tempo de execução (ms)")
        eixo.set_ylabel("Frequência")
        eixo.grid(axis="y", alpha=0.2)
        eixo.legend()

    eixos.flat[-1].axis("off")

    figura.suptitle(
        "Distribuição dos tempos de execução (100 rodadas por método)",
        fontsize=14
    )

    figura.savefig(
        DIRETORIO / "histogramas_tempos.png",
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(figura)


def gerar_violin_plot(tempos):
    nomes = [
        "Metodo 1",
        "Metodo 2",
        "Metodo 3",
        "Metodo 4",
        "NumPy"
    ]

    distribuicoes = [
        tempos.loc[
            tempos["metodo"] == nome,
            "tempo_ms"
        ].to_numpy()
        for nome in nomes
    ]

    logs = [np.log10(valores) for valores in distribuicoes]
    todos = np.concatenate(logs)

    ticks = np.arange(
        np.floor(todos.min()),
        np.ceil(todos.max()) + 1
    )

    figura, eixo = plt.subplots(
        figsize=(11, 6),
        layout="constrained"
    )

    eixo.violinplot(
        logs,
        vert=False,
        showmedians=True,
        showextrema=True
    )

    eixo.set_yticks(
        range(1, len(nomes) + 1),
        nomes
    )

    eixo.set_xticks(
        ticks,
        [f"{10.0 ** t:g}" for t in ticks]
    )

    eixo.set_xlabel(
        "Tempo de execução (ms, escala logarítmica)"
    )

    eixo.set_title(
        "Violin plot dos tempos de execução"
    )

    eixo.grid(axis="x", alpha=0.25)

    figura.savefig(
        DIRETORIO / "violin_plot_tempos.png",
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(figura)



def main():
    DIRETORIO.mkdir(parents=True, exist_ok=True)

    dados = carregar_dados()
    X = dados[list(ATRIBUTOS)].to_numpy(dtype=float)

    print("TC2 - QUESTÃO 2: TEMPOS DE ESTIMAÇÃO")
    print(f"Observações: {X.shape[0]} | Atributos: {X.shape[1]}")
    print(f"Métodos: 5 | Rodadas por método: {RODADAS}")
    print(f"Aquecimentos por método: {AQUECIMENTOS}")

    tempos = executar_benchmark(X)
    resumo = resumir_tempos(tempos)

    tempos.to_csv(
        DIRETORIO / "tempos_rodadas.csv",
        index=False,
        float_format="%.9f"
    )

    resumo.to_csv(
        DIRETORIO / "estatisticas_tempos.csv",
        index=False,
        float_format="%.9f"
    )

    gerar_histogramas(tempos)
    gerar_violin_plot(tempos)

    candidatos = resumo.loc[
        resumo["metodo"] != "NumPy"
    ]

    vencedor = candidatos.iloc[0]

    escolha = {
        "metodo": str(vencedor["metodo"]),
        "tempo_medio_ms": float(vencedor["media_ms"]),
        "rodadas": RODADAS
    }

    (DIRETORIO / "metodo_mais_rapido.json").write_text(
        json.dumps(
            escolha,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    ambiente = {
        "dataset": "sensor_readings_24.data",
        "instancias": int(X.shape[0]),
        "atributos": int(X.shape[1]),
        "rodadas_por_metodo": RODADAS,
        "aquecimentos_por_metodo": AQUECIMENTOS,
        "ordem_execucao": "aleatoria em cada rodada, semente fixa",
        "semente": SEMENTE,
        "numero_threads_blas_configurado": 1,
        "coleta_lixo_desativada_durante_medicoes": True,
        "relogio": "time.perf_counter_ns",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "plataforma": platform.platform(),
        "cpu_logicas": os.cpu_count()
    }

    (DIRETORIO / "ambiente.json").write_text(
        json.dumps(
            ambiente,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nEstatísticas dos tempos (ms):\n")

    for _, linha in resumo.iterrows():
        print(
            f"{linha['metodo']:9s} "
            f"média={linha['media_ms']:.6f} "
            f"desvio={linha['desvio_padrao_ms']:.6f} "
            f"mediana={linha['mediana_ms']:.6f} "
            f"mínimo={linha['minimo_ms']:.6f} "
            f"máximo={linha['maximo_ms']:.6f} "
            f"relativo_NumPy={linha['razao_tempo_vs_numpy']:.2f}x"
        )

    print(f"\nMétodo próprio mais rápido: {escolha['metodo']}")


    print(f"Total de medições: {len(tempos)}")


if __name__ == "__main__":
    main()
