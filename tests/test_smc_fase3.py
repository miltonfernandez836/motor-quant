"""Tests de los indicadores de la Fase 3 (#35 a #35f) con velas armadas a mano y anti-futuro."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smc_nucleo as smc  # noqa: E402
from test_smc_nucleo import CORTES_ANTI_FUTURO, _dfs_completos, serie_aleatoria, velas  # noqa: E402

TFS = ("M15", "H1", "H4")
DERIVADOS = {"eventos", "serie", "idx_fin", "estado", "i1", "p1", "n_toques", "primer_toque", "historial"}


def desde_cierres(cierres, rango=1.0):
    """Velas con open = cierre anterior y mechas simétricas de ±rango (ATR ≈ 2·rango)."""
    filas, previo = [], cierres[0]
    for c in cierres:
        filas.append((previo, max(previo, c) + rango, min(previo, c) - rango, c))
        previo = c
    return velas(filas)


def calcular(df, clave, cfg=None):
    r = smc.detectar(df, "M15", {"N_PIVOTE": 1, "N_IRL": 1, "ATR_VENTANA": 3, "EDAD_MAX": {"M15": 1000}, **(cfg or {})})
    full = {**smc.CONFIG, **(cfg or {})}
    return smc._fase3(clave, {"M15": r}, {"M15": df}, full)["M15"]


def foto(e, t):
    """Parte estática del elemento + sus eventos hasta t (lo que se puede saber en t)."""
    base = {k: v for k, v in e.items() if k not in DERIVADOS}
    base["ev"] = [x for x in e.get("eventos", []) if x[0] <= t]
    if "serie" in e:
        base["serie"] = e["serie"][:t + 1]
    return base


def _anti_futuro(clave, seed=1):
    df = serie_aleatoria(seed=seed)
    dfs = _dfs_completos(df)
    completo = smc.calcular_capas(smc.analizar(dfs), dfs, {clave})[clave]
    assert any(len(completo[tf]) > (3 if clave == "emas" else 0) for tf in TFS), "la serie debe producir elementos"
    for t in CORTES_ANTI_FUTURO:
        parcial_dfs = _dfs_completos(df.iloc[:t + 1])
        parcial = smc.calcular_capas(smc.analizar(parcial_dfs), parcial_dfs, {clave})[clave]
        for tf in TFS:
            if tf not in parcial_dfs:
                continue
            tt = len(parcial_dfs[tf]) - 1
            esperado = [foto(e, tt) for e in completo[tf] if e["conocido_en"] <= tt]
            obtenido = [foto(e, tt) for e in parcial[tf]]
            assert obtenido == esperado, f"{clave} {tf} difiere en t={t}"


# ---------------------------------------------------------------------------
# #35f EMAs
# ---------------------------------------------------------------------------
CFG_EMA = {"EMAS": (3, 5, 8)}


def test_emas_series_por_periodo_y_marca_de_toque_solo_la_primera_vez_tras_estar_lejos():
    df = desde_cierres([100.0] * 15 + [110.0] * 8)
    els = calcular(df, "emas", CFG_EMA)
    series = {e["periodo"]: e["serie"] for e in els if e["clase"] == "serie"}
    assert set(series) == {3, 5, 8} and all(len(s) == len(df) for s in series.values())
    assert series[3][1] is None and series[3][2] is not None             # sin datos hasta completar el periodo
    assert series[3][14] == pytest.approx(100.0)
    toques3 = [e for e in els if e["clase"] == "toque" and e["ema"] == 3]
    assert len([e for e in toques3 if e["idx"] < 15]) == 0               # en llano nunca estuvo lejos
    despues = [e for e in toques3 if e["idx"] >= 15]
    assert len(despues) == 1 and 17 <= despues[0]["idx"] <= 21           # tras el salto, una sola vez
    assert despues[0]["precio"] == pytest.approx(series[3][despues[0]["idx"]])


def test_emas_cruce_lleno_y_por_cruzarse_hueco():
    df = desde_cierres([100.0] * 12 + [105.0] * 10 + [95.0] * 8)
    els = calcular(df, "emas", CFG_EMA)
    par = [e for e in els if e["clase"] == "cruce" and e["par"] == (3, 5)]
    llenos = [e for e in par if e["lleno"]]
    huecos = [e for e in par if not e["lleno"]]
    assert llenos and huecos
    caida = [e for e in llenos if e["idx"] >= 22]
    assert caida and min(e["idx"] for e in caida) <= 24                  # cruzó a la baja justo al caer
    assert any(h["idx"] < caida[0]["idx"] for h in huecos)               # y antes avisó «por cruzarse»
    assert len([h for h in huecos if 12 <= h["idx"] < 22]) == 1          # una sola marca por episodio
    assert {e["par"] for e in els if e["clase"] == "cruce"} <= {(3, 5), (3, 8), (5, 8)}


def test_emas_anti_futuro():
    _anti_futuro("emas")
