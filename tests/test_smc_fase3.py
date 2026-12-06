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
DERIVADOS = {"eventos", "serie", "idx_fin", "idx_ret", "estado", "i1", "p1", "n_toques", "primer_toque", "historial",
              "ruptura_dir"}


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


# ---------------------------------------------------------------------------
# #35b Wick POI
# ---------------------------------------------------------------------------
# Pivote alto en idx 3 con una mecha larga: cuerpo 100–101, high 106 → zona de VENTA 101–106 (n_pivote=1).
POI_BASE = [(100, 101, 99, 100), (100, 101, 99, 100.5), (100.5, 101.5, 100, 101), (101, 106, 100.5, 100.8),
            (100.8, 101.2, 99.5, 100), (100, 100.5, 98.5, 99), (99, 99.5, 97.5, 98.5)]


def test_wick_poi_zona_de_la_punta_de_la_mecha_al_borde_del_cuerpo():
    els = calcular(velas(POI_BASE), "wick_poi")
    venta = [e for e in els if e["idx"] == 3]
    assert len(venta) == 1
    e = venta[0]
    assert (e["dir"], e["bajo"], e["alto"]) == (-1, 101.0, 106.0)
    assert e["conocido_en"] == 4 and e["estado"] == "fresca" and e["idx_fin"] is None
    assert e["eventos"] == [(4, "fresca")]


def test_wick_poi_exige_mecha_de_atr_y_de_rango_y_su_espejo_es_compra():
    corta = [list(v) for v in POI_BASE]
    corta[3] = [101, 101.5, 100.5, 100.8]                      # mecha de 0.5 puntos: < 0.5 ATR
    assert [e for e in calcular(velas([tuple(v) for v in corta]), "wick_poi") if e["idx"] == 3] == []
    espejada = smc_espejo(POI_BASE)
    compra = [e for e in calcular(espejada, "wick_poi") if e["idx"] == 3]
    assert len(compra) == 1 and compra[0]["dir"] == 1
    assert (compra[0]["bajo"], compra[0]["alto"]) == (100 - 106, 100 - 101)


def smc_espejo(lista, k=100.0):
    return pd.DataFrame({"open": [k - v[0] for v in lista], "high": [k - v[2] for v in lista],
                         "low": [k - v[1] for v in lista], "close": [k - v[3] for v in lista]},
                        index=velas(lista).index)


def test_wick_poi_estados_como_un_ob_toque_mitigada_e_invalidada():
    # sube hasta la zona 101–106 tras estar fuera (previo_fuera): toca sin llegar al 50 % (103.5) → tocada
    toca = POI_BASE + [(98.5, 101.5, 98, 100.5), (100.5, 100.8, 99, 100)]
    e = [x for x in calcular(velas(toca), "wick_poi") if x["idx"] == 3][0]
    assert e["estado"] == "tocada" and e["primer_toque"] == 7 and e["idx_fin"] is None
    # llega al 50 % → mitigada en esa vela
    mit = POI_BASE + [(98.5, 104, 98, 103.5)]
    e = [x for x in calcular(velas(mit), "wick_poi") if x["idx"] == 3][0]
    assert e["estado"] == "mitigada" and e["idx_fin"] == 7
    # un cierre más allá del borde lejano (107 > 106) → invalidada
    inv = POI_BASE + [(98.5, 108, 98, 107)]
    e = [x for x in calcular(velas(inv), "wick_poi") if x["idx"] == 3][0]
    assert e["estado"] == "invalidada" and e["idx_fin"] == 7


def test_wick_poi_no_repite_la_mecha_que_ya_es_el_extremo():
    df = velas(POI_BASE)
    r = smc.detectar(df, "M15", {"N_PIVOTE": 1, "N_IRL": 1, "ATR_VENTANA": 3})
    r["zonas"].append({"mecha_poi": True, "idx_ob": 3, "signo": -1})       # el Extremo ya es esa mecha
    els = smc.capa_wick_poi(df, r, {**smc.CONFIG}, "M15")
    assert [e for e in els if e["idx"] == 3] == []


def test_wick_poi_anti_futuro():
    _anti_futuro("wick_poi")


# ---------------------------------------------------------------------------
# #35c FVG invertido
# ---------------------------------------------------------------------------
# FVG alcista en idx 4 (low[4] = 104 > high[2] = 101): rango 101–104, idx_ini = 2. ATR ≈ 2 → 3 puntos >= 0.3 ATR.
FVG_BASE = [(100, 101, 99, 100), (100, 101.5, 99.5, 100.5), (100.5, 101, 99.8, 100.8), (100.8, 105, 100.5, 104.5),
            (104.5, 106, 104, 105.5), (105.5, 106.5, 105, 106)]


def _fvg(df):
    return calcular(df, "fvg_breaker")


def test_fvg_invertido_exige_cierre_mas_alla_del_borde_lejano():
    # una mecha por debajo de 101 NO invierte; un cierre por debajo sí (vela 7)
    mecha = velas(FVG_BASE + [(106, 106.2, 100.5, 105)])
    assert _fvg(mecha) == []
    inv = velas(FVG_BASE + [(106, 106.2, 100.5, 105), (105, 105.2, 99, 100)])
    e = [x for x in _fvg(inv) if x["idx_fvg"] == 4]
    assert len(e) == 1
    e = e[0]
    assert (e["dir"], e["dir_orig"], e["bajo"], e["alto"]) == (-1, 1, 101.0, 104.0)      # toma la dirección contraria
    assert (e["idx_ini"], e["idx"], e["conocido_en"]) == (2, 7, 7) and e["idx_fin"] is None


def test_fvg_invertido_marca_el_primer_retorno_y_muere_al_cerrar_al_otro_lado():
    base = FVG_BASE + [(106, 106.2, 100.5, 105), (105, 105.2, 99, 100)]
    # retorno: high >= 101 en la vela siguiente, sin cerrar sobre 104
    ret = velas(base + [(100, 101.5, 98.5, 99.5)])
    e = [x for x in _fvg(ret) if x["idx_fvg"] == 4][0]
    assert e["idx_ret"] == 8 and e["idx_fin"] is None and (8, "retorno") in e["eventos"]
    # cierre > 104 (otro lado) → deja de vivir en esa vela
    muerto = velas(base + [(100, 101.5, 98.5, 99.5), (99.5, 106, 99, 105.5)])
    e = [x for x in _fvg(muerto) if x["idx_fvg"] == 4][0]
    assert e["idx_fin"] == 9 and e["eventos"][-1] == (9, "cerrado")


def test_fvg_bajista_invertido_es_el_espejo():
    inv = velas(FVG_BASE + [(106, 106.2, 100.5, 105), (105, 105.2, 99, 100)])
    esp = smc_espejo([tuple(v) for v in inv[["open", "high", "low", "close"]].to_numpy()])
    e = [x for x in _fvg(esp) if x["idx_fvg"] == 4][0]
    assert (e["dir"], e["dir_orig"], e["idx"]) == (1, -1, 7)


def test_fvg_invertido_anti_futuro():
    _anti_futuro("fvg_breaker")


# ---------------------------------------------------------------------------
# #35d Ruptura falsa
# ---------------------------------------------------------------------------
# Pivote alto en idx 2 (high 110), confirmado en idx 3 (n=1).
FALSA_BASE = [(100, 104, 99, 103), (103, 107, 102, 106), (106, 110, 105, 108), (108, 109, 104, 105)]


def test_ruptura_falsa_cierra_fuera_y_vuelve_dentro_en_3_velas():
    df = velas(FALSA_BASE + [(105, 112, 105, 111), (111, 111.5, 106, 107)])          # cierra 111 > 110; vuelve a 107
    e = [x for x in calcular(df, "modelos_trampa") if x["idx_pivote"] == 2]
    assert len(e) == 1
    assert (e[0]["idx_ruptura"], e[0]["idx"], e[0]["conocido_en"], e[0]["dir"], e[0]["nivel"]) == (4, 5, 5, -1, 110.0)
    # vuelve en la 3.ª vela siguiente (todavía vale) y en la 4.ª ya no
    tres = velas(FALSA_BASE + [(105, 112, 105, 111), (111, 113, 110.5, 112), (112, 114, 111, 113), (113, 113.5, 106, 107)])
    assert [x["idx"] for x in calcular(tres, "modelos_trampa") if x["idx_pivote"] == 2] == [7]
    cuatro = velas(FALSA_BASE + [(105, 112, 105, 111), (111, 113, 110.5, 112), (112, 114, 111, 113),
                                 (113, 115, 112.5, 114), (114, 114.5, 106, 107)])
    assert [x for x in calcular(cuatro, "modelos_trampa") if x["idx_pivote"] == 2] == []


def test_ruptura_falsa_no_es_un_lg_y_el_espejo_es_dir_positiva():
    lg = velas(FALSA_BASE + [(105, 112, 104, 109), (109, 109.5, 106, 107)])            # solo la mecha pasa de 110
    assert [x for x in calcular(lg, "modelos_trampa") if x["idx_pivote"] == 2] == []
    ok = FALSA_BASE + [(105, 112, 105, 111), (111, 111.5, 106, 107)]
    esp = smc_espejo(ok)
    e = [x for x in calcular(esp, "modelos_trampa") if x["idx_pivote"] == 2][0]
    assert (e["dir"], e["tipo"], e["idx"]) == (1, "bajo", 5)


def test_ruptura_falsa_anti_futuro():
    _anti_futuro("modelos_trampa")


# ---------------------------------------------------------------------------
# #35 Trendline de liquidez
# ---------------------------------------------------------------------------
def zigzag(cierres, med=0.5):
    return velas([(c, c + med, c - med, c) for c in cierres])


# mínimos 99.5 / 101.5 / 103.5 en las velas 1, 3 y 5 (pendiente 1.0); el 3.º se confirma en la vela 6
TL_BASE = [112, 100, 112, 102, 112, 104, 112]
CFG_TL = {"TL_TOL_ATR": 0.05}


def _tl(df, cfg=CFG_TL):
    return calcular(df, "trendline_liquidez", cfg)


def test_trendline_une_tres_minimos_ascendentes_y_se_confirma_con_el_tercero():
    ls = _tl(zigzag(TL_BASE))
    sop = [x for x in ls if x["tipo"] == "soporte"]
    assert len(sop) == 1
    e = sop[0]
    assert e["pivotes"] == [(1, 99.5), (3, 101.5), (5, 103.5)]
    assert (e["i0"], e["p0"], e["pendiente"]) == (1, 99.5, pytest.approx(1.0))
    assert e["conocido_en"] == 6 and e["eventos"][0] == (6, "tercer pivote") and e["idx_fin"] is None
    assert (e["i1"], e["p1"]) == (6, pytest.approx(104.5))              # prolongada hasta la última vela


def test_trendline_rechaza_el_tercer_pivote_fuera_de_tolerancia():
    assert [x for x in _tl(zigzag([112, 100, 112, 102, 112, 108, 112])) if x["tipo"] == "soporte"] == []


def test_trendline_barrido_es_mecha_fuera_con_cierre_dentro_y_la_rompe_un_cierre_fuera():
    df = velas([(c, c + 0.5, c - 0.5, c) for c in TL_BASE]
               + [(112, 112.5, 105.0, 111),          # idx 7: la recta vale 105.5; mecha a 105 y cierra dentro → barrido
                  (111, 112, 110.5, 111.5),
                  (111.5, 112, 99, 100)])            # idx 9: cierra bajo la recta (107.5) → rota
    e = [x for x in _tl(df) if x["tipo"] == "soporte"][0]
    nombres = [(t, n) for t, n in e["eventos"] if n in ("barrido", "rota")]
    assert nombres == [(7, "barrido"), (9, "rota")]
    assert e["idx_fin"] == 9 and (e["i1"], e["p1"]) == (9, pytest.approx(107.5))


def test_trendline_se_mantiene_una_semana_desde_su_ultimo_evento_y_otro_toque_marca_otro_barrido():
    plano = [(112, 112.5, 111.5, 112)] * 8                              # sin eventos: vence 5+1 velas después
    df = velas([(c, c + 0.5, c - 0.5, c) for c in TL_BASE] + plano)
    e = [x for x in _tl(df, {**CFG_TL, "TL_MEMORIA": {"M15": 5}}) if x["tipo"] == "soporte"][0]
    assert e["eventos"][-1] == (12, "vence") and e["idx_fin"] == 12
    # con memoria larga sigue viva, y un segundo toque dentro del plazo marca otro barrido
    dos = velas([(c, c + 0.5, c - 0.5, c) for c in TL_BASE]
                + [(112, 112.5, 105.0, 111), (111, 112, 110.5, 111.5), (111.5, 112, 107.0, 111),
                   (111, 112, 110, 111.5), (111.5, 112, 109.0, 111)])
    e = [x for x in _tl(dos, {**CFG_TL, "TL_MEMORIA": {"M15": 50}}) if x["tipo"] == "soporte"][0]
    assert [t for t, n in e["eventos"] if n == "barrido"] == [7, 9, 11]
    assert e["idx_fin"] is None


def test_trendline_resistencia_espejo_con_maximos_descendentes():
    esp = smc_espejo([(c, c + 0.5, c - 0.5, c) for c in TL_BASE])
    res_ = [x for x in _tl(esp) if x["tipo"] == "resistencia"]
    assert len(res_) == 1 and res_[0]["pendiente"] == pytest.approx(-1.0) and res_[0]["conocido_en"] == 6


def test_trendline_anti_futuro():
    _anti_futuro("trendline_liquidez")


# ---------------------------------------------------------------------------
# #35e Figuras (paso 1)
# ---------------------------------------------------------------------------
DOBLE_TECHO = [100, 110, 105, 100, 97, 95, 97, 100, 104, 107, 109, 110.2, 105, 100, 90]      # picos 110.5 / 110.7
HCH = [100, 108, 104, 100, 104, 112, 120, 112, 104, 100.5, 104, 106, 108.2, 104, 95, 90]


def _fig(cierres, figura=None):
    els = calcular(zigzag(cierres), "figuras")
    return [e for e in els if figura is None or e["figura"] == figura]


def test_doble_techo_dos_picos_iguales_con_valle_y_se_completa_al_romper_el_cuello():
    f = _fig(DOBLE_TECHO, "doble_techo")
    assert len(f) == 1
    e = f[0]
    assert e["pivotes"] == [(1, 110.5), (11, 110.7)] and e["dir"] == -1
    assert e["cuello"] == [(5, 94.5)]                                    # el valle entre ambos picos
    assert e["conocido_en"] == 12 and e["eventos"] == [(14, "completa")] and e["idx_fin"] == 14


def test_doble_techo_exige_10_velas_picos_a_la_par_y_valle_de_1_atr():
    corto = [100, 110, 100, 95, 97, 103, 108, 110.2, 105, 100, 90]       # solo 6 velas entre picos
    assert _fig(corto, "doble_techo") == []
    desiguales = list(DOBLE_TECHO); desiguales[11] = 112                  # el 2.º pico queda 1.5 por encima (> 0.2 ATR)
    assert _fig(desiguales, "doble_techo") == []
    sin_valle = [100, 110, 109.5, 109, 108.8, 108.9, 109.2, 109.4, 109.6, 109.8, 109.9, 110.2, 105, 100, 90]
    assert _fig(sin_valle, "doble_techo") == []                           # el valle no baja 1 ATR


def test_doble_suelo_es_el_espejo_y_su_cuello_se_rompe_hacia_arriba():
    esp = smc_espejo([(c, c + 0.5, c - 0.5, c) for c in DOBLE_TECHO])
    f = [e for e in calcular(esp, "figuras") if e["figura"] == "doble_suelo"]
    assert len(f) == 1 and f[0]["dir"] == 1 and f[0]["eventos"] == [(14, "completa")]


def test_hombro_cabeza_hombro_con_cuello_inclinado_y_su_inverso():
    f = _fig(HCH, "hch")
    assert len(f) == 1
    e = f[0]
    assert [i for i, _ in e["pivotes"]] == [1, 6, 12] and e["dir"] == -1
    assert e["cuello"] == [(3, 99.5), (9, 100.0)] and e["conocido_en"] == 13
    assert e["eventos"] == [(14, "completa")]
    inv = [x for x in calcular(smc_espejo([(c, c + 0.5, c - 0.5, c) for c in HCH]), "figuras") if x["figura"] == "hch_inverso"]
    assert len(inv) == 1 and inv[0]["dir"] == 1 and inv[0]["eventos"] == [(14, "completa")]


def test_hch_exige_cabeza_mayor_y_hombros_parecidos():
    plana = list(HCH); plana[6] = 109                                     # la cabeza no supera a los hombros
    assert _fig(plana, "hch") == []
    torcida = list(HCH); torcida[12] = 115                                # hombros muy distintos
    assert _fig(torcida, "hch") == []


def test_figuras_anti_futuro():
    _anti_futuro("figuras")


# ---------------------------------------------------------------------------
# #35e Figuras, paso 2 (dos líneas), triple techo/suelo, bandera, estados y umbrales por temporalidad
# ---------------------------------------------------------------------------
def dos_lineas(sh, sl, n=6, h0=120.0, l0=90.0):
    """Zigzag con un máximo en cada vela impar (h0 + sh·j) y un mínimo en cada par (l0 + sl·j)."""
    cierres = [105.0]
    for j in range(1, 2 * n):
        cierres.append(h0 + sh * j if j % 2 else l0 + sl * j)
    return cierres


def _fig2(cierres, figura, cfg=None):
    return [e for e in calcular(zigzag(cierres), "figuras", cfg) if e["figura"] == figura]


@pytest.mark.parametrize("sh, sl, figura, sesgo", [
    (0, 0, "rect", 0), (0, 1, "tri_a", 1), (-1, 0, "tri_d", -1), (-1, 1, "tri_s", 0),
    (0.5, 1, "cuna_a", -1), (-1, -0.5, "cuna_d", 1), (1, 1, "canal", 0)])
def test_figuras_de_dos_lineas_se_clasifican_por_pendiente(sh, sl, figura, sesgo):
    fs = _fig2(dos_lineas(sh, sl), figura)
    assert fs, figura
    e = fs[0]
    assert e["dir"] == sesgo and e["estado"] == "en formación" and e["eventos"] == [] and e["ruptura_dir"] == 0
    assert len(e["sup"]) == 2 and len(e["inf"]) == 2 and e["cuello"] == []
    assert e["idx_ini"] == min(i for i, _ in e["pivotes"])
    # solo sale esa figura (y no otra de dos líneas) con esas pendientes
    otras = {x["figura"] for x in calcular(zigzag(dos_lineas(sh, sl)), "figuras")
             if x["figura"] in ("rect", "canal", "tri_a", "tri_d", "tri_s", "cuna_a", "cuna_d")}
    assert otras == {figura}


def test_una_figura_que_se_abre_o_con_pivotes_intermedios_fuera_de_la_recta_no_cuenta():
    assert [x for x in calcular(zigzag(dos_lineas(1, -1)), "figuras")
            if x["figura"] in ("rect", "canal", "tri_a", "tri_d", "tri_s", "cuna_a", "cuna_d")] == []   # se abre
    cierres = dos_lineas(0, 0)
    cierres[5] = 128.0                                      # el máximo intermedio queda lejos de la recta de los extremos
    cierres[9] = 120.0
    e = [x for x in calcular(zigzag(cierres), "figuras") if x["figura"] == "rect"]
    assert all(x["pivotes"][0][0] != 1 or len(x["sup"]) == 2 for x in e)
    assert [x for x in e if {1, 5, 9} <= {i for i, _ in x["pivotes"]}] == []


def test_figura_completa_con_un_cierre_fuera_de_una_linea_y_vence_si_no_rompe_en_2_longitudes():
    rect = dos_lineas(0, 0, n=3)                       # figura confirmada en t0 = 5 (longitud 3: rompe a más tardar en 11)
    arriba = _fig2(rect + [125.0], "rect")[0]
    assert arriba["estado"] == "completa" and arriba["ruptura_dir"] == 1 and arriba["eventos"] == [(len(rect), "completa")]
    abajo = _fig2(rect + [85.0], "rect")[0]
    assert abajo["estado"] == "completa" and abajo["ruptura_dir"] == -1
    # sin romper: longitud 3 (pivotes 1–4) → «vencida» al pasar t0 + 2·3 = 11, o sea en la vela 12
    e = _fig2(dos_lineas(0, 0, n=10), "rect")[0]
    assert (e["conocido_en"], e["eventos"]) == (5, [(12, "vencida")]) and e["estado"] == "vencida"
    assert e["ruptura_dir"] == 0
    # tras vencer, otra figura puede reutilizar sus pivotes
    assert len(_fig2(dos_lineas(0, 0, n=10), "rect")) > 1


def test_bandera_impulso_de_3_atr_seguido_de_canal_pequeno_en_contra():
    impulso = [100, 100.2, 100, 100.2, 100, 99, 107, 114, 122, 130]
    flag = [123, 129, 122, 128, 121, 127, 120]
    fs = _fig2(impulso + flag, "bandera")
    assert fs
    e = fs[0]
    assert e["dir"] == 1 and e["estado"] == "en formación" and e["pivotes"][0][0] == 5 and e["pivotes"][1][0] == 9
    assert e["sup"][0][0] == 9 and e["conocido_en"] == 15 and len(e["sup"]) == len(e["inf"]) == 2
    rota = _fig2(impulso + flag + [131.0], "bandera")[0]
    assert rota["estado"] == "completa" and rota["ruptura_dir"] == 1                  # sigue el impulso
    # el espejo es una bandera bajista
    esp = calcular(smc_espejo([(c, c + 0.5, c - 0.5, c) for c in impulso + flag]), "figuras")
    assert [x["dir"] for x in esp if x["figura"] == "bandera"][:1] == [-1]


def test_bandera_exige_impulso_de_3_atr_y_retroceso_de_a_lo_sumo_la_mitad():
    suave = [100, 100.2, 100, 100.2, 100, 99, 101, 103, 105, 107] + [100, 106, 99, 105, 98, 104, 97]
    assert _fig2(suave, "bandera") == []                                    # impulso de solo ~8 puntos (< 3 ATR)
    profundo = [100, 100.2, 100, 100.2, 100, 99, 107, 114, 122, 130] + [105, 129, 104, 128, 103, 127, 102]
    assert _fig2(profundo, "bandera") == []                                 # retrocede más del 50 % del impulso


TRIPLE = np.interp(np.arange(31), [0, 1, 6, 12, 17, 23, 27, 30], [100, 110, 95, 110.2, 95.2, 110.1, 100, 90]).tolist()


def test_triple_techo_y_suelo_con_cuello_en_el_valle_mas_bajo():
    f = [e for e in calcular(zigzag(TRIPLE), "figuras") if e["figura"] == "triple_techo"]
    assert len(f) == 1
    e = f[0]
    assert [i for i, _ in e["pivotes"]] == [1, 12, 23] and e["dir"] == -1
    assert e["cuello"] == [(6, pytest.approx(94.5))]                          # el valle de 95 (el otro, 95.2, es más alto)
    assert e["estado"] == "completa" and e["ruptura_dir"] == -1 and e["conocido_en"] == 24
    esp = [x for x in calcular(smc_espejo([(c, c + 0.5, c - 0.5, c) for c in TRIPLE]), "figuras")
           if x["figura"] == "triple_suelo"]
    assert len(esp) == 1 and esp[0]["dir"] == 1 and esp[0]["ruptura_dir"] == 1


def test_triple_techo_exige_picos_a_la_par_10_velas_entre_cada_par_y_valles_de_1_atr():
    desigual = list(TRIPLE); desigual[23] = 113.0                             # el 3.er pico se separa > 0.2 ATR
    assert [e for e in calcular(zigzag(desigual), "figuras") if e["figura"] == "triple_techo"] == []
    cerca = np.interp(np.arange(24), [0, 1, 6, 9, 14, 23], [100, 110, 95, 110.2, 95.2, 110.1]).tolist()
    assert [e for e in calcular(zigzag(cerca), "figuras") if e["figura"] == "triple_techo"] == []   # 3 velas entre picos
    sin_valle = np.interp(np.arange(31), [0, 1, 6, 12, 17, 23, 27, 30],
                          [100, 110, 109.5, 110.2, 95.2, 110.1, 100, 90]).tolist()
    assert [e for e in calcular(zigzag(sin_valle), "figuras") if e["figura"] == "triple_techo"] == []


def test_umbral_de_hombros_por_temporalidad_m15_0_3_h1_y_h4_0_8():
    assert smc.CONFIG["HCH_HOMBROS_ATR"] == {"M15": 0.3, "H1": 0.8, "H4": 0.8}
    for clave in ("DT_TOL_ATR", "DT_SEP_VELAS", "DT_VALLE_ATR", "HCH_CABEZA_ATR", "FIG_TOL_ATR", "FIG_PLANA",
                  "FIG_PARALELO", "FLAG_IMPULSO_ATR", "FLAG_RETROCESO", "FIG_VENCE_X"):
        assert set(smc.CONFIG[clave]) == {"M15", "H1", "H4"} and len(set(smc.CONFIG[clave].values())) == 1, clave
    base = calcular(zigzag(HCH), "figuras")
    atr = smc.detectar(zigzag(HCH), "M15", {"N_PIVOTE": 1, "N_IRL": 1, "ATR_VENTANA": 3})["atr"][13]
    asimetrico = list(HCH); asimetrico[12] = 108.2 + 0.5 * atr            # hombros a 0.5 ATR de diferencia
    df = zigzag(asimetrico)
    r = smc.detectar(df, "M15", {"N_PIVOTE": 1, "N_IRL": 1, "ATR_VENTANA": 3})
    full = dict(smc.CONFIG)
    hch = lambda tf: [e for e in smc.capa_figuras(df, r, full, tf) if e["figura"] == "hch"]
    assert hch("M15") == [] and len(hch("H1")) == 1 and len(hch("H4")) == 1


def test_figuras_dos_lineas_anti_futuro():
    _anti_futuro("figuras", seed=2)
