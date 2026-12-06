"""Tests del núcleo SMC con velas armadas a mano (pytest).

Los escenarios usan parámetros pequeños (pivote n=1, ATR de 3 velas) para que las
secuencias sean cortas y legibles. Cada vela es (open, high, low, close).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smc_nucleo as smc  # noqa: E402

CFG = {"N_PIVOTE": 1, "N_IRL": 1, "ATR_VENTANA": 3, "DESPLAZ_ATR": 0.5,
       "EDAD_MAX": {"M15": 1000}}


def velas(lista):
    idx = pd.date_range("2026-01-01", periods=len(lista), freq="15min", tz="UTC")
    return pd.DataFrame(lista, columns=["open", "high", "low", "close"], index=idx).astype(float)


def espejo(df, k=100.0):
    """Refleja los precios (compra <-> venta): o'=k-o, h'=k-l, l'=k-h, c'=k-c."""
    return pd.DataFrame({"open": k - df["open"], "high": k - df["low"],
                         "low": k - df["high"], "close": k - df["close"]}, index=df.index)


def tipos(res, tipo):
    return [e for e in res["eventos"] if e["tipo"] == tipo]


# ---------------------------------------------------------------------------
# Escenarios
# ---------------------------------------------------------------------------
# Pivote alto W=45 (idx1). Caída hasta el strong low 22 (idx4, vela con OB bajista),
# impulso sin retrocesos internos y BOS en idx8 (cierre 49.5 > 45).
BASE_IMPULSO = [
    (40, 40.5, 39.5, 40), (40, 45, 39.8, 44), (44, 44.2, 41, 41.5), (41.5, 41.6, 30, 30.5),
    (30.5, 30.8, 22, 22.5), (22.5, 40, 22.4, 39.5), (39.5, 44, 39, 43.5), (43.5, 44.5, 43, 44.4),
    (44.4, 50, 44, 49.5),
]
# Igual pero el impulso tiene un HL interno bien separado del Extremo (vela 7, mín 36.5). Los máximos de las velas
# 5-8 suben sin parar (40, 40.5, 41, 44): no queda ningún pivote alto libre entre el 45 y el BOS, así que el BOS
# (referencia = último pivote libre) rompe el 45 en idx10 y el Decisional existe.
CON_HL_INTERNO = [
    (40, 40.5, 39.5, 40), (40, 45, 39.8, 44), (44, 44.2, 41, 41.5), (41.5, 41.6, 30, 30.5),
    (30.5, 30.8, 22, 22.5), (22.5, 40, 22.4, 39.5), (39.5, 40.5, 38.5, 38.8),
    (38.8, 41, 36.5, 36.9), (36.9, 44, 36.8, 43.5), (43.5, 44.5, 43, 44.0),
    (44, 50, 43.8, 49.5),
]


# ---------------------------------------------------------------------------
# BOS vs LG
# ---------------------------------------------------------------------------
PREVIA_LG = [(10, 10.5, 9.5, 10), (10, 12, 9.8, 11), (11, 11.5, 10, 10.2), (10.2, 11, 9.8, 10.5)]


def test_mecha_que_cierra_dentro_es_lg_no_bos():
    df = velas(PREVIA_LG + [(10.5, 12.6, 10.4, 11.0)])   # mecha 12.6 > 12, cierra 11
    r = smc.detectar(df, "M15", CFG)
    lg = tipos(r, "LG")
    assert len(lg) == 1 and lg[0]["lado"] == "alto" and lg[0]["nivel"] == 12
    assert tipos(r, "BOS") == [] and r["sesgo"] == "rango"


def test_cierre_de_cuerpo_sobre_el_high_es_bos():
    df = velas(PREVIA_LG + [(10.5, 12.8, 10.4, 12.5)])   # cierra 12.5 > 12
    r = smc.detectar(df, "M15", CFG)
    bos = tipos(r, "BOS")
    assert len(bos) == 1 and bos[0]["dir"] == 1 and bos[0]["idx"] == 4
    assert tipos(r, "LG") == [] and r["sesgo"] == "alcista"


def test_bos_bajista_espejo():
    r = smc.detectar(espejo(velas(PREVIA_LG + [(10.5, 12.8, 10.4, 12.5)])), "M15", CFG)
    assert [e["dir"] for e in tipos(r, "BOS")] == [-1] and r["sesgo"] == "bajista"


# ---------------------------------------------------------------------------
# OB Extremo vs Decisional
# ---------------------------------------------------------------------------
def test_un_solo_poi_cuando_no_hay_hl_interno():
    r = smc.detectar(velas(BASE_IMPULSO), "M15", CFG)
    assert [z["tipo"] for z in r["zonas"]] == ["Extremo"]
    z = r["zonas"][0]
    assert (z["bajo"], z["alto"]) == (22.0, 30.8) and z["idx_ob"] == 4
    assert z["medio"] == pytest.approx(26.4)
    assert (z["cuerpo_bajo"], z["cuerpo_alto"]) == (22.5, 30.5)   # cuerpo de la vela bajista
    assert z["entrada"] == 30.8                                     # entrada en el borde
    assert z["dir"] == "COMPRA" and z["r2"] is True


def test_extremo_y_decisional_cuando_hay_hl_interno_separado():
    r = smc.detectar(velas(CON_HL_INTERNO), "M15", CFG)
    por_tipo = {z["tipo"]: z for z in r["zonas"]}
    assert set(por_tipo) == {"Extremo", "Decisional"}
    ext, dec = por_tipo["Extremo"], por_tipo["Decisional"]
    assert (ext["bajo"], ext["alto"]) == (22.0, 30.8)
    assert (dec["bajo"], dec["alto"]) == (36.5, 41.0) and dec["idx_ob"] == 7
    assert dec["bajo"] - ext["alto"] >= 0.5 * dec["atr"]            # separación >= 0.5 ATR


def test_decisional_se_descarta_si_esta_a_menos_de_medio_atr():
    lista = list(CON_HL_INTERNO)
    # HL interno pegado al Extremo (mín 31.0): separación 0.2 < 0.5 ATR
    lista[5] = (22.5, 33, 22.4, 32.5)
    lista[6] = (32.5, 33.5, 31.5, 31.8)
    lista[7] = (31.8, 32.0, 31.0, 31.2)
    lista[8] = (31.2, 44, 31.1, 43.5)
    r = smc.detectar(velas(lista), "M15", CFG)
    assert [z["tipo"] for z in r["zonas"]] == ["Extremo"]


def test_venta_es_espejo_de_compra():
    r = smc.detectar(espejo(velas(CON_HL_INTERNO)), "M15", CFG)
    por_tipo = {z["tipo"]: z for z in r["zonas"]}
    assert set(por_tipo) == {"Extremo", "Decisional"}
    assert por_tipo["Extremo"]["dir"] == "VENTA"
    assert (por_tipo["Extremo"]["bajo"], por_tipo["Extremo"]["alto"]) == pytest.approx((69.2, 78.0))
    assert por_tipo["Extremo"]["entrada"] == pytest.approx(69.2)   # borde inferior en ventas


def test_wick_poi_cuando_no_hay_vela_bajista_clara():
    lista = [(40, 40.5, 39.5, 40), (40, 45, 39.8, 44), (44, 44.2, 41, 41.5),
             (38, 39, 36, 38.5), (35, 36, 30, 35.5),       # velas alcistas: sin OB bajista
             (35.5, 47, 35.4, 46.5)]                        # BOS (46.5 > 45)
    r = smc.detectar(velas(lista), "M15", CFG)
    z = r["zonas"][0]
    assert z["tipo"] == "Extremo" and z["mecha_poi"] is True
    assert (z["bajo"], z["alto"]) == (30.0, 35.0)               # de la mecha al cuerpo


def test_entrada_en_el_50_por_ciento_configurable():
    r = smc.detectar(velas(BASE_IMPULSO), "M15", {**CFG, "ENTRADA": "50"})
    assert r["zonas"][0]["entrada"] == pytest.approx(26.4)


# ---------------------------------------------------------------------------
# Estados de zona (zona Extremo [22, 30.8], medio 26.4, creada en idx8)
# ---------------------------------------------------------------------------
def estados(extra, cfg=None):
    r = smc.detectar(velas(BASE_IMPULSO + extra), "M15", {**CFG, **(cfg or {})})
    z = r["zonas"][0]
    return z, [e for _, e in z["historial"]]


def test_en_formacion_mientras_haga_nuevos_maximos_y_luego_fresca():
    z, hist = estados([(49.5, 52, 49, 51.5)])
    assert hist == ["en_formacion"]                       # nuevo máximo: sigue en formación
    z, hist = estados([(49.5, 52, 49, 51.5), (51.5, 51.8, 50, 50.5)])
    assert hist == ["en_formacion", "fresca"]


FRESCA = [(49.5, 49.8, 48, 48.5), (48.5, 48.6, 40, 41), (41, 41.5, 35, 35.5)]   # idx9..11


def test_fresca_a_tocada_mecha_sin_llegar_al_50():
    z, hist = estados(FRESCA + [(35.5, 36, 29, 31)])      # mín 29 > 26.4
    assert hist == ["en_formacion", "fresca", "tocada"] and z["n_toques"] == 1


def test_tocada_a_mitigada_al_llegar_al_50():
    z, hist = estados(FRESCA + [(35.5, 36, 29, 31), (31, 31.5, 26, 27)])
    assert hist[-1] == "mitigada" and z["n_toques"] == 1


def test_permanecer_dentro_no_cuenta_como_segundo_toque():
    z, hist = estados(FRESCA + [(35.5, 36, 29, 31), (31, 31.2, 29.5, 30.5)])
    assert hist[-1] == "tocada" and z["n_toques"] == 1


def test_dos_toques_tras_salir_una_vela_completa_es_mitigada():
    z, hist = estados(FRESCA + [(35.5, 36, 29, 31),
                                (31, 40, 30.9, 39),            # sale: vela completa fuera
                                (39, 39.5, 29.5, 30)])         # 2º toque, sin llegar al 50%
    assert hist[-1] == "mitigada" and z["n_toques"] == 2


def test_invalidada_por_cierre_de_cuerpo_bajo_el_extremo():
    z, hist = estados(FRESCA[:1] + [(48.5, 48.6, 20, 21)])    # cierra 21 < 22
    assert hist[-1] == "invalidada"


def test_mecha_bajo_el_extremo_que_cierra_dentro_no_invalida():
    z, hist = estados(FRESCA + [(35.5, 36, 21, 25)])          # mecha a 21, cierra 25
    assert hist[-1] == "mitigada"                              # llegó al 50%, pero no invalidada


def test_vencida_por_edad_maxima():
    resto = [(49.5, 49.8, 48, 48.5)] + [(48.5, 49, 48, 48.6)] * 5
    z, hist = estados(resto, {"EDAD_MAX": {"M15": 3}})
    assert hist[-1] == "vencida"


def test_solo_fresca_y_tocada_son_candidatas():
    r = smc.detectar(velas(BASE_IMPULSO + FRESCA + [(35.5, 36, 29, 31)]), "M15", CFG)
    assert [z["estado"] for z in smc.candidatas(r, 31.0)] == ["tocada"]
    r = smc.detectar(velas(BASE_IMPULSO + FRESCA + [(35.5, 36, 29, 31), (31, 31.5, 26, 27)]), "M15", CFG)
    assert smc.candidatas(r, 27.0) == []


# ---------------------------------------------------------------------------
# Reglas R1-R4
# ---------------------------------------------------------------------------
def test_r1_barrido_de_liquidez_previo_marca_la_casilla():
    sin = smc.detectar(velas(BASE_IMPULSO), "M15", CFG)["zonas"][0]
    assert sin["r1"] is False
    # idx3 deja un pivote bajo (30); idx5 lo barre con mecha (29) y cierra dentro (30.5): LG
    lista = [(40, 40.5, 39.5, 40), (40, 45, 39.8, 44), (44, 44.2, 41, 41.5), (41.5, 41.6, 30, 30.5),
             (30.5, 36, 30.2, 35), (35, 35.5, 29, 30.5), (30.5, 40, 30.4, 39.5),
             (39.5, 45.8, 39.0, 45.5)]                          # BOS (45.5 > 45)
    r = smc.detectar(velas(lista), "M15", CFG)
    assert any(e["tipo"] == "LG" and e["lado"] == "bajo" for e in r["eventos"])
    assert r["zonas"] and all(z["r1"] for z in r["zonas"])


# Retroceso con IRL internas: mínimo menor 40 (idx10) y máximo menor 47 (idx11), dentro del TR (22-50)
CON_IRL = [(49.5, 49.8, 48, 48.5), (45, 45.2, 40, 41), (41, 47, 40.5, 46), (46, 46.5, 38, 38.5)]


def test_r3_irl_interna_formada_antes_del_primer_toque():
    z, _ = estados(CON_IRL + [(38.5, 38.6, 29, 30)])      # 1er toque en idx13, IRL conocida en idx11
    assert z["primer_toque"] == 13
    assert z["r3"] is True and z["r3_idx"] == 11


def test_r3_falla_si_el_toque_llega_antes_que_cualquier_irl():
    z, _ = estados([(49.5, 49.8, 25, 26)])                # toque inmediato; el máx 50 es borde del TR
    assert z["r3"] is False


def test_r3_ignora_irl_formadas_despues_del_primer_toque():
    z, hist = estados([(49.5, 49.8, 29, 31), (31, 38, 30.9, 37), (37, 37.5, 33, 33.5),
                       (33.5, 40, 33.2, 39), (39, 39.5, 36, 36.5)])
    assert hist[-1] == "tocada" and z["primer_toque"] == 9
    assert z["r3"] is False                               # el máx 40 (idx12) se formó tras el toque


def test_r4_puntaje_baja_al_mitigarse():
    r = smc.detectar(velas(BASE_IMPULSO + FRESCA + [(35.5, 36, 29, 31)]), "M15", CFG)
    z = r["zonas"][0]
    p_tocada = smc.puntaje(z)
    r = smc.detectar(velas(BASE_IMPULSO + FRESCA + [(35.5, 36, 29, 31), (31, 31.5, 26, 27)]), "M15", CFG)
    assert smc.puntaje(r["zonas"][0]) == p_tocada - 1


# ---------------------------------------------------------------------------
# EQH / EQL
# ---------------------------------------------------------------------------
EQ_BASE = [(10, 10.5, 9.5, 10), (10, 15, 9.8, 14), (14, 14.5, 11, 11.5), (11.5, 12, 10, 10.5),
           (10.5, 15.05, 10.2, 13), (13, 13.5, 11, 11.5)]


def test_eqh_dos_maximos_a_menos_de_0_1_atr():
    r = smc.detectar(velas(EQ_BASE), "M15", CFG)
    assert [(e["tipo"], e["idx1"], e["idx2"]) for e in r["eqs"]] == [("EQH", 1, 4)]
    assert r["eqs"][0]["precio"] == 15.05


def test_maximos_distintos_no_son_eqh():
    lista = list(EQ_BASE)
    lista[4] = (10.5, 16.5, 10.2, 13)
    assert smc.detectar(velas(lista), "M15", CFG)["eqs"] == []


def test_eql_es_el_espejo():
    r = smc.detectar(espejo(velas(EQ_BASE)), "M15", CFG)
    assert [e["tipo"] for e in r["eqs"]] == ["EQL"]


# ---------------------------------------------------------------------------
# CDC, TR, premium/descuento
# ---------------------------------------------------------------------------
CDC_BASE = BASE_IMPULSO + [(49.5, 49.8, 48, 48.5)]      # idx9 confirma el pivote alto 50 (idx8)


def test_cdc_lg_de_un_high_y_cierre_bajo_el_strong_low():
    lista = CDC_BASE + [(48.5, 51, 47, 48), (48, 48.2, 30, 31), (31, 31.5, 18, 19)]
    r = smc.detectar(velas(lista), "M15", CFG)
    cdc = tipos(r, "CDC")
    assert len(cdc) == 1 and cdc[0]["dir"] == -1 and cdc[0]["idx"] == 12
    assert r["sesgo"] == "bajista"
    assert r["tr"]["estado"] == "establecido" and r["tr"]["dir"] == -1   # el TR que abre el CDC


def test_ruptura_del_strong_low_sin_lg_no_es_cdc():
    lista = CDC_BASE + [(48.5, 49.5, 47, 48), (48, 48.2, 30, 31), (31, 31.5, 18, 19)]
    r = smc.detectar(velas(lista), "M15", CFG)
    assert tipos(r, "CDC") == []
    assert [e["dir"] for e in tipos(r, "BOS")] == [1, -1]


def test_tr_alcista_y_posicion_premium_descuento():
    r = smc.detectar(velas(BASE_IMPULSO), "M15", CFG)
    tr = r["tr"]
    assert (tr["dir"], tr["bajo"], tr["alto"], tr["estado"]) == (1, 22.0, 50.0, "en_formacion")
    assert smc.posicion_en_tr(36.0, tr) == pytest.approx(50.0)
    assert smc.posicion_en_tr(25.0, tr) < 50 < smc.posicion_en_tr(45.0, tr)
    r2 = smc.detectar(velas(BASE_IMPULSO + [(49.5, 53, 49, 52)]), "M15", CFG)
    assert r2["tr"]["alto"] == 53.0                         # el TR se extiende con nuevos máximos


ETIQ = [(10, 10.5, 9.5, 10), (10, 15, 9.8, 14), (14, 14.5, 11, 11.5), (11.5, 12, 10, 10.5),
        (10.5, 17, 10.2, 16), (16, 16.5, 13, 13.5), (13.5, 14, 11.5, 12), (12, 15.5, 11.8, 15)]


def test_etiquetas_de_estructura_hh_hl():
    r = smc.detectar(velas(ETIQ), "M15", CFG)
    assert [(p["idx"], p["etiqueta"]) for p in r["pivotes"]] == [(1, ""), (3, ""), (4, "HH"), (6, "HL")]


def test_etiquetas_de_estructura_ll_lh_en_el_espejo():
    r = smc.detectar(espejo(velas(ETIQ)), "M15", CFG)
    assert [(p["idx"], p["etiqueta"]) for p in r["pivotes"]] == [(1, ""), (3, ""), (4, "LL"), (6, "LH")]


# ---------------------------------------------------------------------------
# ESPECIFICACION_SMC.md, Bloque 1 (filas 1 a 10)
# ---------------------------------------------------------------------------
CON_CDC = CDC_BASE + [(48.5, 51, 47, 48), (48, 48.2, 30, 31), (31, 31.5, 18, 19)]        # CDC bajista en idx12
SIN_LG = CDC_BASE + [(48.5, 49.5, 47, 48), (48, 48.2, 30, 31), (31, 31.5, 18, 19)]       # BOS bajista en idx12
# LG del high en idx10, BOS alcista en idx12 (borra ese LG) y cierre bajo el nuevo strong low (45) en idx13
LG_ANTES_DEL_BOS = CDC_BASE + [(48.5, 51, 47, 48), (48, 48.5, 45, 46), (46, 55, 45.5, 54), (54, 54.2, 30, 31)]


# Igual que LG_ANTES_DEL_BOS pero sin el barrido del high (el máximo de idx10 no supera 50): ruptura contraria = BOS
BOS_CONTRARIO_SIN_LG = CDC_BASE + [(48.5, 49.5, 47, 48), (48, 48.5, 45, 46), (46, 55, 45.5, 54), (54, 54.2, 30, 31)]


def puntos(res, desde=0):
    return [(p["tipo"], p["idx"], p["precio"]) for p in res["puntos"] if p["conocido_en"] >= desde]


def test_fila1_el_rango_verdadero_incluye_el_salto_desde_el_cierre_anterior():
    r = smc.detectar(velas([(10, 11, 9, 10), (20, 21, 19, 20)]), "M15", {**CFG, "ATR_VENTANA": 1})
    assert r["atr"][1] == pytest.approx(11.0)                # |21 - 10|, no alto - bajo = 2
    assert smc.CONFIG["ATR_VENTANA"] == 14


def test_filas2_y_3_pivote_mayor_se_confirma_a_las_4_velas_y_el_menor_a_las_2():
    r = smc.detectar(serie_aleatoria(300), "M15")
    assert r["pivotes"] and r["irls"]
    assert {p["conocido_en"] - p["idx"] for p in r["pivotes"]} == {4}
    assert {p["conocido_en"] - p["idx"] for p in r["irls"]} == {2}


def weaks(res):
    """Registros del weak: (tipo, idx del extremo, precio, vela en que nace el tramo, vela en que termina)."""
    return [(p["tipo"], p["idx"], p["precio"], p["conocido_en"], p["idx_fin"])
            for p in res["puntos"] if p["tipo"].startswith("weak")]


def weak_en(res, t):
    """El weak vigente en la vela t (idx, precio) reconstruido solo con sus pasos <= t; None si no hay."""
    for p in reversed(res["puntos"]):
        if p["tipo"].startswith("weak") and p["conocido_en"] <= t and (p["idx_fin"] is None or p["idx_fin"] > t):
            pasos = [x for x in p["pasos"] if x[0] <= t]
            return p["tipo"], pasos[-1][1], pasos[-1][2]
    return None


def test_fila5_alza_strong_low_y_weak_high_es_el_maximo_actual_del_movimiento():
    r = smc.detectar(velas(BASE_IMPULSO), "M15", CFG)
    # el BOS rompe el pivote 45 (idx1), pero el weak es el techo actual: el máximo 50 de la vela del BOS
    assert puntos(r) == [("strong_low", 4, 22.0), ("weak_high", 8, 50.0)]
    assert weaks(r) == [("weak_high", 8, 50.0, 8, None)]


def test_fila5_el_weak_sigue_al_extremo_en_vivo_y_solo_hay_una_pareja_vigente():
    lista = BASE_IMPULSO + [(49.5, 52, 49, 51), (51, 51.5, 50, 50.5), (50.5, 55, 50, 54), (54, 54.5, 52, 53)]
    r = smc.detectar(velas(lista), "M15", CFG)
    (w,) = [p for p in r["puntos"] if p["tipo"].startswith("weak")]
    assert (w["tipo"], w["idx"], w["precio"], w["idx_fin"]) == ("weak_high", 11, 55.0, None)
    assert [(i, pr) for _, i, pr in w["pasos"]] == [(8, 50.0), (9, 52.0), (11, 55.0)]   # solo los extremos nuevos
    assert puntos(r)[0] == ("strong_low", 4, 22.0)                                        # el strong no cambia


@pytest.mark.parametrize("lista,tipo,strong", [(CON_CDC, "CDC", ("strong_high", 10, 51.0)),
                                               (SIN_LG, "BOS", ("strong_high", 8, 50.0))])
def test_fila5_baja_al_cambiar_de_sentido_el_weak_es_el_minimo_actual_y_el_tramo_anterior_cierra(lista, tipo, strong):
    r = smc.detectar(velas(lista), "M15", CFG)
    assert r["eventos"][-1]["tipo"] == tipo and r["eventos"][-1]["dir"] == -1
    assert puntos(r, desde=12) == [strong, ("weak_low", 12, 18.0)]        # mínimo en vivo, no el strong roto (22)
    alza, baja = weaks(r)
    assert alza[0] == "weak_high" and alza[4] == 12                       # el tramo alcista termina en la vela del cambio
    assert baja == ("weak_low", 12, 18.0, 12, None)                       # y solo el bajista queda vigente


def test_fila5_cambio_de_sentido_en_el_espejo_deja_strong_low_y_weak_high():
    r = smc.detectar(espejo(velas(CON_CDC)), "M15", CFG)
    assert [t for t, _, _ in puntos(r, desde=12)] == ["strong_low", "weak_high"]
    assert puntos(r, desde=12)[1] == ("weak_high", 12, pytest.approx(82.0))   # 100 - 18
    bajista, alcista = weaks(r)
    assert bajista[0] == "weak_low" and bajista[4] == 12 and alcista[4] is None


def test_fila5_weak_en_t_solo_usa_velas_hasta_t_en_alza_y_en_baja():
    """Casos armados a mano: el weak reconstruido en t con velas <= t es el mismo que con todas las velas."""
    alza = BASE_IMPULSO + [(49.5, 52, 49, 51), (51, 51.5, 50, 50.5), (50.5, 55, 50, 54), (54, 54.5, 52, 53)]
    for lista in (alza, CON_CDC, espejo(velas(CON_CDC)).values.tolist(), espejo(velas(alza)).values.tolist(),
                  SIN_LG):
        completo = smc.detectar(velas(lista), "M15", CFG)
        for t in range(len(lista)):
            parcial = smc.detectar(velas(lista[:t + 1]), "M15", CFG)
            assert weak_en(parcial, t) == weak_en(completo, t), (t, lista[t])
    # y a la baja el weak baja: espejo del alza
    r = smc.detectar(espejo(velas(alza)), "M15", CFG)
    (w,) = [p for p in r["puntos"] if p["tipo"].startswith("weak")]
    assert (w["tipo"], w["idx"], w["precio"]) == ("weak_low", 11, pytest.approx(45.0))


def test_las_erl_y_el_tp_final_siguen_usando_el_weak_anterior_el_nivel_roto():
    """`puntos_erl` conserva la definición anterior (weak = el nivel roto) para no cambiar zonas ni ERL."""
    r = smc.detectar(velas(BASE_IMPULSO), "M15", CFG)
    assert [(p["tipo"], p["idx"], p["precio"]) for p in r["puntos_erl"]] == [("strong_low", 4, 22.0),
                                                                           ("weak_high", 1, 45.0)]


def test_fila8_un_bos_entre_el_barrido_y_la_ruptura_ya_no_borra_el_lg_y_da_cdc():
    """El LG del high (idx10) sigue valiendo tras el BOS alcista de idx12: la ruptura del strong low en idx13 es CDC."""
    r = smc.detectar(velas(LG_ANTES_DEL_BOS), "M15", CFG)
    assert [e["idx"] for e in tipos(r, "LG") if e["lado"] == "alto"] == [10]
    assert [(e["idx"], e["dir"]) for e in tipos(r, "BOS")] == [(8, 1), (12, 1)]
    assert [(e["idx"], e["dir"]) for e in tipos(r, "CDC")] == [(13, -1)]


def test_fila8_sin_lg_la_misma_ruptura_sigue_siendo_bos():
    r = smc.detectar(velas(BOS_CONTRARIO_SIN_LG), "M15", CFG)
    assert tipos(r, "LG") == [] or all(e["lado"] != "alto" for e in tipos(r, "LG"))
    assert [(e["idx"], e["dir"]) for e in tipos(r, "BOS")] == [(8, 1), (12, 1), (13, -1)] and tipos(r, "CDC") == []


def test_fila8_un_cdc_si_reinicia_el_lg():
    """Tras un CDC el LG anterior ya no vale: un nuevo quiebre sin barrido nuevo es BOS."""
    r = smc.detectar(velas(CON_CDC + [(19, 30, 18.5, 29), (29, 29.5, 15, 16)]), "M15", CFG)
    assert [(e["idx"], e["dir"]) for e in tipos(r, "CDC")][0] == (12, -1)
    assert len(tipos(r, "CDC")) == 1


# ---------------------------------------------------------------------------
# Fila 6: la referencia del BOS es el ÚLTIMO pivote libre, no el más extremo
# ---------------------------------------------------------------------------
# Un máximo viejo y alto (60, idx1) nunca se rompe; la subida posterior forma un pivote 45 (idx6) y la vela idx8
# cierra sobre él. Con la regla anterior (el más extremo) el 60 bloqueaba el BOS para siempre.
MAXIMO_VIEJO_NO_BLOQUEA = [
    (40, 41, 39, 40), (40, 60, 39.5, 41), (41, 42, 38, 39), (39, 40, 30, 31),
    (31, 36, 30, 35), (35, 40, 34, 39), (39, 45, 38, 44), (44, 44.5, 40, 41),
    (41, 47, 40.5, 46),
]


def test_fila6_un_maximo_viejo_sin_romper_no_bloquea_el_bos():
    r = smc.detectar(velas(MAXIMO_VIEJO_NO_BLOQUEA), "M15", CFG)
    bos = tipos(r, "BOS")
    assert [(e["idx"], e["dir"], e["nivel"], e["idx_nivel"]) for e in bos][:1] == [(8, 1, 45.0, 6)]
    assert max(c for c in velas(MAXIMO_VIEJO_NO_BLOQUEA)["close"]) < 60          # el 60 nunca se rompió


def test_fila6_en_baja_un_minimo_viejo_tampoco_bloquea_el_bos():
    r = smc.detectar(espejo(velas(MAXIMO_VIEJO_NO_BLOQUEA)), "M15", CFG)
    assert [(e["idx"], e["dir"], e["nivel"], e["idx_nivel"]) for e in tipos(r, "BOS")][:1] == [(8, -1, 55.0, 6)]


def test_fila9_el_tr_establecido_es_el_que_abre_el_cdc_no_el_que_cierra():
    r = smc.detectar(velas(CON_CDC), "M15", CFG)
    cerrado, nuevo = r["trs"][-1], r["tr"]
    assert (cerrado["estado"], cerrado["idx_fin"], cerrado["cerrado_por"]) == ("en_formacion", 12, "CDC")
    assert (nuevo["estado"], nuevo["dir"], nuevo["idx_bos"], nuevo["idx_fin"]) == ("establecido", -1, 12, None)
    assert (nuevo["bajo"], nuevo["alto"]) == (18.0, 51.0)      # del strong point al extremo de la ruptura
    assert r["tr_trabajo"] is nuevo and r["tr_formacion"] is None


# strong low 5000 (idx3), BOS en idx5, HL interno 5100 (idx8) y BOS hasta 5300 (idx10)
CASO_FILA10 = [
    (5120, 5130, 5110, 5120), (5120, 5150, 5115, 5140), (5140, 5142, 5060, 5070), (5070, 5072, 5000, 5010),
    (5010, 5100, 5008, 5095), (5095, 5200, 5090, 5190), (5190, 5210, 5180, 5185), (5185, 5187, 5130, 5140),
    (5140, 5145, 5100, 5110), (5110, 5180, 5108, 5175), (5175, 5300, 5170, 5290),
]


def test_filas9_y_10_un_bos_no_reancla_el_tr():
    r = smc.detectar(velas(CASO_FILA10), "M15", CFG)
    assert [(e["tipo"], e["dir"], e["idx"]) for e in r["eventos"] if e["tipo"] != "LG"] == [
        ("BOS", 1, 5), ("BOS", 1, 10)]
    assert r["trs"] == [] and (r["tr"]["idx_ancla"], r["tr"]["idx_bos"]) == (3, 5)
    assert (r["tr"]["bajo"], r["tr"]["alto"]) == (5000.0, 5300.0)
    z = next(z for z in r["zonas"] if z["idx_creacion"] == 10 and z["tipo"] == "Extremo")
    # strong point (último tramo) y ancla del TR (origen de la tendencia) son distintos
    assert z["precio_fuerte"] == 5100.0 and r["tr"]["ancla"] == 5000.0
    assert (z["bajo"], z["alto"]) == (5100.0, 5145.0)
    assert z["tr_nac"] == {"bajo": 5000.0, "alto": 5300.0}                    # no 5100-5300
    assert z["pos_tr"] == pytest.approx((5122.5 - 5000) / 300 * 100) and z["etiqueta_pd"] == "descuento"


def test_filas9_y_10_el_caso_en_venta_es_el_espejo():
    r = smc.detectar(espejo(velas(CASO_FILA10), 10000.0), "M15", CFG)
    z = next(z for z in r["zonas"] if z["idx_creacion"] == 10 and z["tipo"] == "Extremo")
    assert z["tr_nac"] == {"bajo": 4700.0, "alto": 5000.0} and z["etiqueta_pd"] == "premium"


def test_fila9_un_bos_contrario_que_no_pierde_el_ancla_no_cierra_el_tr():
    r = smc.detectar(velas(BOS_CONTRARIO_SIN_LG), "M15", CFG)   # idx13: BOS bajista, cierre 31 > 22
    assert r["sesgo"] == "bajista" and r["trs"] == []
    assert (r["tr"]["dir"], r["tr"]["bajo"], r["tr"]["alto"], r["tr"]["idx_bos"]) == (1, 22.0, 55.0, 8)
    z = next(z for z in r["zonas"] if z["idx_creacion"] == 13)
    assert z["tr_nac"] == {"bajo": 22.0, "alto": 55.0}          # zona de BOS: el TR vigente


@pytest.mark.parametrize("lista,fin", [(SIN_LG, 12),                                     # con BOS en esa vela
                                       (BOS_CONTRARIO_SIN_LG + [(31, 31.5, 18, 19)], 14)])   # sin BOS ni CDC
def test_fila9_cerrar_mas_alla_del_ancla_cierra_el_tr_y_empieza_el_contrario(lista, fin):
    r = smc.detectar(velas(lista), "M15", CFG)
    cerrado, nuevo = r["trs"][-1], r["tr"]
    assert (cerrado["dir"], cerrado["idx_fin"], cerrado["cerrado_por"]) == (1, fin, "ancla")
    assert (nuevo["dir"], nuevo["estado"], nuevo["idx_bos"]) == (-1, "en_formacion", fin)
    assert (nuevo["bajo"], nuevo["alto"]) == (18.0, max(v[1] for v in lista))   # desde el máximo revertido
    assert r["tr_trabajo"] is None                              # sin CDC no hay TR establecido


# CDC bajista en idx12 (TR 18-51, establecido) -> nuevo mínimo -> retroceso -> idx15 cierra sobre el ancla 51 sin CDC
EXTIENDE = CON_CDC + [(19, 19.5, 12, 15)]
RETROCEDE = EXTIENDE + [(15, 40, 14.9, 39)]
PIERDE_ANCLA = RETROCEDE + [(39, 55, 38.9, 54)]
# LG del máximo 55 y cierre bajo el strong low 12: CDC bajista en idx18
NUEVO_CDC = PIERDE_ANCLA + [(54, 54.5, 50, 51), (51, 57, 50, 52), (52, 52.5, 5, 6)]


def test_fila9_el_tr_de_trabajo_sigue_al_precio_en_vivo():
    for lista, bajo in ((CON_CDC, 18.0), (EXTIENDE, 12.0), (RETROCEDE, 12.0)):
        tw = smc.detectar(velas(lista), "M15", CFG)["tr_trabajo"]
        assert (tw["idx_bos"], tw["ancla"], tw["bajo"], tw["alto"], tw["idx_fin"]) == (12, 51.0, bajo, 51.0, None)
    assert (tw["bajo"] + tw["alto"]) / 2 == 31.5                    # el 50 % también se mueve


def test_fila9_al_perder_el_ancla_el_tr_termina_en_esa_vela_y_no_hay_tr_de_trabajo_hasta_otro_cdc():
    r = smc.detectar(velas(PIERDE_ANCLA), "M15", CFG)
    assert r["eventos"][-1]["tipo"] == "BOS"                        # sin LG previo: no es CDC
    cerrado = r["trs"][-1]
    assert (cerrado["estado"], cerrado["idx_fin"], cerrado["cerrado_por"]) == ("establecido", 15, "ancla")
    assert (cerrado["bajo"], cerrado["alto"]) == (12.0, 51.0)       # congelado: la vela de cierre no lo estira
    assert r["tr_trabajo"] is None and r["tr_formacion"]["estado"] == "en_formacion"
    assert (r["tr"]["dir"], r["tr"]["ancla"], r["tr"]["alto"]) == (1, 12.0, 55.0)
    assert smc.detectar(velas(PIERDE_ANCLA + [(54, 54.5, 50, 51)]), "M15", CFG)["tr_trabajo"] is None
    r = smc.detectar(velas(NUEVO_CDC), "M15", CFG)
    assert r["eventos"][-1]["tipo"] == "CDC"
    assert (r["tr_trabajo"]["idx_bos"], r["tr_trabajo"]["ancla"], r["tr_trabajo"]["bajo"]) == (18, 57.0, 5.0)


def test_fila9_el_tr_de_un_cdc_va_del_origen_del_movimiento_a_la_vela_de_ruptura():
    """Ejemplo 5000-5215: CON_CDC reflejado y escalado (CDC alcista)."""
    m = 215 / 33
    df = velas(CON_CDC) * m
    k = 5000 + 51 * m
    df = pd.DataFrame({"open": k - df["open"], "high": k - df["low"], "low": k - df["high"],
                       "close": k - df["close"]}, index=df.index)
    r = smc.detectar(df, "M15", CFG)
    assert (r["eventos"][-1]["tipo"], r["eventos"][-1]["dir"]) == ("CDC", 1)
    tw = r["tr_trabajo"]
    assert (tw["ancla"], tw["bajo"], tw["alto"]) == pytest.approx((5000.0, 5000.0, 5215.0))
    assert r["eventos"][-1]["nivel"] == pytest.approx(k - 22 * m)    # el strong roto (5189) no es el ancla
    assert tw["ancla"] != pytest.approx(r["eventos"][-1]["nivel"])


def test_fila9_pasar_el_50_no_termina_el_tr_y_el_retroceso_se_guarda_como_dato():
    retroceso = BASE_IMPULSO + [(49.5, 49.8, 30, 31)]            # (50 - 30) / (50 - 22) = 71%
    r = smc.detectar(velas(retroceso), "M15", CFG)
    assert r["trs"] == [] and r["tr"]["idx_bos"] == 8
    assert (r["tr"]["bajo"], r["tr"]["alto"]) == (22.0, 50.0)     # un retroceso no mueve ni crea TR
    assert r["tr"]["retroceso_pct"] == r["tr"]["retroceso_max_pct"] == pytest.approx(20 / 28 * 100)
    r = smc.detectar(velas(retroceso + [(31, 53, 30.9, 49)]), "M15", CFG)       # nuevo extremo (solo mecha)
    assert r["tr"]["idx_bos"] == 8 and r["tr"]["alto"] == 53.0 and r["tr"]["retroceso_pct"] == 0.0
    assert r["tr"]["retroceso_max_pct"] == pytest.approx(20 / 28 * 100)


def test_fila10_zona_de_bos_se_mide_contra_su_tr_con_extremos_congelados():
    esperado = (26.4 - 22) / (50 - 22) * 100                     # TR 22-50 en la vela de nacimiento
    for lista in (BASE_IMPULSO, BASE_IMPULSO + [(49.5, 80, 49, 79)], CON_CDC):
        r = smc.detectar(velas(lista), "M15", CFG)
        z = next(z for z in r["zonas"] if z["idx_creacion"] == 8)
        assert z["tr_nac"] == {"bajo": 22.0, "alto": 50.0}
        assert z["pos_tr"] == pytest.approx(esperado) and z["etiqueta_pd"] == "descuento"


def test_fila10_zona_de_cdc_se_mide_contra_el_tr_nuevo():
    r = smc.detectar(velas(CON_CDC), "M15", CFG)
    z = next(z for z in r["zonas"] if z["evento"] == "CDC")
    assert (z["dir"], z["bajo"], z["alto"]) == ("VENTA", 48.5, 51.0)
    assert z["tr_nac"] == {"bajo": 18.0, "alto": 51.0}           # no el TR 22-51 que cierra el CDC
    assert z["pos_tr"] == pytest.approx((49.75 - 18) / (51 - 18) * 100) and z["etiqueta_pd"] == "premium"


def test_fila10_ejemplo_de_la_especificacion():
    pos = smc.posicion_en_tr((5005 + 5025) / 2, {"bajo": 5000.0, "alto": 5215.0})
    assert round(pos) == 7 and smc.clasificar_pd(pos) == "descuento"


# ---------------------------------------------------------------------------
# ESPECIFICACION_SMC.md, Bloque 2a (filas 11-14 y 16-21b)
# ---------------------------------------------------------------------------
CFG_RSI = {**CFG, "RSI_VENTANA": 3}
# La vela de la ruptura (idx3) es a la vez el extremo del tramo: strong point = vela del BOS
RUPTURA_ES_EXTREMO = [(40, 40.5, 39.5, 40), (40, 45, 39.8, 44), (44, 44.2, 41, 41.5), (41.5, 46, 35, 45.5)]


def test_filas11_y_12_siempre_hay_extremo_si_hay_strong_point():
    r = smc.detectar(velas(RUPTURA_ES_EXTREMO), "M15", CFG)
    z = r["zonas"][0]
    assert (z["tipo"], z["idx_ob"], z["idx_creacion"], z["mecha_poi"]) == ("Extremo", 3, 3, True)
    assert (z["bajo"], z["alto"]) == (35.0, 41.5)                    # la mecha: del extremo al cuerpo


def test_fila13_el_decisional_antes_del_50_existe_y_su_profundidad_se_congela_al_terminar_el_impulso():
    r = smc.detectar(velas(CON_HL_INTERNO), "M15", CFG)
    por_tipo = {z["tipo"]: z for z in r["zonas"]}
    assert por_tipo["Extremo"]["prof_pct"] is None
    assert por_tipo["Decisional"]["prof_pct"] == pytest.approx((50 - 38.75) / (50 - 22) * 100)   # antes del 50 %
    impulso = CON_HL_INTERNO + [(49.5, 55, 49, 54)]                  # el impulso sigue: nuevo extremo 55
    final = (55 - 38.75) / (55 - 22) * 100
    for lista in (impulso, impulso + [(54, 54.5, 52, 52.5), (52.5, 70, 52, 69)]):    # fresca y luego sube más
        z = next(z for z in smc.detectar(velas(lista), "M15", CFG)["zonas"]
                 if z["tipo"] == "Decisional" and z["idx_ob"] == 7)
        assert z["prof_pct"] == pytest.approx(final)


def test_fila14_fvg_del_mismo_sentido_cerca_del_ob_suma_a_las_confluencias():
    z = smc.detectar(velas(BASE_IMPULSO), "M15", CFG)["zonas"][0]    # OB idx4; hueco 30.8-39 en idx6
    assert z["fvg"] == {"idx": 6, "bajo": 30.8, "alto": 39.0} and "FVG" in z["confluencias"]
    venta = smc.detectar(espejo(velas(BASE_IMPULSO)), "M15", CFG)["zonas"][0]
    assert venta["signo"] == -1 and venta["fvg"]["idx"] == 6


@pytest.mark.parametrize("extra", [{"FVG_VINCULO_VELAS": 1}, {"FVG_MIN_ATR": 100}])
def test_fila14_el_fvg_no_filtra_la_zona_existe_aunque_no_cuente(extra):
    z = smc.detectar(velas(BASE_IMPULSO), "M15", {**CFG, **extra})["zonas"][0]
    assert z["fvg"] is None and "FVG" not in z["confluencias"]
    assert z["puntaje"] == smc.detectar(velas(BASE_IMPULSO), "M15", CFG)["zonas"][0]["puntaje"]


def test_fila14_fvg_que_se_completa_despues_del_bos_tambien_cuenta():
    lista = BASE_IMPULSO[:5] + [(22.5, 46, 22.4, 45.5), (45.5, 50, 39, 49)]     # BOS idx5, hueco en idx6
    z = smc.detectar(velas(lista), "M15", CFG)["zonas"][0]
    assert (z["idx_ob"], z["idx_creacion"], z["fvg"]["idx"]) == (4, 5, 6)


def test_fila16_se_guarda_el_barrido_que_cumple_r1_y_fila18_el_pivote_de_r3():
    lista = [(40, 40.5, 39.5, 40), (40, 45, 39.8, 44), (44, 44.2, 41, 41.5), (41.5, 41.6, 30, 30.5),
             (30.5, 36, 30.2, 35), (35, 35.5, 29, 30.5), (30.5, 40, 30.4, 39.5), (39.5, 45.8, 39.0, 45.5)]
    z = smc.detectar(velas(lista), "M15", CFG)["zonas"][0]
    assert z["r1_lg"] == {"idx": 5, "idx_nivel": 3, "nivel": 30.0}
    z, _ = estados(CON_IRL + [(38.5, 38.6, 29, 30)])
    assert z["r3_pivote"] == {"idx": 10, "precio": 40.0, "tipo": "bajo"}
    assert z["r1_lg"] is None


# Mínimo 30 (idx4) con caída fuerte y mínimo 29 (idx7) con caída suave: precio más bajo, RSI más alto
DIVERGENCIA = [(50, 50.5, 49.5, 50), (50, 55, 49.8, 54), (54, 54.2, 44, 44.5), (44.5, 44.6, 35, 35.5),
               (35.5, 35.6, 30, 31), (31, 40, 30.8, 39), (39, 39.2, 33, 33.5), (33.5, 33.6, 29, 32),
               (32, 50, 31.9, 49.5), (49.5, 57, 49, 56)]


@pytest.mark.parametrize("df,signo", [(velas(DIVERGENCIA), 1), (espejo(velas(DIVERGENCIA)), -1)])
def test_fila21_divergencia_rsi_en_compra_y_venta(df, signo):
    z = next(z for z in smc.detectar(df, "M15", CFG_RSI)["zonas"] if z["signo"] == signo and z["tipo"] == "Extremo")
    assert z["div_rsi"] is True and z["div_ref"] == {"idx": 7, "idx_previo": 4}
    assert "DIV RSI" in z["confluencias"]
    assert z["rsi_extremo"] is False                     # independiente de la fila 21b


def test_fila21_sin_pivote_anterior_o_sin_datos_de_rsi_no_hay_divergencia():
    assert smc.detectar(velas(BASE_IMPULSO), "M15", CFG_RSI)["zonas"][0]["div_rsi"] is False
    assert not any(z["div_rsi"] for z in smc.detectar(velas(DIVERGENCIA), "M15", CFG)["zonas"])   # RSI 14: sin datos


@pytest.mark.parametrize("df,signo,rsi", [(velas(BASE_IMPULSO), 1, 0.0), (espejo(velas(BASE_IMPULSO)), -1, 100.0)])
def test_fila21b_rsi_extremo_en_la_vela_del_ob(df, signo, rsi):
    z = smc.detectar(df, "M15", CFG_RSI)["zonas"][0]
    assert z["signo"] == signo and z["rsi_ob"] == pytest.approx(rsi) and z["rsi_extremo"] is True
    assert "RSI" in z["confluencias"] and z["div_rsi"] is False


def test_fila21b_umbrales_en_config_y_por_defecto_30_y_70():
    assert (smc.CONFIG["RSI_VENTANA"], smc.CONFIG["RSI_SOBREVENTA"], smc.CONFIG["RSI_SOBRECOMPRA"]) == (14, 30, 70)
    z = smc.detectar(velas(BASE_IMPULSO), "M15", {**CFG_RSI, "RSI_SOBREVENTA": -1})["zonas"][0]
    assert z["rsi_extremo"] is False


def test_fila21_rsi_es_el_mismo_calculo_del_codigo_anterior():
    c = serie_aleatoria(60)["close"]
    delta = c.diff()
    sube = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    baja = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    np.testing.assert_allclose(smc.rsi_media(c.to_numpy(), 14), (100 - (100 / (1 + sube / baja))).to_numpy())


# ---------------------------------------------------------------------------
# Liquidez: TP1 / TP final
# ---------------------------------------------------------------------------
def test_tp1_es_la_irl_a_favor_y_tp_final_el_maximo_del_dia_anterior():
    # 4 velas el día UTC anterior (23:00-23:45) con máximo 60 y mínimo 51, luego el escenario
    previo = [(55, 60, 54, 56), (56, 57, 53, 54), (54, 55, 52, 53), (53, 54, 51, 52)]
    lista = previo + BASE_IMPULSO + CON_IRL
    df = velas(lista)
    df.index = pd.date_range("2025-12-31 23:00", periods=len(df), freq="15min", tz="UTC")
    r = smc.detectar(df, "M15", CFG)
    liq = smc.calcular_liquidez(r, df)
    # (el salto a la baja del prefijo genera antes un BOS bajista y su zona de venta: se elige la compra)
    z = next(z for z in r["zonas"] if z["dir"] == "COMPRA")
    assert (z["bajo"], z["alto"]) == (22.0, 30.8)
    assert (liq["pdh"], liq["pdl"]) == (60.0, 51.0)
    assert z["tp1"] == 47.0                  # IRL (máximo menor) a favor, dentro del TR, sin barrer
    assert z["tp_final"] == 60.0             # ERL: máximo del día anterior sin barrer


def test_tp_de_venta_apunta_hacia_abajo():
    previo = [(55, 60, 54, 56), (56, 57, 53, 54), (54, 55, 52, 53), (53, 54, 51, 52)]
    df = espejo(velas(previo + BASE_IMPULSO + CON_IRL))
    df.index = pd.date_range("2025-12-31 23:00", periods=len(df), freq="15min", tz="UTC")
    r = smc.detectar(df, "M15", CFG)
    smc.calcular_liquidez(r, df)
    z = next(z for z in r["zonas"] if z["dir"] == "VENTA" and z["bajo"] == pytest.approx(69.2))
    assert z["tp1"] == pytest.approx(53.0) and z["tp_final"] == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# ANTI-FUTURO
# ---------------------------------------------------------------------------
def serie_aleatoria(n=900, seed=7):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 1, n)
    r[rng.random(n) < 0.015] += rng.choice([-18, 18], size=(rng.random(n) < 0.015).sum() or 1)[0]
    c = 1000 + np.cumsum(r)
    o = np.concatenate(([1000], c[:-1]))
    h = np.maximum(o, c) + rng.random(n) * 1.5
    l = np.minimum(o, c) - rng.random(n) * 1.5
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def _puntos_en(res, t):
    """Strong conocidos en t y, de cada tramo de weak, lo que se sabía en t (nacimiento, fin y pasos <= t)."""
    out = []
    for p in res["puntos"]:
        if p["conocido_en"] > t:
            continue
        if p["tipo"].startswith("weak"):
            fin = p["idx_fin"] if p["idx_fin"] is not None and p["idx_fin"] <= t else None
            out.append((p["tipo"], p["conocido_en"], fin, tuple(x for x in p["pasos"] if x[0] <= t)))
        else:
            out.append((p["tipo"], p["idx"], p["precio"], p["conocido_en"]))
    return out


def _foto(res, t):
    """Todo lo que debe ser conocido en la vela t, en forma comparable."""
    zonas = []
    for z in res["zonas"]:
        if z["idx_creacion"] > t:
            continue
        hist = [(i, e) for i, e in z["historial"] if i <= t]
        estaticos = {k: z[k] for k in ("id", "tipo", "dir", "idx_ob", "idx_creacion", "bajo", "alto",
                                       "medio", "cuerpo_bajo", "cuerpo_alto", "entrada", "evento",
                                       "r1", "r2", "mecha_poi", "atr", "idx_fuerte",
                                       "tr_nac", "pos_tr", "etiqueta_pd", "r1_lg", "rsi_ob", "rsi_extremo",
                                       "div_rsi", "div_ref")}
        r3 = (z["r3_idx"], z["r3_pivote"]) if (z["r3_idx"] is not None and z["r3_idx"] <= t) else None
        fvg = z["fvg"] if (z["fvg"] is not None and z["fvg"]["idx"] <= t) else None
        prof = z["prof_pct"] if any(e != "en_formacion" for _, e in hist) else None   # congelada al terminar
        zonas.append((estaticos, hist, r3, fvg, prof))
    todos_tr = res["trs"] + ([res["tr"]] if res["tr"] is not None else [])
    return {
        "zonas": zonas,
        # TR ya cerrados en t: idénticos en todo. TR vigente en t: mismo origen (sus extremos siguen vivos)
        "trs_cerrados": [x for x in res["trs"] if x["idx_fin"] <= t],
        "trs_origen": [(x["dir"], x["idx_ancla"], x["idx_bos"], x["estado"]) for x in todos_tr
                       if x["idx_bos"] <= t],
        "eventos": [e for e in res["eventos"] if e["idx"] <= t],
        "pivotes": [p for p in res["pivotes"] if p["conocido_en"] <= t],
        "eqs": [e for e in res["eqs"] if e["conocido_en"] <= t],
        "irls": [i for i in res["irls"] if i["conocido_en"] <= t],
        "puntos": _puntos_en(res, t),
        "puntos_erl": [p for p in res["puntos_erl"] if p["conocido_en"] <= t],
    }


CORTES_ANTI_FUTURO = range(120, 900, 7)      # muchos cortes: una mirada corta al futuro solo
                                             # contamina lo confirmado justo antes de t


AG = {"open": "first", "high": "max", "low": "min", "close": "last"}
CAMPOS_CAPAS = {"fvg": ("dir", "idx", "idx_ini", "bajo", "alto", "conocido_en"),
                "eqhl": ("tipo", "idx1", "idx2", "bajo", "conocido_en"),
                "inducement": ("tf", "clase", "tipo", "bajo", "t_pivote", "idx_lg", "conocido_en")}


def _dfs_completos(df):
    """M15 + H1/H4/D1 derivadas, descartando la vela superior aún sin cerrar (como en producción)."""
    dfs = {"M15": df}
    for tf, regla in (("H1", "1h"), ("H4", "4h"), ("D1", "1D")):
        r = df.resample(regla).agg(AG).dropna()
        if df.index[-1] + pd.Timedelta(minutes=15) < r.index[-1] + pd.Timedelta(regla):
            r = r.iloc[:-1]
        dfs[tf] = r
    return dfs


def _capas(df):
    dfs = _dfs_completos(df)
    return smc.calcular_capas(smc.analizar(dfs), dfs, set(smc.CONFIG["CAPAS"]) & CAPAS_FASE2)


CAPAS_FASE2 = {"fvg", "eqhl", "irl_erl", "albercas", "inducement", "smt"}


def _foto_capas(capas, t):
    """Elementos estáticos de las capas conocidos en t (el estado fresca/parcial/barrido evoluciona)."""
    return {k: [tuple(e[c] for c in campos) for e in capas[k] if e["conocido_en"] <= t]
            for k, campos in CAMPOS_CAPAS.items()}


def _oraculo_albercas(df):
    """PDH/PDL/PWH/PWL y su barrido calculados a mano solo con velas M15 hasta la última."""
    hoy = df.index[-1].normalize()
    dias = df.index.normalize()
    esperado = {}
    ayer = df[dias == hoy - pd.Timedelta(days=1)]
    hoy_df = df[dias >= hoy]
    if len(ayer):
        esperado["PDH"] = (ayer["high"].max(), bool(hoy_df["high"].max() > ayer["high"].max()))
        esperado["PDL"] = (ayer["low"].min(), bool(hoy_df["low"].min() < ayer["low"].min()))
    lunes = hoy - pd.Timedelta(days=int(hoy.weekday()))
    sem = df[(dias < lunes) & (dias >= lunes - pd.Timedelta(days=7))]
    desde_lunes = df[dias >= lunes]
    if len(sem):
        esperado["PWH"] = (sem["high"].max(), bool(desde_lunes["high"].max() > sem["high"].max()))
        esperado["PWL"] = (sem["low"].min(), bool(desde_lunes["low"].min() < sem["low"].min()))
    return esperado


def test_anti_futuro_datos_hasta_t_igual_a_datos_completos():
    df = serie_aleatoria()
    completo = smc.detectar(df, "M15")
    assert len(completo["zonas"]) > 5                      # la serie sí genera zonas
    capas_completas = _capas(df)
    assert all(len(capas_completas[k]) > 0 for k in ("fvg", "eqhl", "inducement"))   # las capas sí tienen datos
    for t in CORTES_ANTI_FUTURO:
        parcial = smc.detectar(df.iloc[:t + 1], "M15")
        assert _foto(parcial, t) == _foto(completo, t), f"difiere en t={t}"
        # capas de la Fase 2: lo conocido en t coincide con el cálculo sobre datos completos
        capas_parciales = _capas(df.iloc[:t + 1])
        assert _foto_capas(capas_parciales, t) == _foto_capas(capas_completas, t), f"capas difieren en t={t}"
        # y ningún elemento (incluidos irl_erl y smt, que dependen de "hoy") nace después de t
        assert all(e["conocido_en"] <= t for v in capas_parciales.values() for e in v), f"capa del futuro en t={t}"
        # albercas D1/W1: iguales a un cálculo a mano con velas <= t (no pueden mirar días posteriores)
        esperado = _oraculo_albercas(df.iloc[:t + 1])
        obtenido = {e["nombre"]: (e["alto"], e["barrido"]) for e in capas_parciales["albercas"]}
        assert obtenido.keys() == esperado.keys(), f"albercas difieren en t={t}"
        for nombre, (nivel, barrido) in esperado.items():
            assert obtenido[nombre][0] == pytest.approx(nivel) and obtenido[nombre][1] == barrido, f"{nombre} en t={t}"


def test_anti_futuro_marcas_de_zona_y_cierres_de_tr():
    """Serie que sí produce todas las marcas del Bloque 2a y TR cerrados por CDC y por pérdida del ancla."""
    df = serie_aleatoria(seed=3)
    completo = smc.detectar(df, "M15")
    for campo in ("r1_lg", "r3_pivote", "fvg", "prof_pct", "div_ref"):
        assert any(z[campo] is not None for z in completo["zonas"]), campo
    assert any(z["rsi_extremo"] for z in completo["zonas"])
    assert {x["cerrado_por"] for x in completo["trs"]} == {"CDC", "ancla"}
    for t in CORTES_ANTI_FUTURO:
        assert _foto(smc.detectar(df.iloc[:t + 1], "M15"), t) == _foto(completo, t), f"difiere en t={t}"


def test_anti_futuro_alterar_el_futuro_no_cambia_el_pasado():
    df = serie_aleatoria()
    t = 450
    roto = df.copy()
    rng = np.random.default_rng(0)
    roto.iloc[t + 1:] = roto.iloc[t + 1:].to_numpy() * rng.uniform(0.5, 1.5, size=roto.iloc[t + 1:].shape)
    roto["high"] = roto[["open", "high", "low", "close"]].max(axis=1)
    roto["low"] = roto[["open", "high", "low", "close"]].min(axis=1)
    assert _foto(smc.detectar(df, "M15"), t) == _foto(smc.detectar(roto, "M15"), t)


def test_el_pivote_solo_se_conoce_n_velas_despues():
    df = velas(EQ_BASE)
    r = smc.detectar(df, "M15", CFG)
    for p in r["pivotes"]:
        assert p["conocido_en"] == p["idx"] + CFG["N_PIVOTE"]


def test_atr_usa_mediana_y_resiste_spikes():
    base = [(100, 101, 99, 100)] * 10
    df = velas(base + [(100, 160, 99, 150)] + base)       # un spike enorme
    r = smc.detectar(df, "M15", {**CFG, "ATR_VENTANA": 5})
    assert r["atr"][11] == pytest.approx(2.0)               # la media sería ~10; la mediana, 2
