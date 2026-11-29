"""Tests de presentación: fichas, mensaje de Telegram y gráfico (sin red)."""
import os
import sys

import plotly.graph_objects as go
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reporte_smc as rep  # noqa: E402
import smc_nucleo as smc  # noqa: E402
from test_smc_nucleo import serie_aleatoria  # noqa: E402

AG = {"open": "first", "high": "max", "low": "min", "close": "last"}


@pytest.fixture(scope="module")
def mundo():
    df = serie_aleatoria(2000, seed=3)
    dfs = {"M15": df, "H1": df.resample("1h").agg(AG).dropna(), "H4": df.resample("4h").agg(AG).dropna()}
    res = smc.analizar(dfs)
    precio = float(df["close"].iloc[-1])
    cands = smc.ordenar_fichas(smc.candidatas(res["M15"], precio), precio)
    return df, res, precio, cands


def _ordenadas(cands, precio):
    return sorted(cands, key=lambda z: (z["dir"] != "COMPRA", smc._distancia(z, precio)))


def test_linea_de_zona_muestra_lo_que_falla_las_marcas_y_la_posicion_sin_tp(mundo):
    _, _, _, cands = mundo
    z = dict(cands[0])
    z.update(tipo="Extremo", puntaje=2, r1=False, r2=True, r3=False, estado="fresca",
             tp1=5955.8, bajo=5915.5, alto=5921.4, pos_tr=30.0, rsi_extremo=False, div_rsi=False, fvg=None)
    assert rep.linea_zona(3, z) == "3 · 5916–5921 · Extremo · 2/4 · falla R1 R3 · descuento"   # sin TP
    z.update(r1=True, r3=True, puntaje=4, pos_tr=60.0, tipo="Decisional")
    assert rep.linea_zona(1, z) == "1 · 5916–5921 · Decisional · 4/4 · premium"
    z.update(rsi_extremo=True, div_rsi=True, fvg={"idx": 5, "bajo": 1.0, "alto": 2.0})
    assert rep.linea_zona(1, z) == "1 · 5916–5921 · Decisional · 4/4 · RSI · DIV · FVG · premium"
    assert rep.etiqueta_corta(1, z) == "1 · DEC 4/4 · RSI · DIV · FVG"
    z.update(rsi_extremo=False, fvg=None)
    assert rep.etiqueta_corta(2, z) == "2 · DEC 4/4 · DIV"
    z.update(div_rsi=False, pos_tr=120.0)
    assert rep.linea_zona(1, z).endswith("· fuera TR")
    z.update(pos_tr=None)
    assert rep.linea_zona(1, z).endswith("4/4")


def test_mensaje_formato_bloques_y_ultima_linea(mundo):
    import pandas as pd
    df, res, precio, cands = mundo
    cands = _ordenadas(cands, precio)
    hora = pd.Timestamp("2026-11-08 16:45", tz="UTC")
    msg = rep.armar_mensaje(res, cands, precio, hora)
    lineas = msg.split("\n")
    assert lineas[0] == f"📊 BOOM 500 M15 · 8 nov 16:45 · Precio {precio:.0f}"
    assert lineas[1].startswith("Sesgo: H4 ") and " · H1 " in lineas[1]
    assert rep.LEYENDA in msg and lineas[-1] == "No es señal de entrada."
    for dir_, icono in (("COMPRA", "🟢"), ("VENTA", "🔴")):
        hay = any(z["dir"] == dir_ for z in cands)
        assert (f"{icono} {dir_}" in msg) == hay                      # bloque vacío se omite
    n_zonas = [l for l in lineas if l[:1].isdigit() and " · " in l[:6]]
    assert [l.split(" · ")[0] for l in n_zonas] == [str(i) for i in range(1, len(cands) + 1)]
    z = dict(cands[0], dir="COMPRA", contra=[])                   # encabezado según sesgo
    assert "🟢 COMPRA (a favor del sesgo)" in rep.armar_mensaje(res, [z], precio, hora)
    assert "🟢 COMPRA (⚠ contra sesgo)" in rep.armar_mensaje(res, [dict(z, contra=["H4"])], precio, hora)
    # la etiqueta del gráfico lleva el mismo número N que el mensaje
    limpia = dict(cands[0], tipo="Extremo", puntaje=3, rsi_extremo=False, div_rsi=False, fvg=None)
    assert rep.etiqueta_corta(1, limpia) == "1 · EXT 3/4"
    assert "TP" not in msg
    fig = rep.construir_figura(df, res, cands, 400, set())
    textos = [t.text[0] for t in fig.data if isinstance(t, go.Scatter) and t.mode == "text" and t.text and t.text[0]]
    for n, zz in enumerate(cands, 1):
        assert any(x.startswith(f"{n} · {'EXT' if zz['tipo'] == 'Extremo' else 'DEC'} {zz['puntaje']}/4") for x in textos)


def test_zonas_fuera_del_grafico_van_en_una_linea_y_se_recortan_primero(mundo):
    import pandas as pd
    _, res, precio, cands = mundo
    hora = pd.Timestamp("2026-11-08 16:45", tz="UTC")
    fuera = [{"tf": "H1", "tipo": "Extremo", "dir": "COMPRA", "bajo": 5764.9, "alto": 5784.6,
              "arriba": False, "dist_pct": -3.5},
             {"tf": "H4", "tipo": "Decisional", "dir": "VENTA", "bajo": 6239.8, "alto": 6279.0,
              "arriba": True, "dist_pct": 4.0},
             {"tf": "H1", "tipo": "Extremo", "dir": "COMPRA", "bajo": 5000.0, "alto": 5100.0,
              "arriba": False, "dist_pct": -15.0}]
    msg = rep.armar_mensaje(res, cands, precio, hora, fuera)
    assert "Fuera del gráfico: H1 compra 5785 (-3.5%) · H4 venta 6240 (+4.0%) · +1 más" in msg
    assert "Fuera del gráfico" not in rep.armar_mensaje(res, cands, precio, hora)
    assert len(msg) <= rep.LIMITE_CAPTION
    # si no cabe, se recorta la línea de zonas fuera del gráfico y las fichas quedan completas
    largo = [dict(fuera[0], tf="H1")] * 2
    msg_sin = rep.armar_mensaje(res, cands, precio, hora)
    rep.LIMITE_CAPTION, original = len(msg_sin), rep.LIMITE_CAPTION
    try:
        assert rep.armar_mensaje(res, cands, precio, hora, largo) == msg_sin
    finally:
        rep.LIMITE_CAPTION = original


def test_el_eje_y_no_se_estira_y_las_flechas_marcan_el_borde(mundo):
    df, res, precio, cands = mundo
    rango = rep.rango_eje_y(df, 400, cands)
    fuera = [{"tf": "H1", "tipo": "Extremo", "dir": "VENTA", "bajo": rango[1] * 2, "alto": rango[1] * 2.1,
              "arriba": True, "dist_pct": 100.0},
             {"tf": "H4", "tipo": "Extremo", "dir": "COMPRA", "bajo": rango[0] / 3, "alto": rango[0] / 2,
              "arriba": False, "dist_pct": -50.0}]
    fig = rep.construir_figura(df, res, cands, 400, set(), fuera)
    assert list(fig.layout.yaxis.range) == pytest.approx(rango)            # no se estiró
    flechas = {t.legendgroup: t for t in fig.data if isinstance(t, go.Scatter) and t.marker.symbol in ("triangle-up", "triangle-down")}
    assert flechas["Franjas H1"].marker.symbol == "triangle-up" and flechas["Franjas H1"].y[0] < rango[1]
    assert flechas["Franjas H4"].marker.symbol == "triangle-down" and flechas["Franjas H4"].y[0] > rango[0]
    assert "+100.0%" in flechas["Franjas H1"].text[0]


def test_tr_de_trabajo_y_tr_en_formacion_son_capas_separadas(mundo):
    df, res, _, cands = mundo
    fig = rep.construir_figura(df, res, cands, 400, set())
    entradas = [t.name for t in fig.data if t.showlegend]
    assert "TR de trabajo + 50%" in entradas and "TR en formación" in entradas
    assert "TR activo + 50%" not in entradas
    m15 = res["M15"]
    if m15["tr_formacion"] is not None:
        fino = [t for t in fig.data if t.legendgroup == "TR en formación" and t.mode == "lines"
                and not t.showlegend]
        assert fino and fino[0].line.width < 1
        textos = [t.text[0] for t in fig.data if t.legendgroup == "TR en formación" and t.mode == "text"]
        assert any("en formación" in x for x in textos)


# ---------------------------------------------------------------------------
# Dibujo del Bloque 2a: pastillas R1-R4 y su leyenda, sin IFC, y el TR cerrado
# ---------------------------------------------------------------------------
def _zona(**extra):
    base = {"id": "z", "tipo": "Extremo", "dir": "COMPRA", "signo": 1, "idx_ob": 1700, "idx_creacion": 1720,
            "puntaje": 4, "estado": "fresca", "r1": True, "r2": True, "r3": True,
            "r1_lg": {"idx": 1695, "idx_nivel": 1680, "nivel": 0.0}, "r3_pivote": {"idx": 1740, "precio": 0.0, "tipo": "bajo"},
            "rsi_extremo": False, "div_rsi": False, "fvg": None, "contra": []}
    base.update(extra)
    return base


def _pastillas(fig):
    return {t.text[0]: t for t in fig.data if t.legendgroup == rep.GRUPO_REGLAS and t.mode == "markers+text"}


def test_pastillas_r1_a_r4_cada_una_en_su_vela_y_con_leyenda(mundo):
    df, res, precio, _ = mundo
    z = _zona(bajo=precio - 3, alto=precio - 1, medio=precio - 2)
    z["r1_lg"]["nivel"], z["r3_pivote"]["precio"] = precio - 4, precio - 1
    fig = rep.construir_figura(df, res, [z], 400, set())
    p = _pastillas(fig)
    assert set(p) == {"1·R1", "1·R2", "1·R3", "1·R4"}
    hora = lambda i: df.index[i].strftime("%Y-%m-%d %H:%M:%S")
    assert (p["1·R1"].x[0], p["1·R2"].x[0], p["1·R3"].x[0]) == (hora(1695), hora(1720), hora(1740))
    assert p["1·R4"].x[0] > hora(-1)                                   # junto al final de la zona
    assert p["1·R1"].y[0] < df["low"].iloc[1695] and p["1·R2"].y[0] > df["high"].iloc[1720]
    lineas = [t for t in fig.data if t.legendgroup == rep.GRUPO_REGLAS and t.mode == "lines" and not t.showlegend]
    assert [list(t.x) for t in lineas] == [[hora(1680), hora(1695)]]   # del pivote barrido a la vela del barrido
    assert rep.GRUPO_REGLAS in [t.name for t in fig.data if t.showlegend]
    textos = " ".join(a.text for a in fig.layout.annotations)
    for frase in ("R1 barrió liquidez", "R2 rompió con cuerpo", "R3 retroceso interno", "R4 sin mitigar"):
        assert frase in textos


def test_solo_hay_pastillas_de_las_reglas_cumplidas_y_visibles(mundo):
    df, res, precio, _ = mundo
    z = _zona(bajo=precio - 3, alto=precio - 1, medio=precio - 2, r1=False, r1_lg=None, r3=False, r3_pivote=None)
    assert set(_pastillas(rep.construir_figura(df, res, [z], 400, set()))) == {"1·R2", "1·R4"}
    z.update(idx_creacion=100)                                         # ruptura anterior a la ventana visible
    assert set(_pastillas(rep.construir_figura(df, res, [z], 400, set()))) == {"1·R4"}


def test_dos_zonas_con_la_misma_vela_de_ruptura_no_superponen_pastillas(mundo):
    df, res, precio, _ = mundo
    zs = [_zona(bajo=precio - 3, alto=precio - 1, medio=precio - 2, r1=False, r3=False) for _ in range(2)]
    p = _pastillas(rep.construir_figura(df, res, zs, 400, set()))
    for regla in ("R2", "R4"):
        a, b = p[f"1·{regla}"], p[f"2·{regla}"]
        assert (a.x[0], a.y[0]) != (b.x[0], b.y[0])


def test_las_pastillas_no_tapan_la_etiqueta_de_la_zona(mundo):
    df, res, precio, _ = mundo
    z = _zona(bajo=precio - 3, alto=precio - 1, medio=precio - 2, r1=False, r2=False)
    z["r3_pivote"] = {"idx": z["idx_ob"] + 4, "precio": precio - 1, "tipo": "alto"}    # justo sobre la etiqueta
    fig = rep.construir_figura(df, res, [z], 400, set())
    rango = fig.layout.yaxis.range
    assert _pastillas(fig)["1·R3"].y[0] >= z["alto"] + (rango[1] - rango[0]) * 0.05


def test_r4_se_queda_junto_a_su_zona_aunque_el_final_este_ocupado(mundo):
    df, res, precio, _ = mundo
    zs = [_zona(bajo=precio - 3, alto=precio - 1, medio=precio - 2, r1=False, r2=False, r3=False,
                idx_ob=len(df) - 20) for _ in range(5)]                       # zonas cortas y encimadas
    fig = rep.construir_figura(df, res, zs, 400, set())
    inicio = df.index[len(df) - 20].strftime("%Y-%m-%d %H:%M:%S")
    p = _pastillas(fig)
    assert len(p) == 5 and all(t.x[0] > inicio for t in p.values())
    assert len({(t.x[0], t.y[0]) for t in p.values()}) == 5


def test_las_pastillas_nunca_salen_del_eje(mundo):
    df, res, precio, _ = mundo
    i = int(df["high"].iloc[-400:].to_numpy().argmax()) + len(df) - 400      # la vela más alta de la ventana
    z = _zona(bajo=precio - 3, alto=precio - 1, medio=precio - 2, r1=False, r2=False)
    z["r3_pivote"] = {"idx": i, "precio": float(df["high"].iloc[i]), "tipo": "alto"}
    fig = rep.construir_figura(df, res, [z], 400, set())
    rango = fig.layout.yaxis.range
    assert all(rango[0] < t.y[0] < rango[1] for t in _pastillas(fig).values())


def test_la_capa_fvg_ya_no_dibuja_ifc(mundo):
    df, res, precio, cands = mundo
    hueco = {"dir": 1, "idx": 1802, "idx_ini": 1800, "bajo": precio - 2, "alto": precio - 1, "estado": "fresca",
             "pct_relleno": 0.0}
    fig = rep.construir_figura(df, res, cands, 400, {"fvg"}, extra={"fvg": [hueco]})
    assert "FVG" in [t.name for t in fig.data if t.showlegend]
    assert not any("IFC" in str(x) for t in fig.data for x in (list(t.text) if t.text is not None else []))
    assert not any(getattr(t.marker, "symbol", None) == "circle-open" for t in fig.data
                   if isinstance(t, go.Scatter))


def test_el_tr_de_trabajo_cerrado_termina_en_su_vela_y_no_se_dibuja_uno_vivo(mundo):
    df, res, _, cands = mundo
    cerrado = {"dir": 1, "estado": "establecido", "idx_ancla": 1700, "ancla": 990.0, "idx_bos": 1710,
               "bajo": 990.0, "alto": 1010.0, "idx_fin": 1800, "cerrado_por": "ancla"}
    m15 = dict(res["M15"], trs=[cerrado], tr_trabajo=None, tr_formacion=None)
    fig = rep.construir_figura(df, dict(res, M15=m15), cands, 400, set())
    tr = [t for t in fig.data if t.legendgroup == "TR de trabajo + 50%" and t.mode == "lines" and not t.showlegend]
    hora = lambda i: df.index[i].strftime("%Y-%m-%d %H:%M:%S")
    assert [(min(t.x), max(t.x)) for t in tr] == [(hora(1700), hora(1800))] * 2     # caja y 50 %
