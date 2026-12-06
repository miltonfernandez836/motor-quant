"""Tests del Lite basado en el visor: pie de foto, página en modo imagen y datos (sin red)."""
import asyncio
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import datos_smc as D  # noqa: E402
import reporte_smc as rep  # noqa: E402
import smc_nucleo as smc  # noqa: E402
import smc_visor as visor  # noqa: E402
from test_smc_nucleo import serie_aleatoria  # noqa: E402

HORA = pd.Timestamp("2026-11-08 16:45", tz="UTC")


@pytest.fixture(scope="module")
def mundo():
    m15 = serie_aleatoria(5000, seed=3)
    dfs, _ = visor.preparar(m15)
    res, elementos = visor.analizar(dfs)
    v = visor.Vista(dfs, res, elementos, 400, 4, 0)
    return dfs, res, elementos, v


def zona(**kw):
    base = {"id": 1, "dir": "COMPRA", "signo": 1, "tipo": "Extremo", "bajo": 5915.5, "alto": 5921.4,
            "estado": "fresca", "fvg": None, "atr": 5.0, "div_rsi": False, "div_ref": None}
    return {**base, **kw}


def vista_falsa(vivas, precio=5950.0, zonas=(), figuras=(), n=100, rsi=63.4, elementos=None):
    """Vista armada a mano con lo mínimo que lee el pie de foto."""
    idx = pd.date_range("2026-11-01", periods=n, freq="15min", tz="UTC")
    return SimpleNamespace(df=pd.DataFrame({"close": np.full(n, precio)}, index=idx), precio=precio,
                           vivas=list(enumerate(vivas, 1)), terminadas=[], elementos=elementos or {},
                           rsi=np.full(n, rsi), m15={"zonas": list(zonas)}, f3={"figuras": list(figuras)})


def fig(figura="doble_techo", estado="en formación", conocido_en=95, idx_fin=None, ruptura_dir=0):
    return {"figura": figura, "dir": 0, "estado": estado, "conocido_en": conocido_en, "idx_fin": idx_fin,
            "ruptura_dir": ruptura_dir}


# ---------------------------------------------------------------------------
# Líneas del pie de foto
# ---------------------------------------------------------------------------
def test_linea_de_zona_tipo_fvg_y_distancia_al_precio():
    z = zona()
    assert rep.linea_zona(3, z, False, 5950.0) == "3 · 5916–5921 · EXT · a 0.5 %"
    assert rep.linea_zona(1, dict(z, tipo="Decisional"), True, 5950.0) == "1 · 5916–5921 · DEC · +FVG · a 0.5 %"
    assert rep.linea_zona(2, z, False, 5918.0).endswith("EXT · en la zona")
    assert rep.linea_zona(2, dict(z, bajo=5980.0, alto=5990.0, dir="VENTA"), False, 5950.0).endswith("a 0.5 %")


def test_linea_rsi_con_y_sin_divergencia_activa():
    assert rep.linea_rsi(vista_falsa([])) == "RSI 14: 63"
    activa = zona(div_rsi=True, div_ref={"idx": 90, "idx_previo": 70}, signo=-1)
    assert rep.linea_rsi(vista_falsa([], zonas=[activa])) == "RSI 14: 63 · divergencia bajista (hace 9 velas)"
    vieja = zona(div_rsi=True, div_ref={"idx": 60, "idx_previo": 40})          # hace 39 velas: ya no está activa
    assert rep.linea_rsi(vista_falsa([], zonas=[vieja])) == "RSI 14: 63"
    limite = zona(div_rsi=True, div_ref={"idx": 79, "idx_previo": 50})         # hace 20 velas: aún cuenta
    assert "divergencia alcista (hace 20 velas)" in rep.linea_rsi(vista_falsa([], zonas=[limite]))


def test_linea_figuras_estado_antiguedad_y_ventana_de_50_velas():
    figuras = [fig("doble_techo", "completa", 70, idx_fin=88, ruptura_dir=-1),
               fig("tri_s", "en formación", 80),
               fig("rect", "en formación", 30),                                # confirmada hace 69 velas: fuera
               fig("hch", "vencida", 90),                                      # vencida: nunca
               fig("canal", "completa", 10, idx_fin=45, ruptura_dir=1)]       # rompió hace 54 velas: fuera
    assert rep.linea_figuras(vista_falsa([], figuras=figuras)) == \
        "Figuras: DT completa ↓ (hace 11 velas) · TRI-S en formación (hace 19 velas)"
    assert rep.linea_figuras(vista_falsa([], figuras=figuras[2:])) is None


# ---------------------------------------------------------------------------
# Pie de foto completo
# ---------------------------------------------------------------------------
RES = {"H1": {"sesgo": "alcista"}, "H4": {"sesgo": "bajista"}}


def test_mensaje_orden_bloques_y_ultima_linea():
    vivas = [zona(id=1, dir="COMPRA", bajo=5915.5, alto=5921.4),
             zona(id=2, dir="COMPRA", tipo="Decisional", bajo=5880.0, alto=5890.0),
             zona(id=3, dir="VENTA", signo=-1, bajo=5990.0, alto=5999.0)]
    v = vista_falsa(vivas, figuras=[fig(estado="completa", conocido_en=60, idx_fin=90, ruptura_dir=1)])
    lineas = rep.armar_mensaje(RES, v, HORA).split("\n")
    assert lineas[0] == "📊 BOOM 500 M15 · 8 nov 16:45 UTC · Precio 5950"
    assert lineas[1] == "Sesgo: H4 ↓ · H1 ↑"
    assert lineas[2] == "🟢 COMPRA" and lineas[3].startswith("1 · 5916–5921 · EXT") and lineas[4].startswith("2 · 5880–5890 · DEC")
    assert lineas[5] == "🔴 VENTA" and lineas[6].startswith("3 · 5990–5999 · EXT")
    assert lineas[7] == "RSI 14: 63" and lineas[8] == "Figuras: DT completa ↑ (hace 9 velas)"
    assert lineas[-1] == "No es señal de entrada." and len(lineas) == 10
    assert "R1" not in "\n".join(lineas) and "TP" not in "\n".join(lineas) and "/4" not in "\n".join(lineas)


def test_el_bloque_vacio_se_omite_y_sin_figuras_no_hay_linea():
    v = vista_falsa([zona(dir="VENTA", signo=-1, bajo=5990.0, alto=5999.0)])
    msg = rep.armar_mensaje(RES, v, HORA)
    assert "🟢" not in msg and "🔴 VENTA" in msg and "Figuras" not in msg
    assert "COMPRA" not in rep.armar_mensaje(RES, vista_falsa([]), HORA) and "VENTA" not in rep.armar_mensaje(RES, vista_falsa([]), HORA)


def test_mensaje_marca_fvg_solo_si_forma_par_en_14b():
    par = zona(id=7, fvg={"idx": 40, "bajo": 5922.0, "alto": 5930.0}, bajo=5915.5, alto=5921.4)
    hueco = {"idx": 40, "bajo": 5922.0, "alto": 5930.0}
    v = vista_falsa([par, zona(id=8, bajo=5880.0, alto=5890.0)], elementos={"fvg": [hueco]})
    lineas = [l for l in rep.armar_mensaje(RES, v, HORA).split("\n") if l[:1].isdigit()]
    assert "+FVG" in lineas[0] and "+FVG" not in lineas[1]
    lejos = dict(par, fvg={"idx": 40, "bajo": 5990.0, "alto": 6000.0})          # separación > 0.5 ATR: no es par
    v = vista_falsa([lejos], elementos={"fvg": [{"idx": 40, "bajo": 5990.0, "alto": 6000.0}]})
    assert "+FVG" not in rep.armar_mensaje(RES, v, HORA)


def test_recorte_a_1024_quita_primero_las_figuras_y_nunca_las_zonas():
    vivas = [zona(id=i, bajo=5800.0 - 10 * i, alto=5805.0 - 10 * i) for i in range(1, 9)]
    figuras = [fig(f, "en formación", 90 + k) for k, f in enumerate(rep.visor.ETIQUETA_FIGURA)]
    v = vista_falsa(vivas, figuras=figuras)
    completo = rep.armar_mensaje(RES, v, HORA)
    assert "Figuras:" in completo and len(completo) <= rep.LIMITE_CAPTION
    sin = rep.armar_mensaje(RES, v, HORA, limite=len(completo) - 1)
    assert "Figuras" not in sin and len(sin) <= len(completo) - 1
    assert all(f"{i} · " in sin for i in range(1, 9))                           # todas las zonas siguen
    # aún más justo: se acortan las zonas más lejanas, con «+N más», y se respetan el RSI y el aviso final
    justo = rep.armar_mensaje(RES, v, HORA, limite=len(sin) - 30)
    assert len(justo) <= len(sin) - 30 and "más" in justo and justo.endswith(rep.FIN_MENSAJE) and "RSI 14" in justo
    assert "1 · " in justo


def test_el_mensaje_real_no_pasa_de_1024_y_numera_como_el_grafico(mundo):
    dfs, res, elementos, v = mundo
    msg = rep.armar_mensaje(res, v, dfs["M15"].index[-1])
    assert len(msg) <= rep.LIMITE_CAPTION and msg.endswith("No es señal de entrada.")
    # la numeración N es la de las etiquetas «N · EXT» / «N · DEC» que dibuja el visor (#12/#13)
    d = visor.datos_tf(dfs, res, elementos, "M15", "t", 4)
    capas = {c["num"]: c for c in d["capas"]}
    etiquetas = {it["txt"] for n in ("12", "13") for it in capas[n]["items"] if it["k"] == "t" and " · " in it["txt"]}
    del_mensaje = {l.split(" · ")[0] for l in msg.split("\n") if l[:1].isdigit() and " · " in l}
    del_grafico = {t.split(" · ")[0] for t in etiquetas}
    n_vivas = {str(n) for n, _ in v.vivas}
    assert del_mensaje <= n_vivas and del_grafico <= n_vivas
    assert del_mensaje == n_vivas or len(msg) > rep.LIMITE_CAPTION - 100            # solo se acorta si no cabe
    # COMPRA primero y VENTA después, cada bloque por cercanía
    cuerpo = [l for l in msg.split("\n") if l[:1].isdigit() and " · " in l]
    assert [int(l.split(" · ")[0]) for l in cuerpo] == sorted(int(l.split(" · ")[0]) for l in cuerpo)


def test_anti_futuro_el_mensaje_en_t_no_depende_de_velas_posteriores():
    """Mismo pie de foto con las velas hasta t cortadas de antemano que con todas y `hasta=t`."""
    m15 = serie_aleatoria(5400, seed=5)
    for corte in (4200, 4700, 5100):
        t = m15.index[corte - 1] + pd.Timedelta(minutes=15)
        a, _ = visor.preparar(m15.iloc[:corte])
        b, _ = visor.preparar(m15, hasta=t)
        textos = []
        for dfs in (a, b):
            res, elementos = visor.analizar(dfs)
            v = visor.Vista(dfs, res, elementos, 400, 4, 0)
            textos.append(rep.armar_mensaje(res, v, dfs["M15"].index[-1]))
        assert textos[0] == textos[1], corte


# ---------------------------------------------------------------------------
# Página en modo imagen
# ---------------------------------------------------------------------------
def test_pagina_modo_imagen_solo_m15_con_senal_de_listo_y_capas_de_la_url(mundo):
    dfs, res, elementos, v = mundo
    html = rep.construir_html(dfs, res, elementos, v, "BOOM 500", 400)
    assert "window.__listo" in html and "modo=imagen" in html and "body.img #barra" in html
    assert '"tfs":{"M15"' in html and '"H1":{' not in html and '"H4":{' not in html
    assert '"velas_iniciales":400' in html
    url = rep.url_imagen("reporte_smc.html")
    assert url.startswith("file:///") and url.endswith("#tf=M15&modo=imagen&capas=12,13,14b,21,35e")
    assert rep.CAPAS_LITE == ("12", "13", "14b", "21", "35e")
    nums = {c["num"] for c in visor.datos_tf(dfs, res, elementos, "M15", "t", 4)["capas"]}
    assert set(rep.CAPAS_LITE) <= nums


def _chromium_disponible():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            pw.chromium.launch().close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _chromium_disponible(), reason="Playwright/Chromium no instalado")
def test_captura_real_1600x900_a_doble_densidad(mundo, tmp_path):
    dfs, res, elementos, v = mundo
    ruta_html, ruta_png = str(tmp_path / "r.html"), str(tmp_path / "r.png")
    with open(ruta_html, "w", encoding="utf-8") as f:
        f.write(rep.construir_html(dfs, res, elementos, v, "BOOM 500", 400))
    asyncio.run(rep.capturar_png(ruta_html, ruta_png, 60))
    cabecera = open(ruta_png, "rb").read(24)
    ancho, alto = int.from_bytes(cabecera[16:20], "big"), int.from_bytes(cabecera[20:24], "big")
    assert (ancho, alto) == (3200, 1800)


# ---------------------------------------------------------------------------
# Datos: M15 = 5000 y derivados con la función del laboratorio
# ---------------------------------------------------------------------------
def test_descarga_solo_m15_5000_y_deriva_h1_h4_d1_como_el_laboratorio(monkeypatch):
    m15 = serie_aleatoria(5000, seed=3)
    pedidos = []

    async def falsa(simbolo, tf, cantidad, red):
        pedidos.append((tf, cantidad))
        return m15
    monkeypatch.setattr(D, "descargar_velas_smc", falsa)
    progreso = {}
    dfs, bajado = asyncio.run(D.descargar_m15_derivado("BOOM500", red={"PAUSA_S": 0}, progreso=progreso))
    assert pedidos == [("M15", 5000)] and progreso["tf_actual"] is None
    assert list(dfs) == ["M15", "H1", "H4", "D1"] and bajado is m15
    assert {tf: len(d) for tf, d in dfs.items() if tf != "M15"}.keys() == {"H1", "H4", "D1"}
    assert len(dfs["M15"]) == 5000 and len(dfs["H1"]) <= 1250 and len(dfs["H4"]) <= 312 and len(dfs["D1"]) <= 52
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "laboratorio"))
    from lab_datos import derivar                         # la misma función que usa el laboratorio
    pd.testing.assert_frame_equal(dfs["H1"].iloc[-50:], derivar(m15, "H1").loc[dfs["H1"].index[-50:]], check_freq=False)


def test_una_peticion_de_5000_velas_son_5_de_1000(monkeypatch):
    llamadas = []

    async def peticion(simbolo, gran, cuantas, end, red):
        llamadas.append(cuantas)
        i = len(llamadas)
        base = 1_700_000_000 - (i - 1) * 1000 * 900
        return [{"epoch": base - k * 900, "open": 1, "high": 2, "low": 0.5, "close": 1.5} for k in range(cuantas)]
    monkeypatch.setattr(D, "_peticion_con_reintentos", peticion)

    async def sin_pausa(s):
        return None
    monkeypatch.setattr(D.asyncio, "sleep", sin_pausa)
    df = asyncio.run(D.descargar_velas_smc("BOOM500", "M15", 5000, {"PAUSA_S": 0}))
    assert len(llamadas) == 5 and set(llamadas[1:]) == {1000} and len(df) == 5000
