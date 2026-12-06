"""Tests del Lite basado en el visor: pie de foto, página en modo imagen y datos (sin red)."""
import asyncio
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import datos_smc as D  # noqa: E402
import reporte_smc as rep  # noqa: E402
import smc_nucleo as smc  # noqa: E402
import smc_visor as visor  # noqa: E402
from test_smc_nucleo import serie_aleatoria  # noqa: E402


@pytest.fixture(scope="module")
def mundo():
    m15 = serie_aleatoria(5000, seed=3)
    dfs, _ = visor.preparar(m15)
    res, elementos = visor.analizar(dfs)
    v = visor.Vista(dfs, res, elementos, 400, 4, 0)
    return dfs, res, elementos, v


def test_ya_no_hay_pie_de_foto_ni_armado_de_mensaje():
    assert not hasattr(rep, "armar_mensaje") and not hasattr(rep, "LIMITE_CAPTION")


def test_enviar_telegram_manda_solo_la_foto_sin_caption(monkeypatch, tmp_path):
    png = tmp_path / "f.png"
    png.write_bytes(b"x")
    llamadas = []

    class Resp:
        status_code = 200
        text = "ok"

    def falso(url, **kw):
        llamadas.append((url, kw))
        return Resp()
    monkeypatch.setattr(rep.requests, "post", falso)
    assert rep.enviar_telegram("TOK", "CHAT", str(png)) is True
    url, kw = llamadas[0]
    assert url.endswith("/sendPhoto") and kw["data"] == {"chat_id": "CHAT"} and "caption" not in kw["data"]


# ---------------------------------------------------------------------------
# Página en modo imagen
# ---------------------------------------------------------------------------
def test_pagina_modo_imagen_solo_m15_con_senal_de_listo_y_capas_de_la_url(mundo):
    dfs, res, elementos, v = mundo
    html = rep.construir_html(dfs, res, elementos, "BOOM 500", 400)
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
        f.write(rep.construir_html(dfs, res, elementos, "BOOM 500", 400))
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
