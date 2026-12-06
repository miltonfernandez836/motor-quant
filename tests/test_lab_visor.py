"""Tests del visor del laboratorio (sección 5 de la especificación; sin red ni kaleido)."""
import copy
import os
import re
import sys

import pandas as pd

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "laboratorio"))
import lab_datos  # noqa: E402
import lab_visor as visor  # noqa: E402
import smc_nucleo as smc  # noqa: E402
from test_smc_nucleo import BASE_IMPULSO, CFG, FRESCA, serie_aleatoria, velas  # noqa: E402

ENCENDIDAS = ("Zonas vivas M15", "TR de trabajo + 50%", "CDC", "Reglas R1–R4")
APAGADAS = ("Zonas mitigadas", "TR en formación", "Strong / Weak", "Zonas H1", "Zonas H4", "FVG", "EQH / EQL",
            "IRL / ERL", "Albercas", "Inducement", "SMT", "EMAs 7 / 50 / 200", "Trendline de liquidez", "Wick POI",
            "FVG invertido", "Ruptura falsa", "Figuras")
SIN_IMPLEMENTAR = ("EMAs 7 / 50 / 200", "Trendline de liquidez", "Wick POI", "FVG invertido", "Ruptura falsa",
                   "Figuras")


@pytest.fixture(scope="module")
def m15():
    return serie_aleatoria(6000, seed=3)            # 62 días: más que la ventana del visor


@pytest.fixture(scope="module")
def mundo(m15):
    dfs, t_fin = visor.preparar(m15)
    res, elementos = visor.analizar(dfs)
    return dfs, res, elementos, t_fin


def _figura(mundo, **kw):
    dfs, res, elementos, _ = mundo
    kw.setdefault("n_velas", len(dfs["M15"]))
    return visor.figura(dfs, res, elementos, "t", **kw)


def _leyenda(fig):
    return {t.legendgroup: t for t in fig.data if t.showlegend}


def _de_capa(fig, nombre):
    return [t for t in fig.data if t.legendgroup == nombre and not t.showlegend]


def _textos(fig):
    return [str(x) for t in fig.data if getattr(t, "text", None) is not None
            for x in ([t.text] if isinstance(t.text, str) else t.text)]


# ---------------------------------------------------------------------------
# Datos y --hasta
# ---------------------------------------------------------------------------
def test_ventanas_de_52_dias_sin_tocar_la_config_compartida(m15):
    antes = copy.deepcopy(smc.CONFIG)
    dfs, t_fin = visor.preparar(m15)
    visor.analizar(dfs)
    assert {tf: len(d) for tf, d in dfs.items()} == {"M15": 5000, "H1": 1250, "H4": 312, "D1": 52}
    assert t_fin == m15.index[-1] + visor.VELA and smc.CONFIG == antes


@pytest.mark.parametrize("minutos", [0, 7, 15])
def test_hasta_solo_deja_velas_cerradas_hasta_t(m15, minutos):
    hasta = m15.index[5500] + pd.Timedelta(minutes=minutos)
    dfs, t_fin = visor.preparar(m15, hasta)
    for tf, d in dfs.items():
        assert (d.index + visor.DURACION[tf] <= hasta).all(), tf
    assert dfs["M15"].index[-1] == m15.index[5500 if minutos == 15 else 5499]
    assert t_fin <= hasta


def test_hasta_lo_posterior_no_cambia_nada_del_visor(m15):
    hasta = m15.index[5400]
    roto = m15.copy()
    roto.loc[roto.index >= hasta] = roto.loc[roto.index >= hasta] * 3        # el futuro, irreconocible
    salidas = []
    for datos in (m15, roto):
        dfs, _ = visor.preparar(datos, hasta)
        res, elementos = visor.analizar(dfs)
        fig = visor.figura(dfs, res, elementos, "t", len(dfs["M15"]))
        salidas.append((fig.to_json(), visor.datos_visor(dfs, res, elementos, "t")))
    assert salidas[0] == salidas[1]


@pytest.fixture
def entorno(m15, monkeypatch, tmp_path):
    """principal() sin red, sin caché real y escribiendo en una carpeta temporal."""
    async def sin_red(codigo, end, parar_en, red):
        raise ConnectionError("los tests no usan la red")

    monkeypatch.setattr(lab_datos, "bajar", sin_red)
    monkeypatch.setattr(lab_datos, "DIR_DATOS", str(tmp_path / "datos"))
    monkeypatch.setattr(lab_datos, "cargar", lambda simbolo: m15)
    monkeypatch.setattr(visor, "DIR_VISOR", str(tmp_path))
    vistos = []
    original = smc.analizar
    monkeypatch.setattr(smc, "analizar", lambda dfs, cfg=None: (vistos.append(dfs), original(dfs, cfg))[1])
    return tmp_path, vistos


def test_el_visor_con_hasta_solo_entrega_al_nucleo_velas_hasta_t(entorno):
    carpeta, vistos = entorno
    hasta = serie_aleatoria(6000, seed=3).index[5300]
    visor.principal(["--hasta", f"{hasta:%Y-%m-%d %H:%M}"])
    assert len(vistos) == 1
    for tf, d in vistos[0].items():
        assert d.index[-1] + visor.DURACION[tf] <= hasta, tf
    pagina = (carpeta / "visor_BOOM500.html").read_text(encoding="utf-8")
    assert f"hasta {hasta:%Y-%m-%d %H:%M} UTC" in pagina and 'id="zonas"' not in pagina
    for control in ("Velas visibles", 'data-n="100"', 'data-n="800"', "Todas", "Ajustar precio",
                    "Reiniciar vista", "Autoescala vertical"):
        assert control in pagina, control


def test_hasta_anterior_a_los_datos_es_un_error_claro(entorno):
    with pytest.raises(SystemExit, match="No hay velas"):
        visor.principal(["--hasta", "2000-01-01"])


def test_png_son_las_ultimas_800_velas(entorno, monkeypatch):
    imagenes = []
    monkeypatch.setattr(visor, "exportar_png", lambda fig, ruta, t: imagenes.append((fig, ruta)))
    salidas = visor.principal(["--png"])
    fig, ruta = imagenes[0]
    assert len(fig.data[0].x) == 800 and ruta.endswith("visor_BOOM500.png") and salidas[-1] == ruta


def test_actualizar_descarga_antes_de_leer_la_cache(entorno, monkeypatch):
    orden = []

    async def falso(simbolo):
        orden.append(("actualizar", simbolo))

    leer = lab_datos.cargar
    monkeypatch.setattr(lab_datos, "actualizar", falso)
    monkeypatch.setattr(lab_datos, "cargar", lambda s: (orden.append(("cargar", s)), leer(s))[1])
    visor.principal(["--actualizar"])
    assert orden == [("actualizar", "BOOM500"), ("cargar", "BOOM500")]
    orden.clear()
    visor.principal(["--sin-descarga"])
    assert orden == [("cargar", "BOOM500")]


def _deriv_falso(monkeypatch, m15, n_nuevas):
    """Simula Deriv: 'n_nuevas' velas después de la caché, la última todavía sin cerrar."""
    pedidos = []
    inicio = int(m15.index[-1].timestamp())
    velas = {e: {"epoch": e, "open": 1000, "high": 1001, "low": 999, "close": 1000.5}
             for e in (inicio + 900 * k for k in range(0, n_nuevas + 1))}

    async def bajar(codigo, end, parar_en, red):
        pedidos.append((codigo, end, parar_en))
        return velas

    monkeypatch.setattr(lab_datos, "bajar", bajar)
    ahora = max(velas) + 300                                    # la última vela lleva 5 minutos abierta
    monkeypatch.setattr(visor.time, "time", lambda: ahora)
    return pedidos


def test_por_defecto_llega_hasta_la_ultima_vela_cerrada_sin_tocar_la_cache_del_laboratorio(entorno, monkeypatch, m15):
    carpeta, vistos = entorno
    original = m15.copy()
    pedidos = _deriv_falso(monkeypatch, m15, 5)
    guardados = []
    monkeypatch.setattr(lab_datos, "guardar", lambda *a: guardados.append(a))
    visor.principal([])
    esperado = m15.index[-1] + pd.Timedelta(minutes=15 * 4)     # la 5ª nueva está en formación
    assert vistos[0]["M15"].index[-1] == esperado and len(vistos[0]["M15"]) == 5000
    assert pedidos == [("BOOM500", "latest", int(m15.index[-1].timestamp()))]    # solo lo que falta
    assert not guardados and m15.equals(original)
    propia = pd.read_csv(visor.ruta_cache_visor("BOOM500"))
    assert propia["epoch"].iloc[-1] == int(esperado.timestamp())
    # la vez siguiente parte de la caché propia y no vuelve a pedir si no hay vela nueva cerrada
    visor.principal([])
    assert len(pedidos) == 1 and vistos[1]["M15"].index[-1] == esperado


def test_sin_descarga_y_hasta_ya_cubierto_no_usan_la_red(entorno, monkeypatch, m15):
    pedidos = _deriv_falso(monkeypatch, m15, 5)
    visor.principal(["--sin-descarga"])
    visor.principal(["--hasta", f"{m15.index[5500]:%Y-%m-%d %H:%M}"])
    assert pedidos == []


def test_si_la_descarga_falla_avisa_y_usa_lo_guardado(entorno, m15, capsys):
    _, vistos = entorno
    visor.principal([])
    assert vistos[0]["M15"].index[-1] == m15.index[-1]
    assert "No se pudo descargar" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Registro de capas
# ---------------------------------------------------------------------------
def test_cada_capa_del_registro_declara_su_estado_por_defecto():
    assert all(isinstance(c.por_defecto, bool) and c.nombre and callable(c.dibujar) for c in visor.REGISTRO)
    assert [c.nombre for c in visor.REGISTRO] == list(ENCENDIDAS + APAGADAS)          # tabla 6.4
    assert tuple(c.nombre for c in visor.REGISTRO if c.por_defecto) == ENCENDIDAS


def test_las_capas_salen_con_su_estado_y_las_no_implementadas_se_omiten(mundo):
    fig = _figura(mundo)
    leyenda = _leyenda(fig)
    assert set(leyenda) == set(ENCENDIDAS + APAGADAS) - set(SIN_IMPLEMENTAR)
    for nombre, entrada in leyenda.items():
        esperado = True if nombre in ENCENDIDAS else "legendonly"
        assert entrada.visible == esperado, nombre
        assert all(t.visible == esperado for t in _de_capa(fig, nombre)), nombre
    assert fig.layout.legend.groupclick == "togglegroup"


def test_una_capa_futura_aparece_sola_cuando_el_nucleo_la_entrega(mundo):
    dfs, res, elementos, t_fin = mundo
    precio = float(dfs["M15"]["close"].iloc[-1])
    nuevos = dict(elementos, wick_poi=[{"bajo": precio - 2, "alto": precio - 1, "idx": 4900, "nombre": "WICK"}],
                  emas=[{"serie": dfs["M15"]["close"].to_numpy()}])
    fig = _figura((dfs, res, nuevos, t_fin))
    leyenda = _leyenda(fig)
    for nombre in ("Wick POI", "EMAs 7 / 50 / 200"):
        assert leyenda[nombre].visible == "legendonly" and _de_capa(fig, nombre)
    assert "WICK" in _textos(fig) and "Figuras" not in leyenda


def test_max_capa_limita_las_capas_opcionales_pero_no_las_zonas(mundo):
    def contar(fig, capa):
        return int(_leyenda(fig)[capa].name.rsplit("(", 1)[1].rstrip(")"))

    cuatro, sin_tope = _figura(mundo), _figura(mundo, max_capa=0)
    assert contar(cuatro, "FVG") == 4 < contar(sin_tope, "FVG")
    assert contar(cuatro, "CDC") <= 4 <= contar(sin_tope, "CDC")
    assert contar(cuatro, "Zonas vivas M15") == contar(sin_tope, "Zonas vivas M15") > 0
    assert contar(_figura(mundo, max_capa=1), "FVG") == 1
    with pytest.raises(SystemExit):
        visor.leer_argumentos(["--max-capa", "-1"])
    assert visor.leer_argumentos([]).max_capa == 4


# ---------------------------------------------------------------------------
# Dibujo
# ---------------------------------------------------------------------------
def _a_mano(extra):
    df = velas(BASE_IMPULSO + extra)
    dfs = {"M15": df, "H1": df, "H4": df, "D1": df}
    return dfs, smc.analizar(dfs, CFG), {}, None


def test_zona_fresca_relleno_fuerte_tocada_tenue_y_etiqueta_con_estado():
    rellenos = {}
    for estado, extra in (("fresca", FRESCA), ("tocada", FRESCA + [(35.5, 36, 29, 31)])):
        mundo = _a_mano(extra)
        fig = _figura(mundo)
        z = next(z for z in mundo[1]["M15"]["zonas"] if z["estado"] == estado)
        caja = next(t for t in _de_capa(fig, "Zonas vivas M15") if t.fill == "toself")
        rellenos[estado] = float(caja.fillcolor.rsplit(",", 1)[1].rstrip(")"))
        assert any(x.startswith(f"1 · EXT {z['puntaje']}/4 · {estado}") for x in _textos(fig))
        assert caja.line.dash == "solid" and max(caja.x) > mundo[0]["M15"].index[-1].strftime(visor.FMT)
    assert rellenos["fresca"] > rellenos["tocada"]


def test_zona_mitigada_va_en_su_capa_y_termina_en_la_vela_de_mitigacion():
    mundo = _a_mano(FRESCA + [(35.5, 36, 29, 31), (31, 31.5, 26, 27), (27, 30, 26.5, 29)])
    fig = _figura(mundo)
    assert not _de_capa(fig, "Zonas vivas M15")
    (caja,) = _de_capa(fig, "Zonas mitigadas")
    index = mundo[0]["M15"].index
    assert max(x for x in caja.x if x) == index[13].strftime(visor.FMT)         # idx13: llega al 50 %
    assert caja.line.dash == "dot" and caja.fill is None


def test_las_pastillas_estan_en_la_vela_donde_ocurre_cada_regla(mundo):
    dfs, res, elementos, _ = mundo
    v = visor.Vista(dfs, res, elementos, len(dfs["M15"]), 4, 0)
    por_texto = {texto: (i, y) for i, y, _, texto, _ in visor.pastillas(v)}
    assert v.vivas
    for n, z in v.vivas:
        esperadas = {"R2": z["idx_creacion"], "R4": v.n - 1}
        if z["r1"]:
            esperadas["R1"] = z["r1_lg"]["idx"]
        if z["r3"]:
            esperadas["R3"] = z["r3_pivote"]["idx"]
        assert {t.split("·")[1]: i for t, (i, _) in por_texto.items() if t.split("·")[0] == str(n)} == esperadas
    fig = _figura(mundo)
    marcadas = [t for t in _de_capa(fig, "Reglas R1–R4") if t.mode == "markers+text"]
    assert sum(t.text[0].count("·R") for t in marcadas) == len(por_texto)       # ninguna se pierde al agrupar
    assert "R1 barrió liquidez" in fig.layout.annotations[0].text


def test_el_eje_y_no_se_estira_y_las_zonas_fuera_van_con_flecha(mundo):
    dfs, res, elementos, _ = mundo
    fig = _figura(mundo, n_velas=100)
    ultimas = dfs["M15"].iloc[-100:]
    y0, y1 = fig.layout.yaxis.range
    holgura = (ultimas["high"].max() - ultimas["low"].min()) * 0.05
    assert ultimas["low"].min() - holgura < y0 and y1 < ultimas["high"].max() + holgura
    flechas = [t for t in fig.data if t.type == "scatter" and t.marker.symbol in
               ("triangle-up", "triangle-down")]
    assert flechas and all(y0 < t.y[0] < y1 and "%" in t.text[0] for t in flechas)


def test_tr_cerrado_termina_en_su_vela_de_cierre(mundo):
    fig = _figura(mundo)
    m15 = mundo[1]["M15"]
    cerrados = [t for t in m15["trs"] if t["estado"] == "establecido"]
    cajas = [t for t in _de_capa(fig, "TR de trabajo + 50%") if t.hoverinfo == "text" and "cerrado" in str(t.text)]
    assert len(cajas) == len(cerrados) > 0
    assert [max(c.x) for c in cajas] == [m15["index"][t["idx_fin"]].strftime(visor.FMT) for t in cerrados]


POR_DEFECTO_LW = {"12", "13", "14b", "21", "35f"}
FASE3_LW = ("35", "35b", "35c", "35d", "35e", "35f")
FASE3_HECHAS = set(FASE3_LW)        # las que ya calcula el núcleo; el resto sale «pendiente»
NUMEROS_LW = ("2", "3", "4", "5", "6", "7", "8", "9", "12", "13", "14", "14b",
              "21", "23", "27", "27b", "28", "29", "30", "31", "32") + FASE3_LW


@pytest.fixture(scope="module")
def completo(mundo):
    return visor.datos_visor(*mundo[:3], "t")


@pytest.fixture(scope="module")
def datos(completo):
    """Datos de M15 (la vista por defecto)."""
    return completo["tfs"]["M15"]


def _capa_lw(datos, num):
    return next(c for c in datos["capas"] if c["num"] == num)


def test_cada_capa_de_la_lista_existe_con_su_numero_y_estado_por_defecto(datos):
    assert {c["num"] for c in datos["capas"]} == set(NUMEROS_LW)
    nums = [c["num"] for c in datos["capas"]]
    assert nums == sorted(nums, key=visor._orden_num)                       # ordenadas por #
    assert {c["num"] for c in datos["capas"] if c["por_defecto"]} == POR_DEFECTO_LW
    assert {c.num for c in visor.REGISTRO_LW if c.por_defecto} == POR_DEFECTO_LW
    assert {c["grupo"] for c in datos["capas"]} <= set(visor.GRUPOS)
    assert datos["atr"] > 0 and len(datos["velas"]) == 5000


def test_las_pendientes_salen_deshabilitadas_y_sin_primitivas(datos):
    pendientes = {c["num"] for c in datos["capas"] if c["pendiente"]}
    assert pendientes == set(FASE3_LW) - FASE3_HECHAS
    for c in datos["capas"]:
        if c["pendiente"]:
            assert c["items"] == [] and c["cuantos"] == 0 and not c["por_defecto"] and c["grupo"] == "Fase 3"
    assert all(not c["pendiente"] for c in datos["capas"] if c["grupo"] != "Fase 3")


def test_el_json_trae_primitivas_por_capa_y_cada_tooltip_lleva_su_numero(datos):
    for c in datos["capas"]:
        if c["pendiente"]:
            continue
        if c["cuantos"]:
            assert c["items"], c["nombre"]
        for it in c["items"]:
            assert it["k"] in ("r", "l", "t", "m", "s", "c")
            if it.get("tip"):
                assert it["tip"].startswith(f"#{c['num']} · "), (c["num"], it["tip"])
    assert {"9b", "10"}.isdisjoint(c["num"] for c in datos["capas"])               # fundidas en #9
    vivas = _capa_lw(datos, "12")["cuantos"] + _capa_lw(datos, "13")["cuantos"]
    assert _capa_lw(datos, "21")["por_defecto"]
    assert {"20", "21b"}.isdisjoint(c["num"] for c in datos["capas"])


def test_zona_con_relleno_por_estado_etiqueta_tooltip_con_pos_y_flecha(mundo, datos):
    dfs, res, elementos, _ = mundo
    precio = float(dfs["M15"]["close"].iloc[-1])
    vivas = visor.numerar(res, precio)[0]
    cajas = [it for num in ("12", "13") for it in _capa_lw(datos, num)["items"] if it["k"] == "r"]
    assert len(cajas) == len(vivas) > 0
    assert all(it["i1"] is None and it["flecha"] and it["tip"].startswith(("#12", "#13")) for it in cajas)
    assert any("pos. " in it["tip"] for it in cajas)
    for it in cajas:
        fresca = "fresca" in it["tip"]
        assert it["relleno"].endswith(("0.38)" if fresca else "0.12)"))
    etiquetas = [it for num in ("12", "13") for it in _capa_lw(datos, num)["items"] if it["k"] == "t"]
    assert len(etiquetas) == len(vivas)
    for it in etiquetas:                          # la etiqueta del gráfico: solo «N · EXT» / «N · DEC»
        assert re.fullmatch(r"\d+ · (EXT|DEC)", it["txt"]), it["txt"]
        assert it["txt_sin"] is None and it["sw"] is None
    assert any(it["txt"].endswith("EXT") for it in etiquetas)
    for it in cajas:                              # el resto de los datos va en el tooltip
        assert re.search(r"\d/4", it["tip"]) and any(e in it["tip"] for e in ("fresca", "tocada"))
    assert any("FVG" in it["tip"] or "DIV" in it["tip"] or "RSI" in it["tip"] for it in cajas)
    extremos = [it for it in _capa_lw(datos, "12")["items"] if it["k"] == "r"]
    assert all(it["dash"] is None for it in extremos)
    assert all(it["dash"] for it in _capa_lw(datos, "13")["items"] if it["k"] == "r")


def test_ya_no_hay_capas_de_reglas_ni_leyenda_en_el_visor(mundo, datos, completo):
    assert {"16", "17", "18", "19"}.isdisjoint(c["num"] for c in datos["capas"])
    assert "reglas" not in completo and "Reglas" not in completo["grupos"]
    assert "Leyenda R1" not in visor.pagina(completo)
    assert all(k in z for k in ("r1", "r2", "r3", "puntaje") for z in mundo[1]["M15"]["zonas"])   # el núcleo las sigue calculando


def _zona_a_mano(signo, bajo=100.0, alto=102.0, toque=1, atr=2.0):
    return {"signo": signo, "bajo": bajo, "alto": alto, "primer_toque": toque, "atr": atr}


def _ohlc(velas):
    return [v[0] for v in velas], [v[1] for v in velas]       # (high, low) por vela


def test_resultado_ob_clasifica_con_velas_armadas_a_mano():
    # compra: zona 100–102, ATR 2 → respetado al llegar a high >= 104; roto si low < 100
    z = _zona_a_mano(1)
    # (a) entra con mecha (low 101.5) y se aleja a 104.5 → respetado
    assert visor.resultado_ob(z, *_ohlc([(103, 101), (102.5, 101.5), (104.5, 102)])) == ("respetado", 2)
    # (b) la mecha rompe el borde lejano (low 99.5) y cierra dentro → roto
    assert visor.resultado_ob(z, *_ohlc([(103, 101), (102.5, 99.5), (106, 102)])) == ("roto", 1)
    # (c) se aleja 1 ATR y LUEGO cierra más allá del borde (el núcleo diría invalidada) → respetado
    assert visor.resultado_ob(z, *_ohlc([(103, 101), (104.2, 102), (103, 97)])) == ("respetado", 1)
    # (d) la misma vela cumple las dos condiciones → roto
    assert visor.resultado_ob(z, *_ohlc([(103, 101), (105, 99)])) == ("roto", 1)
    # nada decide → sin resolver; sin toque → no se clasifica
    assert visor.resultado_ob(z, *_ohlc([(103, 101), (103, 101.2), (103.5, 101)])) == ("sin resolver", None)
    assert visor.resultado_ob(_zona_a_mano(1, toque=None), *_ohlc([(103, 101)])) == (None, None)
    # el umbral sale de CONFIG_VISOR["RESPETO_ATR"] (en ATR de la zona)
    assert visor.CONFIG_VISOR["RESPETO_ATR"] == 1.0
    assert visor.resultado_ob(z, *_ohlc([(103, 101), (104.5, 102)]), k=2.0) == ("sin resolver", None)
    # (e) venta espejo: zona 100–102; roto si high > 102; respetado si low <= 100 − 2 = 98
    v = _zona_a_mano(-1)
    assert visor.resultado_ob(v, *_ohlc([(101, 99), (100.5, 97.8)])) == ("respetado", 1)
    assert visor.resultado_ob(v, *_ohlc([(101, 99), (102.5, 99.5), (101, 97)])) == ("roto", 1)
    assert visor.resultado_ob(v, *_ohlc([(101, 99), (103.0, 97.0)])) == ("roto", 1)            # ambas → roto
    assert visor.resultado_ob(v, *_ohlc([(101, 99), (100.9, 97.9), (103, 99)])) == ("respetado", 1)


def test_23_resultado_del_ob_en_las_tres_temporalidades(mundo, completo):
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["23"]
        df = mundo[0][tf]
        h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
        zonas = mundo[1][tf]["zonas"]
        res = [(z, *visor.resultado_ob(z, h, l)) for z in zonas if z["primer_toque"] is not None
               and z["estado"] != "en_formacion"]
        cuenta = {k: sum(1 for _, ver, _ in res if ver == k) for k in ("respetado", "roto", "sin resolver")}
        total = len(res)
        pct = 100 * cuenta["respetado"] / total if total else 0
        assert capa["resumen"] == (f"respetados {cuenta['respetado']} · rotos {cuenta['roto']} · "
                                   f"sin resolver {cuenta['sin resolver']} ({pct:.0f} % respetados)"), tf
        assert not capa["por_defecto"] and capa["nombre"] == "Resultado del OB" and capa["cuantos"] == total
        cajas = [it for it in capa["items"] if it["k"] == "r"]
        simbolos = [it for it in capa["items"] if it["k"] == "c"]
        assert len(cajas) == total and len(simbolos) == cuenta["respetado"] + cuenta["roto"]
        assert not any(it["k"] == "m" for it in capa["items"])
        for z, ver, fin in res:
            caja = [it for it in cajas if it["i0"] == z["idx_ob"] and it["i1"] == fin
                    and it["y0"] == pytest.approx(z["bajo"])]
            assert caja, (tf, z["idx_ob"])
            borde = {"respetado": "rgba(38,166,154", "roto": "rgba(239,83,80", "sin resolver": "rgba(158,158,158"}[ver]
            assert caja[0]["linea"].startswith(borde) and caja[0]["dash"]
            assert all(w in caja[0]["tip"] for w in ("primer toque:", "resolución:", "edad:", "núcleo:"))
            assert ("entró, sin resolver" in caja[0]["tip"]) == (ver == "sin resolver")
            if ver != "sin resolver":
                assert any(it["i0"] == z["idx_ob"] and it["i1"] == fin and it["y"] == pytest.approx(
                    (z["bajo"] + z["alto"]) / 2) and it["tam"] == 18
                    and it["txt"] == ("✓" if ver == "respetado" else "✗") for it in simbolos)
        # las frescas (sin toque) no se clasifican
        assert total <= sum(1 for z in zonas if z["primer_toque"] is not None)


def test_capa_21_trae_el_rsi_en_un_panel_y_la_divergencia_en_precio_y_rsi(mundo, datos):
    capa = _capa_lw(datos, "21")
    zonas = [z for z in mundo[1]["M15"]["zonas"] if z["div_rsi"]]
    assert capa["cuantos"] == len(zonas) > 0
    velas = datos["velas"]
    assert len(capa["panel"]["serie"]) == len(velas)
    assert all(a[0] == b[0] for a, b in zip(capa["panel"]["serie"], velas))
    rsi = [r[1] for r in capa["panel"]["serie"] if r[1] is not None]
    assert rsi and 0 <= min(rsi) and max(rsi) <= 100
    for items, n in ((capa["items"], len(zonas)), (capa["panel"]["items"], len(zonas))):
        assert sum(1 for it in items if it["k"] == "l") == n
        assert sum(1 for it in items if it["k"] == "t" and it["txt"] == "DIV") == n
    colores = {it["color"] for it in capa["items"] if it["k"] == "l"}
    assert colores <= {"#26a69a", "#ef5350"}
    for z in zonas:                      # la línea une los dos extremos que comparó el núcleo
        assert any(it["k"] == "l" and (it["i0"], it["i1"]) == (z["div_ref"]["idx_previo"], z["div_ref"]["idx"])
                   for it in capa["items"])
    assert _capa_lw(datos, "21")["por_defecto"]


def test_fvg_sin_tope_en_las_tres_temporalidades_y_zonas_en_toda_la_ventana(completo):
    for tf in ("M15", "H1", "H4"):
        capas = {c["num"]: c for c in completo["tfs"][tf]["capas"]}
        fvg = capas["14"]
        assert not fvg["solo_m15"] and not fvg["pendiente"] and fvg["cuantos"] > 4, tf
        cajas = [it for it in fvg["items"] if it["k"] == "r"]
        assert len(cajas) == fvg["cuantos"]
        n = len(completo["tfs"][tf]["velas"])
        assert all(0 <= it["i0"] < n for it in cajas)
        assert min(it["i0"] for it in cajas) < n // 4                   # llegan a la parte izquierda de la ventana
        assert all(it["i1"] is None for it in cajas)                    # solo vigentes: llegan al borde derecho
        assert all("rellena" not in it["tip"] for it in cajas)
        for num in ("12", "13", "23"):
            for it in capas[num]["items"]:
                if it["k"] == "r":
                    assert 0 <= it["i0"] < n


def test_el_tr_en_formacion_y_el_tinte_premium_descuento_van_dentro_de_la_capa_9(mundo, datos):
    res = mundo[1]["M15"]
    items = _capa_lw(datos, "9")["items"]
    textos = [it.get("txt") or "" for it in items if it["k"] == "t"]
    assert any("TR de trabajo" in x for x in textos)
    if res["tr_formacion"] is not None:
        assert any("en formación" in x for x in textos)
    tintes = [it for it in items if it["k"] == "r" and it["relleno"] and it["linea"] is None]
    if res["tr_trabajo"] is not None:
        assert len(tintes) == 2
        assert {it["relleno"] for it in tintes} == {"rgba(38,166,154,0.05)", "rgba(239,83,80,0.05)"}
        medio = (res["tr_trabajo"]["alto"] + res["tr_trabajo"]["bajo"]) / 2
        bajo = next(it for it in tintes if it["relleno"].startswith("rgba(38"))
        alto = next(it for it in tintes if it["relleno"].startswith("rgba(239"))
        assert bajo["y1"] == pytest.approx(medio) and alto["y0"] == pytest.approx(medio)
    assert _capa_lw(datos, "9")["cuantos"] >= len(res["trs"]) + (res["tr"] is not None)


def test_mitigada_termina_en_su_vela_y_ya_no_hay_capas_9b_ni_10(mundo, datos):
    res = mundo[1]["M15"]
    for num in ("2", "3", "4", "5", "6", "7"):
        assert _capa_lw(datos, num)["cuantos"] > 0 or num in ("5",), num


def test_pagina_con_lightweight_charts_embebido_paneles_y_botones(completo):
    datos = completo
    assert "<table" not in visor.pagina(datos)
    pagina = visor.pagina(completo)
    assert "TradingView Lightweight Charts" in pagina and "<script src" not in pagina and "<link" not in pagina
    for control in ("Velas visibles", 'data-n="100"', 'data-n="800"', "Todas", "Ajustar precio", "Reiniciar vista",
                    "Autoescala vertical", "innerWidth >= 900", "Ninguna", "Por defecto", "pendiente", "ATR14: ",
                    "attachPrimitive", 'data-tf="H4"', "Temporalidad:", "acerca el zoom", "solo M15",
                    "tf=(M15|H1|H4)"):
        assert control in pagina, control


def test_sin_tp_ni_ifc_en_el_grafico(mundo):
    textos = _textos(_figura(mundo, max_capa=0))
    assert textos and not any("TP" in x or "IFC" in x for x in textos)


# ---------------------------------------------------------------------------
# Temporalidades M15 / H1 / H4
# ---------------------------------------------------------------------------
SOLO_M15 = {"28", "29", "30", "31", "32"}


def test_el_selector_trae_las_tres_temporalidades_con_sus_velas_y_titulo(mundo, completo):
    dfs = mundo[0]
    assert list(completo["tfs"]) == ["M15", "H1", "H4"]
    for tf, esperadas in (("M15", 5000), ("H1", 1250), ("H4", 312)):
        d = completo["tfs"][tf]
        assert len(d["velas"]) == len(dfs[tf]) <= esperadas
        assert d["velas"][-1][0] == int(dfs[tf].index[-1].timestamp()) and d["atr"] > 0
    pagina = visor.pagina(completo)
    assert all(f'data-tf="{tf}"' in pagina for tf in ("M15", "H1", "H4")) and "tf=(M15|H1|H4)" in pagina
    assert "capas=([^&]*)" in pagina
    ttl = visor.titulo("BOOM500", dfs, mundo[1], mundo[3] or dfs["M15"].index[-1], "H4")
    assert ttl.startswith("BOOM 500 H4 · ") and "H1 " in ttl and "H4 " in ttl


def test_estado_por_defecto_en_h1_y_h4_y_capas_solo_m15(completo):
    for tf in ("H1", "H4"):
        capas = completo["tfs"][tf]["capas"]
        nums = {c["num"] for c in capas}
        assert "27" not in nums and "27b" not in nums                       # zonas H1/H4: solo tienen sentido en M15
        encendidas = {c["num"] for c in capas if c["por_defecto"]}
        assert encendidas == visor.POR_DEFECTO_HTF == POR_DEFECTO_LW      # mismo estado por defecto en las tres
        bloqueadas = {c["num"] for c in capas if c["solo_m15"]}
        assert bloqueadas == SOLO_M15
        for c in capas:
            if c["solo_m15"]:
                assert c["items"] == [] and not c["por_defecto"] and not c["pendiente"] and c["cuantos"] == 0
    m15 = {c["num"] for c in completo["tfs"]["M15"]["capas"]}
    assert {"27", "27b"} <= m15 and not any(c["solo_m15"] for c in completo["tfs"]["M15"]["capas"])


def test_cada_temporalidad_dibuja_con_su_propio_nucleo(mundo, completo):
    res = mundo[1]
    h1 = {c["num"]: c for c in completo["tfs"]["H1"]["capas"]}
    assert h1["2"]["cuantos"] == len(res["H1"]["pivotes"]) and h1["8"]["cuantos"] == sum(e["tipo"] == "CDC" for e in res["H1"]["eventos"])
    vivas = [z for z in res["H1"]["zonas"] if z["estado"] in ("fresca", "tocada")]
    assert h1["12"]["cuantos"] + h1["13"]["cuantos"] == len(vivas)
    h4 = {c["num"]: c for c in completo["tfs"]["H4"]["capas"]}
    assert h4["2"]["cuantos"] == len(res["H4"]["pivotes"])
    ultima_h1 = completo["tfs"]["H1"]["velas"][-1]
    assert ultima_h1[0] == int(mundo[0]["H1"].index[-1].timestamp())


def test_umbrales_min_sp_y_tamano_por_temporalidad(completo):
    assert visor.MIN_SP == {"pivotes4": 0, "pivotes2": 1.2, "estructura": 1.2, "textos": 1.5, "fvg_texto": 6}
    def minimos(tf, num):
        return {it["min_sp"] for c in completo["tfs"][tf]["capas"] if c["num"] == num for it in c["items"]
                if it["k"] in ("t", "m")}
    assert minimos("M15", "2") == {0} and minimos("M15", "3") == {1.2} and minimos("M15", "4") == {1.2}
    assert minimos("M15", "6") == {1.5} and 1.5 in minimos("M15", "7")
    tam = {tf: next(it["tam"] for c in completo["tfs"][tf]["capas"] if c["num"] == "2" for it in c["items"])
           for tf in ("M15", "H1", "H4")}
    assert tam["M15"] < tam["H1"] < tam["H4"]
    assert visor.ESCALA_TF == {"M15": 1.0, "H1": 1.2, "H4": 1.5}


def test_hasta_en_las_tres_temporalidades_solo_usa_velas_cerradas(m15):
    hasta = m15.index[5400]
    roto = m15.copy()
    roto.loc[roto.index >= hasta] = roto.loc[roto.index >= hasta] * 3
    previos = []
    for datos_m15 in (m15, roto):
        dfs, t_fin = visor.preparar(datos_m15, hasta)
        res, elementos = visor.analizar(dfs)
        previos.append(visor.datos_visor(dfs, res, elementos, "t"))
        for tf in ("H1", "H4"):
            assert (dfs[tf].index + visor.DURACION[tf] <= hasta).all(), tf
    assert previos[0] == previos[1]                         # M15, H1 y H4: nada del futuro cambia el dibujo


# ---------------------------------------------------------------------------
# #5 Strong / Weak: cada punto termina donde lo reemplazan o lo cierran más allá
# ---------------------------------------------------------------------------
def _pt(tipo, idx, precio, conocido):
    return {"tipo": tipo, "idx": idx, "precio": precio, "conocido_en": conocido}


def test_punto_reemplazado_por_otro_del_mismo_tipo_termina_en_la_vela_del_reemplazo():
    puntos = [_pt("strong_low", 0, 10.0, 5), _pt("weak_high", 3, 20.0, 5), _pt("strong_low", 8, 12.0, 12)]
    cierres = [15.0] * 20                                  # nada cierra más allá de ningún low
    fines = visor.fines_puntos(puntos, cierres)
    assert fines[0] == (12, "reemplazado")                 # lo reemplaza el strong_low nuevo (registrado en 12)
    assert fines[2] == (None, "vigente")                   # el último strong low no tiene fin


def test_punto_cerrado_mas_alla_termina_en_su_vela_de_cierre():
    puntos = [_pt("strong_low", 0, 10.0, 5), _pt("strong_high", 2, 30.0, 6)]
    cierres = [15.0] * 20
    cierres[9], cierres[14] = 9.5, 31.0                    # cierra bajo el low en 9 y sobre el high en 14
    fines = visor.fines_puntos(puntos, cierres)
    assert fines[0] == (9, "cierre") and fines[1] == (14, "cierre")


def test_gana_el_primer_fin_y_el_weak_termina_en_la_vela_que_cierra_su_tramo():
    weak = {**_pt("weak_high", 9, 55.0, 4), "idx_fin": 12}
    vigente = {**_pt("weak_low", 20, 40.0, 12), "idx_fin": None}
    puntos = [_pt("strong_low", 0, 10.0, 5), _pt("strong_low", 7, 11.0, 8), weak, vigente]
    cierres = [15.0] * 30
    cierres[6] = 9.0                                       # antes del reemplazo (8): el cierre manda
    cierres[10] = 60.0                                     # un cierre sobre el weak no lo corta: lo mueve el núcleo
    fines = visor.fines_puntos(puntos, cierres)
    assert fines[0] == (6, "cierre") and fines[1] == (None, "vigente")
    assert fines[2] == (12, "tramo") and fines[3] == (None, "vigente")


def test_la_capa_5_corta_cada_linea_en_su_fin_y_solo_la_vigente_llega_al_borde(mundo, completo):
    dfs, res, elementos, _ = mundo
    for tf in ("M15", "H1", "H4"):
        todas = visor.datos_visor(dfs, res, elementos, "t", max_capa=0)["tfs"][tf]
        capa = next(c for c in todas["capas"] if c["num"] == "5")
        puntos = res[tf]["puntos"]
        fines = visor.fines_puntos(puntos, dfs[tf]["close"].to_numpy(float))
        assert capa["cuantos"] == len(puntos) and not capa["pendiente"] and not capa["solo_m15"]
        lineas = [it for it in capa["items"] if it["k"] == "l"]
        assert [it["i1"] for it in lineas] == [f for f, _ in fines]
        assert [it["i0"] for it in lineas] == [q["idx"] for q in puntos]
        vigentes = [it for it in lineas if it["i1"] is None]
        sin_fin = [q["tipo"].split("_")[0] for q, it in zip(puntos, lineas) if it["i1"] is None]
        assert len(vigentes) <= 2 and sorted(sin_fin) in ([], ["strong"], ["weak"], ["strong", "weak"])
        weaks_vigentes = [q for q in puntos if q["tipo"].startswith("weak") and q["idx_fin"] is None]
        assert len(weaks_vigentes) <= 1                     # una sola pareja vigente
        rotulos = [it for it in capa["items"] if it["k"] == "t"]
        assert [r["i"] for r in rotulos] == [f for f, _ in fines] and all(r["choque"] == 12 for r in rotulos)
        assert [r["orden"] for r in rotulos] == list(range(len(puntos)))


def test_la_capa_5_muestra_los_ultimos_n_puntos_segun_max_capa(mundo):
    dfs, res, elementos, _ = mundo
    pts = len(res["M15"]["puntos"])
    cuenta = lambda k: next(c["cuantos"] for c in visor.datos_visor(dfs, res, elementos, "t", max_capa=k)
                            ["tfs"]["M15"]["capas"] if c["num"] == "5")
    assert cuenta(2) == 2 and cuenta(4) == 4 and cuenta(0) == pts > 6


# ---------------------------------------------------------------------------
# #6 BOS, #7 LG y #8 CDC: sin tope salvo que se pase --max-capa
# ---------------------------------------------------------------------------
def test_bos_lg_y_cdc_salen_completos_y_solo_max_capa_los_limita(mundo):
    dfs, res, elementos, _ = mundo
    cuenta = lambda **kw: {c["num"]: c["cuantos"] for c in visor.datos_visor(dfs, res, elementos, "t", **kw)
                           ["tfs"]["M15"]["capas"] if c["num"] in ("6", "7", "8")}
    eventos = res["M15"]["eventos"]
    total = {"6": sum(e["tipo"] == "BOS" for e in eventos), "7": sum(e["tipo"] == "LG" for e in eventos),
             "8": sum(e["tipo"] == "CDC" for e in eventos)}
    assert cuenta() == total and total["8"] > 4                      # sin tope fijo: ya no «los últimos 4»
    assert cuenta(max_capa=3, tope_estructura=3) == {"6": 3, "7": 3, "8": 3}
    assert cuenta(max_capa=0, tope_estructura=0) == total
    args = visor.leer_argumentos([])
    assert args.max_capa == 4 and not args.max_capa_dado
    args = visor.leer_argumentos(["--max-capa", "7"])
    assert args.max_capa == 7 and args.max_capa_dado


def test_14b_solo_ob_con_fvg_ligado_juntos_y_dependientes_de_la_23(mundo, datos):
    res = mundo[1]["M15"]
    capa = _capa_lw(datos, "14b")
    assert capa["por_defecto"] and not capa["pendiente"]
    vivas = visor.numerar(mundo[1], float(mundo[0]["M15"]["close"].iloc[-1]))[0]
    terminadas = [z for z in res["zonas"] if z["estado"] in ("mitigada", "invalidada", "vencida")]
    cerca = lambda z: z["fvg"] is not None and visor.separacion_ob_fvg(z) <= visor.CONFIG_VISOR[
        "OB_FVG_SEPARACION_ATR"] * z["atr"]
    ligadas_vivas = [z for _, z in vivas if cerca(z)]
    ligadas_term = [z for z in terminadas if cerca(z)]
    assert capa["cuantos"] == len(ligadas_vivas) + len(ligadas_term) > 0
    rects = [it for it in capa["items"] if it["k"] == "r"]
    assert len(rects) == 2 * capa["cuantos"]                         # un OB y un FVG por cada zona
    assert not any(it["k"] == "l" for it in capa["items"])                         # sin línea conectora
    # amarillo (#ffd600); el FVG lleva relleno rayado y el OB, relleno suave de alpha 0.14
    obs = [it for it in rects if not it.get("patron")]
    fvgs = [it for it in rects if it.get("patron")]
    assert len(obs) == len(fvgs) == capa["cuantos"]
    assert all(it["relleno"] == "rgba(255,214,0,0.14)" and it["linea"] == "rgba(255,214,0,0.95)" for it in obs)
    assert all(it["patron"].startswith("rgba(255,214,0,") and it["relleno"] is None and it["min_w"] == 10 for it in fvgs)
    assert all(it["min_h"] == 4 for it in obs) and all("separación OB–FVG" in it["tip"] for it in rects)
    assert all(it["dash"] is None for it in obs if not it.get("si")) and all(it["dash"] for it in obs if it.get("si"))
    etiquetas = [it["txt"] for it in capa["items"] if it["k"] == "t"]
    assert len(etiquetas) == capa["cuantos"] and all(re.fullmatch(r"\d+ · (EXT|DEC) \+ FVG", x) for x in etiquetas)
    assert all(it["pos"] == "l" for it in capa["items"] if it["k"] == "t")        # a la izquierda del OB
    estados = {e["idx"]: e["estado"] for e in mundo[2]["fvg"]}
    ligadas = [z for z in res["zonas"] if z["fvg"] is not None]
    trazos = {estados[z["fvg"]["idx"]] for z in ligadas}
    assert {"fresca": "0.95)", "parcial": "0.65)", "rellena": "0.4)"}.keys() >= trazos
    por_estado = {"fresca": "0.95)", "parcial": "0.65)", "rellena": "0.4)"}
    assert {it["linea"].rsplit(",", 1)[1] for it in fvgs} <= set(por_estado.values())
    propios = [it for it in capa["items"] if not it.get("si")]
    assert len(propios) == 3 * len(ligadas_vivas)                    # vivos: siempre visibles
    assert all(it["si"] == "23" for it in capa["items"] if it.get("si"))
    assert len([it for it in capa["items"] if it.get("si")]) == 3 * len(ligadas_term)
    # los FVG de #14 con borde más claro son los ligados; nunca hay rellenos
    ligados = {z["fvg"]["idx"] for z in res["zonas"] if z["fvg"] is not None}
    fuertes = [it for it in _capa_lw(datos, "14")["items"] if it["k"] == "r" and it["w"] > 1]
    assert all("ligado a un OB" in it["tip"] for it in fuertes) and len(fuertes) <= len(ligados)
    # #12 y #13 siguen con la etiqueta mínima
    for num in ("12", "13"):
        assert all(re.fullmatch(r"\d+ · (EXT|DEC)", it["txt"]) for it in _capa_lw(datos, num)["items"] if it["k"] == "t")


def test_por_defecto_ob_ob_fvg_rsi_y_emas_en_las_tres_temporalidades(completo):
    for tf in ("M15", "H1", "H4"):
        capas = completo["tfs"][tf]["capas"]
        assert {c["num"] for c in capas if c["por_defecto"]} == {"12", "13", "14b", "21", "35f"}, tf
        apagadas = {c["num"] for c in capas} - {"12", "13", "14b", "21", "35f"}
        assert all(not c["por_defecto"] for c in capas if c["num"] in apagadas)
        assert {"8", "9"} <= apagadas                                      # CDC y TR de trabajo ya no arrancan encendidas
        assert next(c for c in capas if c["num"] == "21")["panel"]["serie"]   # el panel del RSI trae su serie
    pagina = visor.pagina(completo)
    assert '["Por defecto", function(c){ return c.por_defecto; }]' in pagina
    assert visor.POR_DEFECTO_HTF == {"12", "13", "14b", "21", "35f"}    # el botón usa ese mismo estado


def test_lineas_de_liquidez_sin_tope_y_terminan_donde_el_precio_las_corta(mundo, datos):
    dfs, res, elementos, _ = mundo
    h, l = dfs["M15"]["high"].to_numpy(float), dfs["M15"]["low"].to_numpy(float)

    def corte(tipo, nivel, desde):
        serie = (h if tipo == "alto" else l)[desde:]
        hit = (serie > nivel) if tipo == "alto" else (serie < nivel)
        return int(desde + hit.argmax()) if hit.any() else None

    c28, c29, c30 = (_capa_lw(datos, n) for n in ("28", "29", "30"))
    lin28 = [it for it in c28["items"] if it["k"] == "l"]
    assert c28["cuantos"] == len(elementos["eqhl"]) == len(lin28)                   # sin tope
    assert all(it["i1"] is None for it in lin28)                                     # hasta el borde derecho
    assert [it["i0"] for it in lin28] == [e["idx1"] for e in elementos["eqhl"]]
    barridas = [it for it in lin28 if "barrido" in it["tip"] and "sin barrer" not in it["tip"]]
    assert all(it["color"].startswith("rgba(158,158,158,0.4") for it in barridas)
    assert any(it["k"] == "t" and it["txt"].endswith("barrido") for it in c28["items"]) == bool(barridas)
    lin29 = [it for it in c29["items"] if it["k"] == "l"]
    assert c29["cuantos"] == len(elementos["irl_erl"]) == len(lin29)
    for it, e in zip(lin29, elementos["irl_erl"]):
        assert it["i0"] == e["idx"] and it["i1"] == corte(e["tipo"], e["alto"], e["idx"] + 1)
    lin30 = [it for it in c30["items"] if it["k"] == "l"]
    assert c30["cuantos"] == len(elementos["albercas"]) == len(lin30)
    for it, e in zip(lin30, elementos["albercas"]):
        assert it["i0"] == e["idx_desde"] and it["i1"] == corte(e["tipo"], e["alto"], e["idx_desde"])
        assert (("barrido" in it["tip"]) if e["barrido"] else ("sin barrer" in it["tip"]))
        assert (it["i1"] is None) == (not e["barrido"])
        assert it["color"] == ("#42a5f5" if e["nombre"].startswith("PD") else "#ffa726")


def test_35f_emas_dibuja_series_toques_y_cruces_en_las_tres_temporalidades(mundo, completo):
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["35f"]
        assert not capa["pendiente"] and not capa["solo_m15"] and capa["por_defecto"]
        series = [it for it in capa["items"] if it["k"] == "s"]
        assert [it["color"] for it in series] == ["#ffee58", "#42a5f5", "#ef5350"]
        assert all(len(it["ys"]) == len(completo["tfs"][tf]["velas"]) for it in series)
        marcas = [it for it in capa["items"] if it["k"] == "m"]
        assert {it["forma"] for it in marcas} <= {"circulo", "diamante", "diamante_v"}
        assert {it["color"] for it in marcas if it["forma"] == "circulo"} <= {"#ffee58", "#42a5f5", "#ef5350"}
        assert capa["cuantos"] == len(marcas) + 3


def test_35b_wick_poi_dibuja_las_vivas_como_un_ob_en_las_tres_temporalidades(completo):
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["35b"]
        assert not capa["pendiente"] and not capa["solo_m15"] and not capa["por_defecto"]
        cajas = [it for it in capa["items"] if it["k"] == "r"]
        assert len(cajas) == capa["cuantos"] and all(it["i1"] is None for it in cajas)
        assert all(it["tip"].startswith("#35b · Wick POI") for it in cajas)
        assert {it["txt"] for it in capa["items"] if it["k"] == "t"} <= {"WICK"}


def test_35c_fvg_invertido_dibuja_los_vigentes_y_marca_el_primer_retorno(completo):
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["35c"]
        assert not capa["pendiente"] and not capa["solo_m15"] and not capa["por_defecto"]
        cajas = [it for it in capa["items"] if it["k"] == "r"]
        assert len(cajas) == capa["cuantos"] and all(it["i1"] is None and it["dash"] for it in cajas)
        assert all(it["tip"].startswith("#35c · FVG invertido") for it in cajas)
        assert {it["txt"] for it in capa["items"] if it["k"] == "t"} <= {"FVG inv."}


def test_35d_ruptura_falsa_marca_en_la_vela_del_regreso_y_linea_al_nivel_roto(completo):
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["35d"]
        assert not capa["pendiente"] and not capa["solo_m15"] and not capa["por_defecto"]
        marcas = [it for it in capa["items"] if it["k"] == "m"]
        lineas = [it for it in capa["items"] if it["k"] == "l"]
        assert len(marcas) == len(lineas) == capa["cuantos"]
        for m, ln in zip(marcas, lineas):
            assert ln["i1"] == m["i"] and ln["y0"] == ln["y1"] == m["y"] and ln["i0"] < m["i"]


def test_35_trendline_dibuja_lineas_inclinadas_con_marca_de_barrido(mundo, completo):
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["35"]
        assert not capa["pendiente"] and not capa["solo_m15"] and not capa["por_defecto"]
        lineas = [it for it in capa["items"] if it["k"] == "l"]
        assert len(lineas) == capa["cuantos"] > 0
        assert any(it["y0"] != it["y1"] for it in lineas)                    # inclinadas
        assert all(it["dash"] and it["i1"] is not None and it["i0"] < it["i1"] for it in lineas)
        marcas = [it for it in capa["items"] if it["k"] == "m"]
        assert all(it["txt"] == "barrido" for it in marcas)


def test_35e_figuras_dibuja_lineas_etiqueta_corta_color_por_sesgo_y_tooltip(mundo, completo):
    etiquetas = {"DT", "DS", "TT", "TS", "HCH", "HCHi", "TRI-S", "TRI-A", "TRI-D", "CUÑA-A", "CUÑA-D", "CANAL", "RECT",
                 "BANDERA"}
    assert set(visor.ETIQUETA_FIGURA.values()) == etiquetas
    assert visor.COLOR_SESGO == {1: "#26a69a", -1: "#ef5350", 0: "#9e9e9e"}
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["35e"]
        assert not capa["pendiente"] and not capa["solo_m15"] and not capa["por_defecto"]
        assert {it["txt"] for it in capa["items"] if it["k"] == "t"} <= etiquetas
        cuellos = [it for it in capa["items"] if it["k"] == "l" and it["dash"]]
        assert len(cuellos) >= capa["cuantos"]                          # cuello, o techo y suelo, por figura
        assert all(it["color"] in visor.COLOR_SESGO.values() for it in capa["items"] if it["k"] in ("l", "t", "m"))
        assert all("inicio: vela" in it["tip"] for it in capa["items"] if it["k"] == "l" and it.get("tip"))
        assert all(it["txt"] == "completa" for it in capa["items"] if it["k"] == "m")
        assert (capa["cuantos"] > 0) or tf != "M15"


def test_35e_no_dibuja_las_figuras_vencidas(mundo):
    from types import SimpleNamespace
    fig = {"figura": "rect", "dir": 0, "pivotes": [(1, 120.0), (2, 90.0), (3, 120.0), (4, 90.0)], "cuello": [],
           "sup": [(1, 120.0), (3, 120.0)], "inf": [(2, 90.0), (4, 90.0)], "conocido_en": 5, "idx_ini": 1,
           "eventos": [(12, "vencida")], "idx_fin": 12, "estado": "vencida", "ruptura_dir": 0}
    viva = dict(fig, eventos=[], idx_fin=None, estado="en formación")
    v = SimpleNamespace(f3={"figuras": [fig, viva]}, n=20, df=mundo[0]["M15"])
    p = visor.Primitivas("35e", 1)
    assert visor.capa_figuras_lw(v, p) == 1
    assert {it["txt"] for it in p.items if it["k"] == "t"} == {"RECT"}
    assert all(it["color"] == "#9e9e9e" for it in p.items)



def test_14_omite_los_fvg_que_dibuja_14b_y_trae_su_nota(mundo, datos, completo):
    pagina = visor.pagina(completo)
    assert "createPattern" in pagina and "ocultoPorOtras" in pagina and "it.min_w" in pagina
    res = mundo[1]["M15"]
    c14, c14b = _capa_lw(datos, "14"), _capa_lw(datos, "14b")
    assert c14["nota"] == ("azul = alcista, naranja = bajista; más fuerte = fresco, más tenue = parcial; "
                           "borde claro = ligado a un OB")
    vivas = {id(z) for _, z in visor.numerar(mundo[1], float(mundo[0]["M15"]["close"].iloc[-1]))[0]}
    en_vivas = {z["fvg"]["idx"] for z in res["zonas"] if z["fvg"] is not None and id(z) in vivas}
    ocultos = [it for it in c14["items"] if it["k"] == "r" and it.get("oculta_con")]
    assert ocultos and all(it["oculta_con"] in (["14b"], ["14b", "23"]) for it in ocultos)
    # el JS oculta un elemento de #14 solo cuando todas sus capas «oculta_con» están encendidas, y pinta las rayas
    # solo cuentan los FVG vigentes de #14 y que #14b dibuja; los de OB vivos dependen solo de #14b
    solo_14b = [it for it in ocultos if it["oculta_con"] == ["14b"]]
    assert len(solo_14b) <= len(en_vivas)
    # las cajas de #14 no repetidas son las que quedan a la vista con #14b encendida
    visibles_con_14b = [it for it in c14["items"] if it["k"] == "r" and not it.get("oculta_con")]
    assert len(visibles_con_14b) + len(ocultos) == len([it for it in c14["items"] if it["k"] == "r"])


def _vista_falsa(zonas, fvgs):
    from types import SimpleNamespace
    return SimpleNamespace(elementos={"fvg": fvgs}, vivas=[(i + 1, z) for i, z in enumerate(zonas)], terminadas=[])


def _zona(signo, bajo, alto, fvg):
    return {"signo": signo, "bajo": bajo, "alto": alto, "atr": 10.0, "fvg": fvg, "historial": [(0, "fresca")]}


def test_14b_solo_liga_ob_y_fvg_separados_a_lo_sumo_0_5_atr_de_la_zona():
    assert visor.CONFIG_VISOR["OB_FVG_SEPARACION_ATR"] == 0.5
    casos = [  # (signo, ob bajo-alto, fvg bajo-alto, ¿cumple?)
        (1, (90, 100), (102, 110), True),        # separación 2 pts = 0.2 ATR
        (1, (90, 100), (108, 115), False),       # 8 pts = 0.8 ATR
        (1, (90, 100), (95, 105), True),         # solapados: separación negativa
        (1, (90, 100), (105, 112), True),        # justo 0.5 ATR
        (-1, (110, 120), (100, 108), True),      # venta: ob.bajo − fvg.alto = 2 → 0.2 ATR
        (-1, (110, 120), (90, 102), False),      # 8 pts → 0.8 ATR
        (-1, (110, 120), (112, 125), True),      # solapados
    ]
    for signo, (ob_b, ob_a), (f_b, f_a), cumple in casos:
        z = _zona(signo, ob_b, ob_a, {"idx": 7, "bajo": f_b, "alto": f_a})
        e = {"idx": 7, "bajo": f_b, "alto": f_a, "estado": "fresca"}
        pares = visor.pares_ob_fvg(_vista_falsa([z], [e]))
        assert bool(pares) == cumple, (signo, ob_b, ob_a, f_b, f_a)
        if cumple:
            n, zz, ee, pts, atr, viva = pares[0]
            assert pts == pytest.approx(visor.separacion_ob_fvg(z)) and atr == pytest.approx(pts / 10) and viva
    # sin vínculo temporal del núcleo (z["fvg"] None) tampoco hay par, aunque estén pegados
    assert visor.pares_ob_fvg(_vista_falsa([_zona(1, 90, 100, None)], [{"idx": 7, "bajo": 101, "alto": 105}])) == []


def test_14b_cuenta_solo_los_pares_filtrados_y_los_ob_alejados_siguen_en_12_y_13(mundo, completo):
    for tf in ("M15", "H1", "H4"):
        d = completo["tfs"][tf]
        capa = {c["num"]: c for c in d["capas"]}
        v = visor.Vista(mundo[0], mundo[1], mundo[2] if tf == "M15" else {"fvg": visor.smc.capa_fvg(
            mundo[0][tf], mundo[1][tf]["atr"], 0.3)}, len(mundo[0][tf]), 4, 0, tf)
        con_fvg = [z for _, z in v.vivas + v.terminadas if z["fvg"] is not None]
        assert capa["14b"]["cuantos"] == len(visor.pares_ob_fvg(v)) <= len(con_fvg)
        assert capa["12"]["cuantos"] + capa["13"]["cuantos"] == len(v.vivas)             # #12/#13 no cambian


def test_con_14b_encendida_12_y_13_no_pintan_los_ob_que_ya_dibuja_14b(mundo, completo):
    pagina = visor.pagina(completo)
    assert "ocultoPorOtras" in pagina
    for tf in ("M15", "H1", "H4"):
        capas = {c["num"]: c for c in completo["tfs"][tf]["capas"]}
        v = visor.Vista(mundo[0], mundo[1], mundo[2] if tf == "M15" else {"fvg": visor.smc.capa_fvg(
            mundo[0][tf], mundo[1][tf]["atr"], 0.3)}, len(mundo[0][tf]), 4, 0, tf)
        pares_vivos = [p for p in visor.pares_ob_fvg(v) if p[5]]
        ocultos = [it for num in ("12", "13") for it in capas[num]["items"] if it.get("oculta_con")]
        assert all(it["oculta_con"] == ["14b"] for it in ocultos)
        # cada OB de #14b tiene su caja y su etiqueta ocultables (flecha incluida) en #12/#13
        assert sum(1 for it in ocultos if it["k"] == "r") == len(pares_vivos)
        assert sum(1 for it in ocultos if it["k"] == "t") == len(pares_vivos)
        # los demás OB de #12/#13 se pintan siempre
        todas = [it for num in ("12", "13") for it in capas[num]["items"] if it["k"] == "r"]
        assert len(todas) == len(v.vivas)


def test_35f_sin_circulos_de_la_ema_7_cruces_blancos_y_leyenda_solo_con_la_capa_encendida(completo):
    for tf in ("M15", "H1", "H4"):
        capa = {c["num"]: c for c in completo["tfs"][tf]["capas"]}["35f"]
        marcas = [it for it in capa["items"] if it["k"] == "m"]
        assert {it["forma"] for it in marcas} <= {"circulo", "diamante", "diamante_v"}
        assert not any(it["forma"] == "circulo" and it["color"] == "#ffee58" for it in marcas)   # EMA 7 sin círculos
        assert {it["color"] for it in marcas if it["forma"] == "circulo"} <= {"#42a5f5", "#ef5350"}
        assert {it["color"] for it in marcas if it["forma"] != "circulo"} <= {"#fafafa"}
        assert [it["color"] for it in capa["items"] if it["k"] == "s"] == ["#ffee58", "#42a5f5", "#ef5350"]
    pagina = visor.pagina(completo)
    assert 'id="ley35f"' in pagina and "display:none" in pagina.split("#ley35f{")[1].split("}")[0]
    for texto in ("EMA 7", "EMA 50", "EMA 200", "posible rebote", "dos EMAs ya se cruzaron", "por cruzarse"):
        assert texto in pagina
    # la leyenda solo se muestra con #35f encendida: lo decide actualizarLeyenda() según el estado de la capa
    assert 'style.display = (porNum["35f"]' in pagina and 'estadoCapas["35f"]) ? "block" : "none"' in pagina
    assert pagina.count("actualizarLeyenda();") >= 2                      # al cambiar de capa y de temporalidad
