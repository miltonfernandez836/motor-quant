"""Laboratorio: visor de 52 días (sección 5 de ESPECIFICACION_SMC.md).

Uso:
    python laboratorio/lab_visor.py --simbolo BOOM500                  # con datos hasta ahora
    python laboratorio/lab_visor.py --simbolo BOOM500 --hasta "2026-11-09 12:00" --png
    python laboratorio/lab_visor.py --simbolo BOOM500 --sin-descarga --max-capa 0

Por defecto descarga las velas que falten hasta la última cerrada y las guarda en su propia caché
(laboratorio/datos/visor_{simbolo}_M15.csv): la caché del laboratorio no se modifica (para eso está
--actualizar). Si la descarga falla, avisa y usa lo que haya guardado.

Toma las últimas 5000 velas M15 (H1/H4/D1 derivadas: 1250/312/52), corre el núcleo
y genera laboratorio/visor/visor_{simbolo}.html (TradingView Lightweight Charts embebido, con un
grupo del panel de capas por indicador, sin CDN) y, con --png, la imagen de las últimas 800 velas con las capas en su estado por defecto.

Solo dibuja: las reglas viven en smc_nucleo.py. No modifica CONFIG compartido ni el Lite.
Con --hasta el núcleo solo recibe velas cerradas hasta ese instante (UTC).

Para añadir una capa: una entrada en REGISTRO. Si su función devuelve None (indicador sin implementar) la capa
se omite; las capas futuras aparecen solas cuando smc.calcular_capas devuelva su clave.
"""
import argparse
import asyncio
import html
import json
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

LAB = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(LAB)
sys.path.insert(0, RAIZ)
sys.path.insert(0, LAB)
import lab_datos  # noqa: E402
import smc_nucleo as smc  # noqa: E402
from reporte_smc import exportar_png  # noqa: E402  (solo se usa; el Lite no se modifica)

CONFIG_VISOR = {
    "VENTANAS": {"M15": 5000, "H1": 1250, "H4": 312, "D1": 52},   # ventana de 52 días
    "VELAS_PNG": 800,
    "ANCHO_PNG": 1700, "ALTO": 900, "VELAS_INICIALES": 400,
    "VELAS_INICIALES_TF": {"M15": 400, "H1": 300, "H4": 200},   # vista inicial del HTML por temporalidad
    "CDC_ULTIMOS": 4,            # fila 8   (con --max-capa 0 se dibujan todos)
    "STRONG_WEAK_ULTIMOS": 6,    # fila 5   (con --max-capa 0 se dibujan todos)
    "OB_FVG_SEPARACION_ATR": 0.5,  # #14b: separación máxima OB–FVG en ATR de la zona [calibrar]
    "RESPETO_ATR": 1.0,          # #23: alejamiento (en ATR de la zona) que da por respetada una zona [calibrar]
    "TIMEOUT_PNG_S": 120,
    "DIAS_DESCARGA": 64,         # cuánto se baja como máximo (la ventana de 52 días con margen)
    "VELAS_CACHE": 8000,         # velas que se guardan en la caché propia del visor
}
DIR_VISOR = os.path.join(LAB, "visor")
VELA = pd.Timedelta(minutes=15)
DURACION = {"M15": VELA, "H1": pd.Timedelta(hours=1), "H4": pd.Timedelta(hours=4), "D1": pd.Timedelta(days=1)}
FMT = "%Y-%m-%d %H:%M:%S"
GRIS = "#bdbdbd"                                  # líneas de liquidez (sección 1.7)
RGB = {"COMPRA": "38,166,154", "VENTA": "239,83,80", "H1": "66,165,245", "H4": "171,71,188"}
TEXTO_REGLA = {"COMPRA": "#80cbc4", "VENTA": "#ff8a80"}
LEYENDA_REGLAS = ("R1 barrió liquidez · R2 rompió con cuerpo · R3 retroceso interno · R4 sin mitigar"
                  "<br>«1·R2» = zona 1, regla R2 · RSI = sobreventa/sobrecompra en la vela del OB · "
                  "DIV = divergencia RSI · FVG = hueco de precio junto al OB")


# =====================================================================
# Datos
# =====================================================================
def ruta_cache_visor(simbolo):
    return os.path.join(lab_datos.DIR_DATOS, f"visor_{simbolo}_M15.csv")


def _unir(*marcos):
    """Velas de varios orígenes sin repetir (gana el último) y en orden."""
    con_datos = [m for m in marcos if len(m)]
    if not con_datos:
        return marcos[0]
    todo = pd.concat(con_datos)
    return todo[~todo.index.duplicated(keep="last")].sort_index()


def datos_locales(simbolo):
    """Caché del laboratorio más las velas recientes que ya haya bajado el visor."""
    laboratorio = lab_datos.cargar(simbolo)
    try:
        propias = pd.read_csv(ruta_cache_visor(simbolo))
    except FileNotFoundError:
        return laboratorio
    propias.index = pd.to_datetime(propias["epoch"], unit="s", utc=True)
    propias.index.name = "datetime"
    return _unir(laboratorio, propias[["open", "high", "low", "close"]].astype(float))


def completar_hasta_hoy(simbolo, local, ahora=None):
    """Añade a 'local' las velas M15 CERRADAS que falten hasta ahora y las guarda en la caché del visor.
    Si la descarga falla, avisa y devuelve lo local."""
    ahora = int(time.time()) if ahora is None else int(ahora)
    vela_s = int(VELA.total_seconds())
    ultima = int(local.index[-1].timestamp()) if len(local) else 0
    if ahora < ultima + 2 * vela_s:                  # la siguiente vela aún no ha cerrado
        return local
    desde = max(ultima, ahora - CONFIG_VISOR["DIAS_DESCARGA"] * 86400)
    codigo = smc.CONFIG["ACTIVOS"][simbolo]["codigo"]
    print("⬇️ Descargando las velas que faltan hasta ahora...", flush=True)
    try:
        velas = asyncio.run(lab_datos.bajar(codigo, "latest", desde, smc.CONFIG["RED"]))
    except Exception as e:
        print(f"⚠️ No se pudo descargar ({e!r}): se usan los datos guardados.")
        return local
    cerradas = sorted((c for c in velas.values() if c["epoch"] + vela_s <= ahora), key=lambda c: c["epoch"])
    if not cerradas:
        print("⚠️ Deriv no entregó velas nuevas: se usan los datos guardados.")
        return local
    nuevas = pd.DataFrame(cerradas)
    nuevas.index = pd.to_datetime(nuevas["epoch"], unit="s", utc=True)
    nuevas.index.name = "datetime"
    todo = _unir(local, nuevas[["open", "high", "low", "close"]].astype(float))
    guardar = todo.iloc[-CONFIG_VISOR["VELAS_CACHE"]:].copy()
    guardar.insert(0, "epoch", [int(t.timestamp()) for t in guardar.index])
    os.makedirs(lab_datos.DIR_DATOS, exist_ok=True)
    guardar.to_csv(ruta_cache_visor(simbolo), index=False)
    return todo


def preparar(m15, hasta=None):
    """Ventanas del visor con SOLO velas cerradas hasta 'hasta' (por defecto, todas las de la caché).
    Devuelve (dfs, instante de cierre de la última vela M15 incluida)."""
    if hasta is not None:
        m15 = m15[m15.index + VELA <= hasta]
    if len(m15) == 0:
        raise SystemExit("No hay velas M15 hasta esa fecha (revisa --hasta o la conexión).")
    t_fin = m15.index[-1] + VELA
    ventanas = CONFIG_VISOR["VENTANAS"]
    dfs = {"M15": m15.iloc[-ventanas["M15"]:]}
    for tf in ("H1", "H4", "D1"):
        d = lab_datos.derivar(m15, tf)
        dfs[tf] = d[d.index + DURACION[tf] <= t_fin].iloc[-ventanas[tf]:]
    return dfs, t_fin


def analizar(dfs):
    """Núcleo + todas las capas opcionales que existan (las no implementadas no devuelven nada)."""
    res = smc.analizar(dfs)
    claves = set(smc.CONFIG["CAPAS"]) | {c.clave for c in REGISTRO if c.clave} | {c.clave for c in REGISTRO_LW if c.clave}
    return res, smc.calcular_capas(res, dfs, claves)


def numerar(res, precio, tf="M15"):
    """(vivas, mitigadas) como listas de (N, zona). Vivas = frescas y tocadas: COMPRA primero y luego VENTA,
    cada grupo por cercanía al precio (fila 25). Las mitigadas continúan la numeración."""
    def orden(z):
        return z["dir"] != "COMPRA", smc._distancia(z, precio)
    zonas = res[tf]["zonas"]
    vivas = sorted([z for z in zonas if z["estado"] in smc.ESTADOS_CANDIDATOS], key=orden)
    mitigadas = sorted([z for z in zonas if z["estado"] == "mitigada"], key=orden)
    return (list(enumerate(vivas, 1)), list(enumerate(mitigadas, len(vivas) + 1)))


def marcas(z):
    return [nombre for nombre, hay in (("RSI", z["rsi_extremo"]), ("DIV", z["div_rsi"]),
                                       ("FVG", z["fvg"] is not None)) if hay]


def detalle(z):
    """Texto del hover de una zona: rango, posición en el TR y profundidad (los porcentajes viven aquí)."""
    partes = [f"{z['dir']} {z['bajo']:.1f}–{z['alto']:.1f}"]
    if z["pos_tr"] is not None:
        partes.append(f"pos. {z['pos_tr']:.0f} % ({z['etiqueta_pd']})")
    if z["prof_pct"] is not None:
        partes.append(f"prof. {z['prof_pct']:.0f} %")
    return "<br>".join(partes)


def etiqueta(n, z, puntaje=True):
    tipo = "EXT" if z["tipo"] == "Extremo" else "DEC"
    cabeza = f"{n} · {tipo} {z['puntaje']}/4" if puntaje else f"{n} · {tipo}"
    return " · ".join([cabeza, z["estado"]] + marcas(z))


# =====================================================================
# Vista: lo que necesitan las funciones de dibujo
# =====================================================================
class Vista:
    def __init__(self, dfs, res, elementos, n_velas, max_capa, agrupar, tf="M15", tope_estructura=None):
        # Fase 3: el núcleo las entrega por temporalidad ({tf: [elementos]}); aquí queda solo la de esta vista
        es_f3 = lambda k, e: k in smc.FASE3_CLAVES and isinstance(e, dict)
        self.f3 = {k: e.get(tf, []) for k, e in elementos.items() if es_f3(k, e)}
        elementos = {k: e for k, e in elementos.items() if not es_f3(k, e)}
        self.dfs, self.res, self.elementos, self.max_capa, self.agrupar = dfs, res, elementos, max_capa, agrupar
        self.tope_estructura = tope_estructura   # BOS, LG y CDC (HTML): None = todos; N = los últimos N (--max-capa dado)
        self.tf = tf
        self.df = dfs[tf]
        self.m15 = res[tf]            # resultado del núcleo de la temporalidad que se dibuja
        self.n = len(self.df)
        self.i0 = max(0, self.n - n_velas)
        visibles = self.df.iloc[self.i0:]
        self.x = list(self.df.index.strftime(FMT))
        self.margen = max(14, int((self.n - self.i0) * 0.07))        # velas libres a la derecha
        self.x_izq = self.x[self.i0]
        self.x_der = (self.df.index[-1] + VELA * self.margen).strftime(FMT)
        pad = (visibles["high"].max() - visibles["low"].min()) * 0.035
        self.y0, self.y1 = float(visibles["low"].min() - pad), float(visibles["high"].max() + pad)
        self.span = self.y1 - self.y0
        self.precio = float(self.df["close"].iloc[-1])
        self.vivas, self.mitigadas = numerar(res, self.precio, tf)
        # zonas terminadas (mitigadas, invalidadas, vencidas): la numeración sigue a las mitigadas
        otras = sorted([z for z in res[tf]["zonas"] if z["estado"] in ("invalidada", "vencida")],
                       key=lambda z: (z["dir"] != "COMPRA", smc._distancia(z, self.precio)))
        self.terminadas = self.mitigadas + list(enumerate(otras, len(self.vivas) + len(self.mitigadas) + 1))
        self.rsi = smc.rsi_media(self.df["close"].to_numpy(float), smc.CONFIG["RSI_VENTANA"])
        self._flechas = {True: 0, False: 0}

    def hora(self, i):
        return self.df.index[i].strftime("%d %b %H:%M UTC")

    def xi(self, i):
        """Hora de la vela i; lo anterior a la ventana visible se dibuja en el borde izquierdo."""
        return self.x[max(i, self.i0)]

    def dentro(self, z):
        return z["alto"] >= self.y0 and z["bajo"] <= self.y1

    def tope(self, por_defecto):
        """Cuántos elementos admite una capa con límite propio (--max-capa 0 = sin tope)."""
        return 10 ** 9 if self.max_capa == 0 else por_defecto

    def seleccionar(self, elementos):
        """Vigentes, visibles y los más cercanos al precio, hasta --max-capa."""
        k = 10 ** 9 if self.max_capa == 0 else self.max_capa
        return smc.seleccionar_capa(elementos, self.precio, self.y0, self.y1, self.i0, k)


class Lapiz:
    """Acumula los trazos de una capa."""

    def __init__(self):
        self.trazos = []

    def __call__(self, **kw):
        kw.setdefault("hoverinfo", "skip")
        self.trazos.append(go.Scatter(**kw))

    def rect(self, x0, x1, y0, y1, texto=None, **kw):
        if texto:
            kw.update(hoveron="fills" if kw.get("fill") else "points", hoverinfo="text", text=texto)
        self(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], mode="lines", **kw)

    def texto(self, x, y, texto, color, posicion="top right", tam=10):
        self(x=[x], y=[y], mode="text", text=[texto], textposition=posicion, cliponaxis=False,
             textfont=dict(size=tam, color=color))

    def nivel(self, x0, x1, y, rotulo, color, trazo="dot", ancho=1.0):
        self(x=[x0, x1], y=[y, y], mode="lines", line=dict(color=color, width=ancho, dash=trazo))
        if rotulo:
            self.texto(x1, y, rotulo, color, "top left", 9)


def _flecha(v, lapiz, z, rotulo, color):
    """Zona fuera del eje (que no se estira): flecha en el borde con rango y distancia %."""
    arriba = z["bajo"] > v.y1
    k = v._flechas[arriba]
    v._flechas[arriba] += 1
    y = v.y1 - v.span * (0.025 + 0.026 * k) if arriba else v.y0 + v.span * (0.025 + 0.026 * k)
    borde = z["bajo"] if arriba else z["alto"]
    lapiz(x=[v.x_der], y=[y], mode="markers+text", cliponaxis=False,
          marker=dict(symbol="triangle-up" if arriba else "triangle-down", size=9, color=color),
          text=[f"{rotulo} {z['bajo']:.0f}–{z['alto']:.0f} ({(borde - v.precio) / v.precio * 100:+.1f}%)"],
          textposition="middle left", textfont=dict(size=9, color=color))


# =====================================================================
# Capas. Cada función devuelve cuántos elementos dibujó, o None si el indicador no está implementado.
# =====================================================================
def capa_zonas_vivas(v, p):
    for n, z in v.vivas:
        rgb = RGB[z["dir"]]
        if not v.dentro(z):
            _flecha(v, p, z, str(n), f"rgb({rgb})")
            continue
        texto = etiqueta(n, z)
        p.rect(v.xi(z["idx_ob"]), v.x_der, z["bajo"], z["alto"], fill="toself",
               texto=f"{texto}<br>{detalle(z)}",
               fillcolor=f"rgba({rgb},{0.38 if z['estado'] == 'fresca' else 0.12})",
               line=dict(color=f"rgba({rgb},0.95)", width=1.5, dash="solid" if z["tipo"] == "Extremo" else "dash"))
        if z["idx_ob"] < v.i0:
            texto += f" · desde {v.df.index[z['idx_ob']]:%d/%m %H:%M}"
        cerca_borde = (z["idx_ob"] - v.i0) / (v.n - v.i0 + v.margen) > 0.82
        p.texto(v.xi(z["idx_ob"]), z["alto"], texto, "white", "top left" if cerca_borde else "top right", 11)
    return len(v.vivas)


def _caja_tr(v, p, tr, color, ancho, trazo, medio):
    """Caja de un TR: el vigente llega al borde derecho; el cerrado termina en su vela de cierre."""
    cerrado = tr["idx_fin"] is not None
    xa, xb = v.xi(tr["idx_ancla"]), v.xi(tr["idx_fin"]) if cerrado else v.x_der
    opacidad = 0.28 if cerrado else 0.8
    sentido = "alcista" if tr["dir"] == 1 else "bajista"
    p.rect(xa, xb, tr["bajo"], tr["alto"], line=dict(color=f"rgba({color},{opacidad})", width=ancho, dash=trazo),
           texto=f"TR {sentido} {'cerrado' if cerrado else 'vigente'}<br>{tr['bajo']:.1f}–{tr['alto']:.1f}")
    if medio:
        y = (tr["alto"] + tr["bajo"]) / 2
        p.nivel(xa, xb, y, None, f"rgba({color},{opacidad})", "dash")
    return xb, sentido


def capa_tr_trabajo(v, p):
    cerrados = [t for t in v.m15["trs"] if t["estado"] == "establecido" and t["idx_fin"] >= v.i0]
    for t in cerrados:
        _caja_tr(v, p, t, "255,213,79", 1, "solid", True)
    tr = v.m15["tr_trabajo"]
    if tr is not None:
        xb, sentido = _caja_tr(v, p, tr, "255,213,79", 1.5, "solid", True)
        p.texto(xb, (tr["alto"] + tr["bajo"]) / 2, f"TR de trabajo {sentido} · 50%", "#ffd54f", "top left")
    return len(cerrados) + (tr is not None)


def capa_tr_formacion(v, p):
    cerrados = [t for t in v.m15["trs"] if t["estado"] != "establecido" and t["idx_fin"] >= v.i0]
    for t in cerrados:
        _caja_tr(v, p, t, "188,170,164", 0.8, "dot", False)
    tr = v.m15["tr_formacion"]
    if tr is not None:
        xb, sentido = _caja_tr(v, p, tr, "188,170,164", 0.8, "dot", False)
        p.texto(xb, tr["bajo"], f"TR {sentido} en formación", "#bcaaa4", "bottom left", 9)
    return len(cerrados) + (tr is not None)


def capa_cdc(v, p):
    eventos = [e for e in v.m15["eventos"] if e["tipo"] == "CDC" and e["idx"] >= v.i0]
    eventos = eventos[-v.tope(CONFIG_VISOR["CDC_ULTIMOS"]):]
    for e in eventos:
        p(x=[v.xi(e["idx_nivel"]), v.xi(e["idx"])], y=[e["nivel"], e["nivel"]], mode="lines+text",
          text=["", "CDC"], textposition="top left", line=dict(color="#ff9800", width=1.5, dash="dashdot"),
          textfont=dict(size=10, color="#ffb74d"))
    return len(eventos)


def pastillas(v):
    """Pastillas R1-R4 de las zonas vivas, cada una en el sitio exacto donde ocurre:
    (vela, precio, lado, texto, dirección). lado: +1 encima, -1 debajo, 0 junto al final de la zona."""
    h, l = v.df["high"].to_numpy(float), v.df["low"].to_numpy(float)
    out = []
    for n, z in v.vivas:
        if not v.dentro(z):
            continue
        d = z["signo"]
        lg = z["r1_lg"]
        if z["r1"] and lg["idx"] >= v.i0:
            out.append((lg["idx"], float(l[lg["idx"]] if d == 1 else h[lg["idx"]]), -d, f"{n}·R1", z["dir"]))
        t = z["idx_creacion"]
        if z["r2"] and t >= v.i0:
            out.append((t, float(h[t] if d == 1 else l[t]), d, f"{n}·R2", z["dir"]))
        piv = z["r3_pivote"]
        if z["r3"] and piv["idx"] >= v.i0:
            out.append((piv["idx"], piv["precio"], 1 if piv["tipo"] == "alto" else -1, f"{n}·R3", z["dir"]))
        if z["estado"] != "mitigada":
            out.append((v.n - 1, z["medio"], 0, f"{n}·R4", z["dir"]))
    return out


def _agrupar(v, items):
    """Junta en un solo rótulo las pastillas del mismo lado que caerían encima unas de otras."""
    grupos = []
    for i, y, lado, texto, direccion in sorted(items, key=lambda e: (e[2], e[0], e[1])):
        if not v.agrupar:                  # HTML (con zoom): solo las de la misma vela; cada R4 en su zona
            junta = lambda g: lado != 0 and g["lado"] == lado and g["i"] == i
        elif lado == 0:                    # imagen fija, R4: zonas casi a la misma altura
            junta = lambda g: g["lado"] == 0 and abs(g["y"] - y) <= v.span * 0.022
        else:                              # imagen fija: velas y precios cercanos
            junta = lambda g: g["lado"] == lado and abs(g["i"] - i) <= v.agrupar and abs(g["y"] - y) <= v.span * 0.03
        g = next((g for g in grupos if junta(g)), None)
        if g is None:
            g = {"i": i, "y": y, "lado": lado, "dir": direccion, "textos": []}
            grupos.append(g)
        g["textos"].append(texto)
    return grupos


def capa_reglas(v, p):
    for _, z in v.vivas:                                     # R1: línea del pivote barrido a la vela del barrido
        lg = z["r1_lg"]
        if v.dentro(z) and z["r1"] and lg["idx"] >= v.i0:
            p(x=[v.xi(lg["idx_nivel"]), v.xi(lg["idx"])], y=[lg["nivel"], lg["nivel"]], mode="lines",
              line=dict(color="white", width=1.2))
    items = pastillas(v)
    for g in _agrupar(v, items):
        color = TEXTO_REGLA[g["dir"]]
        posicion = {1: "top center", -1: "bottom center", 0: "middle right"}[g["lado"]]
        separador = " " if g["lado"] == 0 else "<br>"
        p(x=[v.x[g["i"]]], y=[g["y"]], mode="markers+text", cliponaxis=False,
          text=[f"<b>{separador.join(g['textos'])}</b>"], textposition=posicion,
          marker=dict(symbol="square", size=6, color=color, line=dict(color="white", width=1)),
          textfont=dict(size=10, color=color), hoverinfo="text", hovertext=[" ".join(g["textos"])])
    return len(items)


def capa_mitigadas(v, p):
    total = 0
    for direccion in ("COMPRA", "VENTA"):
        xs, ys, textos = [], [], []
        for n, z in v.mitigadas:
            fin = next(i for i, e in z["historial"] if e == "mitigada")
            if z["dir"] != direccion or fin < v.i0 or not v.dentro(z):
                continue
            x0, x1 = v.xi(z["idx_ob"]), v.x[fin]
            xs += [x0, x1, x1, x0, x0, None]
            ys += [z["bajo"], z["bajo"], z["alto"], z["alto"], z["bajo"], None]
            textos += [f"{etiqueta(n, z)}<br>{detalle(z)}"] * 6
            total += 1
        if xs:
            p(x=xs, y=ys, mode="lines", text=textos, hoverinfo="text",
              line=dict(color=f"rgba({RGB[direccion]},0.8)", width=0.8, dash="dot"))
    return total


def capa_strong_weak(v, p):
    puntos = [q for q in v.m15["puntos"] if q["idx"] >= v.i0][-v.tope(CONFIG_VISOR["STRONG_WEAK_ULTIMOS"]):]
    if puntos:
        nombres = {"strong_low": "Strong L", "strong_high": "Strong H", "weak_high": "Weak H", "weak_low": "Weak L"}
        p(x=[v.x[q["idx"]] for q in puntos], y=[q["precio"] for q in puntos], mode="markers+text",
          text=[nombres[q["tipo"]] for q in puntos],
          textposition=["bottom center" if q["tipo"].endswith("low") else "top center" for q in puntos],
          marker=dict(symbol=["diamond" if q["tipo"].startswith("strong") else "diamond-open" for q in puntos],
                      size=9, color="#ba68c8"), textfont=dict(size=10, color="#ce93d8"))
    return len(puntos)


def _capa_zonas_tf(tf):
    def dibujar(v, p):
        if tf not in v.res:
            return None
        r, rgb = v.res[tf], RGB[tf]
        zonas = [z for z in r["zonas"] if z["estado"] in smc.ESTADOS_CANDIDATOS]
        for z in zonas:
            rotulo = f"{tf} {'EXT' if z['tipo'] == 'Extremo' else 'DEC'} {z['dir'][0]}"
            if not v.dentro(z):
                _flecha(v, p, z, rotulo, f"rgb({rgb})")
                continue
            xa = max(r["index"][z["idx_ob"]].strftime(FMT), v.x_izq)
            p.rect(xa, v.x_der, z["bajo"], z["alto"], fill="toself",
                   fillcolor=f"rgba({rgb},{0.20 if z['estado'] == 'fresca' else 0.09})",
                   texto=f"{rotulo} · {z['estado']}<br>{z['bajo']:.1f}–{z['alto']:.1f}",
                   line=dict(color=f"rgba({rgb},0.8)", width=1))
            p.texto(xa, z["alto"], rotulo, f"rgb({rgb})", "top right", 9)
        return len(zonas)
    return dibujar


def capa_fvg(v, p):
    if "fvg" not in v.elementos:
        return None
    elegidos = v.seleccionar(v.elementos["fvg"])
    for e in elegidos:
        rgb = "79,195,247" if e["dir"] == 1 else "255,171,145"
        p.rect(v.xi(e["idx_ini"]), v.x_der, e["bajo"], e["alto"], fill="toself", fillcolor=f"rgba({rgb},0.16)",
               line=dict(color=f"rgb({rgb})", width=0.8),
               texto=f"FVG {e['estado']} · relleno {e['pct_relleno'] * 100:.0f}%")
        p.texto(v.x_der, e["alto"], f"FVG {'↑' if e['dir'] == 1 else '↓'} {e['estado']}", f"rgb({rgb})", "top left", 9)
    return len(elegidos)


def eq_sin_barrer(elementos, df):
    """Marca cada EQH/EQL como barrido cuando una mecha posterior al segundo pivote supera su nivel."""
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    return [dict(e, sin_barrer=smc._sin_barrer(e["alto"], e["idx2"], "alto" if e["tipo"] == "EQH" else "bajo", h, l))
            for e in elementos]


def capa_eqhl(v, p):
    if "eqhl" not in v.elementos:
        return None
    elegidos = v.seleccionar(eq_sin_barrer(v.elementos["eqhl"], v.df))
    h, l = v.df["high"].to_numpy(float), v.df["low"].to_numpy(float)
    for e in elegidos:
        piv = h if e["tipo"] == "EQH" else l
        p(x=[v.xi(e["idx1"]), v.xi(e["idx2"])], y=[float(piv[e["idx1"]]), float(piv[e["idx2"]])], mode="lines",
          line=dict(color=GRIS, width=1, dash="dot"))                                 # une los dos pivotes
        p.nivel(v.xi(e["idx2"]), v.x_der, e["alto"], e["tipo"], GRIS)                  # nivel más extremo
    return len(elegidos)


def capa_irl_erl(v, p):
    if "irl_erl" not in v.elementos:
        return None
    elegidos = v.seleccionar(v.elementos["irl_erl"])
    for e in elegidos:
        p.nivel(v.xi(e["idx"]), v.x_der, e["alto"], e["clase"], GRIS)
    return len(elegidos)


def capa_albercas(v, p):
    if "albercas" not in v.elementos:
        return None
    elegidos = v.seleccionar(v.elementos["albercas"])
    for e in elegidos:
        color = "#42a5f5" if e["nombre"].startswith("PD") else "#ffa726"
        p.nivel(v.xi(e["idx_desde"]), v.x_der, e["alto"],
                f"{e['nombre']} {e['alto']:.0f} ({'barrido' if e['barrido'] else 'sin barrer'})", color, "solid")
    return len(elegidos)


def capa_inducement(v, p):
    if "inducement" not in v.elementos:
        return None
    elegidos = v.seleccionar(v.elementos["inducement"])
    for e in elegidos:
        x_piv = max(e["t_pivote"].strftime(FMT), v.x_izq)
        p(x=[x_piv, v.x[e["idx_lg"]]], y=[e["alto"], e["alto"]], mode="lines",
          line=dict(color=GRIS, width=0.8, dash="dot"))
        p(x=[v.x[e["idx_lg"]]], y=[e["alto"]], mode="markers+text", text=[f"Inducement {e['clase']}"],
          textposition="top center" if e["tipo"] == "alto" else "bottom center", cliponaxis=False,
          marker=dict(symbol="x", size=8, color=GRIS), textfont=dict(size=9, color=GRIS))
    return len(elegidos)


def capa_smt(v, p):
    if "smt" not in v.elementos:
        return None
    marcadas = {e["id"] for e in v.elementos["smt"]}
    zonas = [(n, z) for n, z in v.vivas if z["id"] in marcadas and v.dentro(z)]
    zonas = zonas[:v.tope(v.max_capa)]
    for n, z in zonas:
        p(x=[v.xi(z["idx_ob"])], y=[z["bajo"]], mode="markers+text", text=[f"SMT · {n}"], textposition="bottom right",
          marker=dict(symbol="star", size=11, color="#ffeb3b"), textfont=dict(size=10, color="#ffeb3b"))
    return len(zonas)


def _capa_futura(clave, color):
    """Indicador aún sin implementar: se dibuja cuando calcular_capas devuelva su clave. Cada elemento puede ser
    una serie por vela ('serie') o una zona / nivel ('bajo', 'alto' y 'idx_ini' o 'idx')."""
    def dibujar(v, p):
        if clave not in v.elementos:
            return None
        crudos = v.elementos[clave]
        series = [e for e in crudos if "serie" in e]
        for e in series:
            p(x=v.x[v.i0:], y=list(e["serie"])[v.i0:], mode="lines", line=dict(color=e.get("color", color), width=1))
        elegidos = v.seleccionar([e for e in crudos if "serie" not in e])
        for e in elegidos:
            xa = v.xi(e.get("idx_ini", e.get("idx", v.i0)))
            if e["alto"] > e["bajo"]:
                p.rect(xa, v.x_der, e["bajo"], e["alto"], line=dict(color=color, width=1, dash="dot"))
            else:
                p.nivel(xa, v.x_der, e["alto"], None, color)
            if e.get("nombre"):
                p.texto(xa, e["alto"], e["nombre"], color, "top right", 9)
        return len(series) + len(elegidos)
    return dibujar


@dataclass(frozen=True)
class Capa:
    nombre: str
    por_defecto: bool
    color: str
    dibujar: object
    clave: str = ""          # clave en smc.calcular_capas (solo las capas opcionales del núcleo)


REGISTRO = (                                                                      # tabla 6.4
    Capa("Zonas vivas M15", True, "#26a69a", capa_zonas_vivas),
    Capa("TR de trabajo + 50%", True, "#ffd54f", capa_tr_trabajo),
    Capa("CDC", True, "#ff9800", capa_cdc),
    Capa("Reglas R1–R4", True, "#eeeeee", capa_reglas),
    Capa("Zonas mitigadas", False, "#80cbc4", capa_mitigadas),
    Capa("TR en formación", False, "#bcaaa4", capa_tr_formacion),
    Capa("Strong / Weak", False, "#ba68c8", capa_strong_weak),
    Capa("Zonas H1", False, "#42a5f5", _capa_zonas_tf("H1")),
    Capa("Zonas H4", False, "#ab47bc", _capa_zonas_tf("H4")),
    Capa("FVG", False, "#4fc3f7", capa_fvg, "fvg"),
    Capa("EQH / EQL", False, GRIS, capa_eqhl, "eqhl"),
    Capa("IRL / ERL", False, "#9e9e9e", capa_irl_erl, "irl_erl"),
    Capa("Albercas", False, "#ffa726", capa_albercas, "albercas"),
    Capa("Inducement", False, "#e0e0e0", capa_inducement, "inducement"),
    Capa("SMT", False, "#ffeb3b", capa_smt, "smt"),
    Capa("EMAs 7 / 50 / 200", False, "#ffee58", _capa_futura("emas", "#ffee58"), "emas"),
    Capa("Trendline de liquidez", False, GRIS, _capa_futura("trendline_liquidez", GRIS), "trendline_liquidez"),
    Capa("Wick POI", False, "#a1887f", _capa_futura("wick_poi", "#a1887f"), "wick_poi"),
    Capa("FVG invertido", False, "#7986cb", _capa_futura("fvg_breaker", "#7986cb"), "fvg_breaker"),
    Capa("Ruptura falsa", False, "#f06292", _capa_futura("modelos_trampa", "#f06292"), "modelos_trampa"),
    Capa("Figuras", False, "#dce775", _capa_futura("figuras", "#dce775"), "figuras"),
)


# =====================================================================
# Figura (solo PNG), datos y página, salida
# =====================================================================
def titulo(simbolo, dfs, res, t_fin, tf="M15"):
    sesgo = lambda t: res[t]["sesgo"].replace("rango", "lateral")
    dias = round(len(dfs["M15"]) * 15 / 60 / 24)
    return (f"{smc.CONFIG['ACTIVOS'][simbolo]['nombre']} {tf} · {dias} días · hasta {t_fin:%Y-%m-%d %H:%M} UTC · "
            f"H1 {sesgo('H1')} · H4 {sesgo('H4')}")


def figura(dfs, res, elementos, texto_titulo, n_velas, max_capa=4, agrupar=0):
    """Gráfico de las últimas n_velas. agrupar > 0 junta pastillas a esa distancia en velas (imagen fija)."""
    v = Vista(dfs, res, elementos, n_velas, max_capa, agrupar)
    df = v.df.iloc[v.i0:]
    fig = go.Figure(go.Candlestick(
        x=v.x[v.i0:], open=df["open"], high=df["high"], low=df["low"], close=df["close"], showlegend=False,
        name="M15", increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    for capa in REGISTRO:
        lapiz = Lapiz()
        cuantos = capa.dibujar(v, lapiz)
        if cuantos is None:                       # indicador sin implementar: la capa no aparece
            continue
        visible = True if capa.por_defecto else "legendonly"
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"{capa.nombre} ({cuantos})",
                                 legendgroup=capa.nombre, showlegend=True, visible=visible,
                                 line=dict(color=capa.color, width=3), hoverinfo="skip"))
        for trazo in lapiz.trazos:
            trazo.update(legendgroup=capa.nombre, showlegend=False, visible=visible)
            fig.add_trace(trazo)
    fig.update_layout(
        title=texto_titulo, template="plotly_dark", height=CONFIG_VISOR["ALTO"], xaxis_rangeslider_visible=False,
        margin=dict(l=55, r=20, t=60, b=95), hovermode="closest",
        legend=dict(orientation="v", x=1.005, y=1, groupclick="togglegroup"),
        xaxis=dict(range=[v.x_izq, v.x_der]), yaxis=dict(range=[v.y0, v.y1]))
    fig.add_annotation(xref="paper", yref="paper", x=0, y=0, yshift=-45, xanchor="left", yanchor="top",
                       showarrow=False, align="left", text=LEYENDA_REGLAS, font=dict(size=11, color="#e0e0e0"))
    return fig


# =====================================================================
# Capas para Lightweight Charts: primitivas neutras (JSON) en lugar de trazos Plotly.
# Todas las coordenadas horizontales son índices de vela M15 (0 = la primera, n-1 = la última); i1 = None
# significa «hasta el borde derecho». La numeración # es la fila de la hoja «Comparativa de indicadores SMC».
# =====================================================================
# Ancho mínimo de vela (px) para dibujar cada elemento; por debajo se oculta y el panel avisa «(acerca el zoom)»
MIN_SP = {"pivotes4": 0, "pivotes2": 1.2, "estructura": 1.2, "textos": 1.5, "fvg_texto": 6}
ESCALA_TF = {"M15": 1.0, "H1": 1.2, "H4": 1.5}                    # tamaño de marcadores y textos por temporalidad
TFS_VISOR = ("M15", "H1", "H4")
POR_DEFECTO_HTF = {"12", "13", "14b", "21", "35f"}     # capas encendidas al abrir, igual en M15, H1 y H4 (nombre histórico)
RULE_NOMBRE = {"R1": "barrió liquidez", "R2": "rompió con cuerpo", "R3": "retroceso interno", "R4": "sin mitigar"}
GRUPOS = ("Base", "Zonas", "Vida", "Contexto", "Liquidez", "Fase 3")


class Primitivas:
    """Acumula las primitivas de UNA capa (rect, linea, texto, marcador, serie). Solo datos: el dibujo es del JS."""

    def __init__(self, num, escala=1.0):
        self.num = num
        self.escala = escala          # tamaño de marcadores y textos según la temporalidad
        self.items = []
        self.resumen = None           # texto corto junto al nombre de la capa en el panel (#23)
        self.panel = None             # solo #21: {"serie": RSI, "items": primitivas del panel inferior}

    def tip(self, texto):
        return f"#{self.num} · {texto}"

    def rect(self, i0, i1, bajo, alto, relleno=None, linea=None, ancho=1.0, dash=None, tip=None, flecha=None,
             patron=None, min_w=0, oculta_con=None, min_h=0):
        """patron: color rgba de las rayas diagonales a 45° (relleno de canvas con createPattern); min_w: ancho mínimo
        en px de la caja; oculta_con: lista de capas que, encendidas TODAS a la vez, ocultan este elemento."""
        self.items.append({"k": "r", "i0": int(i0), "i1": None if i1 is None else int(i1), "y0": float(bajo),
                           "y1": float(alto), "relleno": relleno, "linea": linea, "w": ancho, "dash": dash,
                           "tip": tip, "flecha": flecha, "patron": patron, "min_w": min_w, "oculta_con": oculta_con, "min_h": min_h})

    def centro(self, i0, i1, y, txt, color, tam=18, min_ancho=20):
        """Símbolo grande centrado en el recuadro [i0, i1] (i1 None = borde derecho) a la altura y; el JS lo centra
        sobre la parte visible del recuadro y lo oculta si este mide menos de min_ancho px."""
        self.items.append({"k": "c", "i0": int(i0), "i1": None if i1 is None else int(i1), "y": float(y), "txt": txt,
                           "color": color, "tam": tam, "min_ancho": min_ancho})

    def linea(self, i0, i1, y0, y1=None, color="#bdbdbd", ancho=1.0, dash=None, tip=None):
        self.items.append({"k": "l", "i0": int(i0), "i1": None if i1 is None else int(i1), "y0": float(y0),
                           "y1": float(y0 if y1 is None else y1), "color": color, "w": ancho, "dash": dash,
                           "tip": tip})

    def texto(self, i, y, txt, color, pos="tr", tam=11, min_sp=0, txt_sin=None, sw=None, anclar=False, dy=0,
              choque=0, orden=0):
        """pos: t/b centrado encima/debajo · tr/tl/br/bl: a la derecha/izquierda del punto, encima/debajo · r/l."""
        self.items.append({"k": "t", "i": None if i is None else int(i), "y": float(y), "txt": txt, "color": color,
                           "pos": pos, "tam": round(tam * self.escala, 1), "min_sp": min_sp, "txt_sin": txt_sin, "sw": sw, "anclar": anclar, "dy": dy,
                           "choque": choque, "orden": orden})

    def marcador(self, i, y, forma, color, tam=7, txt=None, pos="t", tip=None, min_sp=0, dy=0, borde=None, dx=0):
        self.items.append({"k": "m", "i": int(i), "y": float(y), "forma": forma, "color": color, "tam": round(tam * self.escala, 1),
                           "txt": txt, "pos": pos, "tip": tip, "min_sp": min_sp, "dy": dy, "dx": dx, "borde": borde})

    def serie(self, i0, ys, color, ancho=1.0):
        self.items.append({"k": "s", "i0": int(i0), "ys": [None if y is None else float(y) for y in ys],
                           "color": color, "w": ancho})

    def nivel(self, i0, i1, y, rotulo, color, dash=(2, 3), ancho=1.0, tip=None):
        self.linea(i0, i1, y, color=color, ancho=ancho, dash=list(dash) if dash else None, tip=tip)
        if rotulo:
            self.texto(i1, y, rotulo, color, "tl", 9)


def _i_de(v, ts):
    """Índice de vela M15 de un instante (lo anterior a los datos cae en la primera)."""
    return int(max(0, v.df.index.searchsorted(ts)))


def _flecha_txt(v, z, rotulo):
    borde = z["bajo"] if z["bajo"] > v.precio else z["alto"]
    return f"{rotulo} {z['bajo']:.0f}–{z['alto']:.0f} ({(borde - v.precio) / v.precio * 100:+.1f}%)"


def _capa_ob(tipo):
    def dibujar(v, p):
        zonas = [(n, z) for n, z in v.vivas if z["tipo"] == tipo]
        en_14b = {id(par[1]) for par in pares_ob_fvg(v)}      # los OB que #14b ya dibuja (OB + FVG en amarillo)
        for n, z in zonas:
            rgb = RGB[z["dir"]]
            antes = len(p.items)
            p.rect(z["idx_ob"], None, z["bajo"], z["alto"],
                   relleno=f"rgba({rgb},{0.38 if z['estado'] == 'fresca' else 0.12})",
                   linea=f"rgba({rgb},0.95)", ancho=1.5, dash=None if tipo == "Extremo" else [2, 3],
                   tip=p.tip(f"{etiqueta(n, z)}<br>{detalle(z)}"), flecha=_flecha_txt(v, z, str(n)))
            # la etiqueta del gráfico solo lleva «N · EXT» / «N · DEC»; el resto vive en el tooltip y en las capas
            # #20 (X/4), #21 (DIV) y #21b (RSI)
            p.texto(z["idx_ob"], z["alto"], f"{n} · {'EXT' if tipo == 'Extremo' else 'DEC'}", "#ffffff", "tr", 11,
                    anclar=True)
            if id(z) in en_14b:           # con #14b encendida no se pinta dos veces (flecha y etiqueta incluidas)
                for it in p.items[antes:]:
                    it["oculta_con"] = ["14b"]
        return len(zonas)
    return dibujar


def _extremo_div(v, z):
    """(precio en el extremo previo, precio en el extremo actual) de una divergencia del núcleo (`div_ref`)."""
    ref = z["div_ref"]
    serie = v.df["low" if z["signo"] == 1 else "high"].to_numpy(float)
    return float(serie[ref["idx_previo"]]), float(serie[ref["idx"]])


def capa_rsi_divergencia(v, p):
    """#21: RSI de 14 sobre el cierre de la temporalidad en un panel inferior (lo despliega el JS al encender la
    capa) y, por cada zona con `div_rsi` del núcleo, una línea entre los dos extremos que se compararon (`div_ref`)
    en el precio y en el RSI. El núcleo solo calcula la divergencia por zona, no sobre todos los pivotes."""
    q = Primitivas(p.num, p.escala)
    for lo, hi, color in ((70, 100, "rgba(239,83,80,0.10)"), (0, 30, "rgba(38,166,154,0.10)")):
        q.rect(0, None, lo, hi, relleno=color)
    zonas = [z for z in v.m15["zonas"] if z["div_rsi"]]
    for z in zonas:
        ref = z["div_ref"]
        i0, i1 = ref["idx_previo"], ref["idx"]
        color = "#26a69a" if z["signo"] == 1 else "#ef5350"
        y0, y1 = _extremo_div(v, z)
        sentido = "alcista (compra)" if z["signo"] == 1 else "bajista (venta)"
        texto = (f"divergencia {sentido} · zona {z['id']} ({z['tipo']}): el precio marcó "
                 f"{'un mínimo más bajo' if z['signo'] == 1 else 'un máximo más alto'} ({y0:.1f} → {y1:.1f}) "
                 f"y el RSI no ({v.rsi[i0]:.0f} → {v.rsi[i1]:.0f})")
        p.linea(i0, i1, y0, y1, color=color, ancho=1.6, tip=p.tip(texto))
        p.texto(i1, y1, "DIV", color, "t" if z["signo"] == -1 else "b", 10, min_sp=MIN_SP["textos"])
        q.linea(i0, i1, float(v.rsi[i0]), float(v.rsi[i1]), color=color, ancho=1.6)
        q.texto(i1, float(v.rsi[i1]), "DIV", color, "t" if z["signo"] == -1 else "b", 10, min_sp=MIN_SP["textos"])
    p.panel = {"serie": [[int(t.timestamp()), None if np.isnan(x) else round(float(x), 2)]
                         for t, x in zip(v.df.index, v.rsi)], "items": q.items}
    return len(zonas)


def capa_pivotes(n_ventana):
    def dibujar(v, p):
        lista = v.m15["pivotes"] if n_ventana == 4 else v.m15["irls"]
        for q in lista:
            alto = q["tipo"] == "alto"
            p.marcador(q["idx"], q["precio"], "tri_abajo" if alto else "tri_arriba", "#b0bec5" if n_ventana == 4 else "#78909c",
                       5 if n_ventana == 4 else 3, tip=p.tip(f"pivote {'alto' if alto else 'bajo'} n={n_ventana} · "
                                                              f"{q['precio']:.1f}"), min_sp=MIN_SP["pivotes4"] if n_ventana == 4 else MIN_SP["pivotes2"], dy=-6 if alto else 6)
        return len(lista)
    return dibujar


def capa_estructura(v, p):
    etiquetados = [q for q in v.m15["pivotes"] if q["etiqueta"]]
    for q in etiquetados:
        alto = q["tipo"] == "alto"
        # el rótulo queda más allá del marcador de pivote (#2), que va a ±6 px de la punta
        desplazo = round((6 + 5 * p.escala + 2), 1)
        p.texto(q["idx"], q["precio"], q["etiqueta"], "#cfd8dc", "t" if alto else "b", 10, min_sp=MIN_SP["estructura"],
                dy=-desplazo if alto else desplazo)
    return len(etiquetados)


NOMBRE_PUNTO = {"strong_low": "Strong L", "strong_high": "Strong H", "weak_high": "Weak H", "weak_low": "Weak L"}


def fines_puntos(puntos, cierres):
    """Vela donde termina cada Strong/Weak (None = vigente, llega al borde derecho).
    Strong: termina en la primera de (a) lo reemplaza un strong nuevo del mismo tipo (BOS/CDC: `conocido_en`
    posterior) y (b) una vela cierra más allá de él (bajo un strong low, sobre un strong high), contando desde la
    vela en que el núcleo lo registra. Weak (el extremo en vivo del tramo): un solo registro por tramo, con su
    valor final; termina en la vela del cambio de sentido que cierra el tramo (`idx_fin`) y solo el del tramo
    vigente llega al borde. Solo usa lo que el núcleo ya registra: no hay reglas nuevas."""
    fines = []
    for k, q in enumerate(puntos):
        if q["tipo"].startswith("weak"):
            fin = q.get("idx_fin")
            fines.append((fin, "tramo") if fin is not None else (None, "vigente"))
            continue
        t0 = q["conocido_en"]
        reemplazo = next((o["conocido_en"] for o in puntos[k + 1:]
                          if o["tipo"] == q["tipo"] and o["conocido_en"] > t0), None)
        signo = 1 if q["tipo"].endswith("high") else -1
        cierre = next((j for j in range(t0, len(cierres)) if signo * (cierres[j] - q["precio"]) > 0), None)
        candidatos = [x for x in (reemplazo, cierre) if x is not None]
        fines.append((min(candidatos), "reemplazado" if min(candidatos) == reemplazo else "cierre") if candidatos
                     else (None, "vigente"))
    return fines


def capa_strong_weak_lw(v, p):
    """#5: los últimos N puntos (--max-capa; 0 = todos), cada uno desde su vela de origen hasta donde termina.
    La etiqueta va pegada al extremo derecho de su línea; el JS descarta la más antigua si chocan (< 12 px)."""
    puntos = v.m15["puntos"]
    fines = fines_puntos(puntos, v.df["close"].to_numpy(float))
    ultimos = range(len(puntos)) if v.max_capa == 0 else range(max(0, len(puntos) - v.max_capa), len(puntos))
    for k in ultimos:
        q, (fin, motivo) = puntos[k], fines[k]
        fuerte = q["tipo"].startswith("strong")
        quedo = {"vigente": "vigente (llega al borde derecho)", "reemplazado": "reemplazado por un punto nuevo",
                 "cierre": "una vela cerró más allá",
                "tramo": "el tramo terminó (cambio de sentido)"}[motivo]
        p.linea(q["idx"], fin, q["precio"], color="#ba68c8", ancho=1.2 if fuerte else 1, dash=None if fuerte else [4, 3],
                tip=p.tip(f"{NOMBRE_PUNTO[q['tipo']]} · {q['precio']:.1f} · {quedo}"))
        p.texto(fin, q["precio"], NOMBRE_PUNTO[q["tipo"]], "#ce93d8", "tl", 10, choque=12, orden=k)
    return len(ultimos)


def _capa_evento(tipo, color, rotulo):
    def dibujar(v, p):
        eventos = [e for e in v.m15["eventos"] if e["tipo"] == tipo]
        if v.tope_estructura:
            eventos = eventos[-v.tope_estructura:]
        for e in eventos:
            sentido = "alcista" if e.get("dir") == 1 else "bajista"
            p.linea(e["idx_nivel"], e["idx"], e["nivel"], color=color, ancho=1.5 if tipo == "CDC" else 1,
                    dash=[6, 3, 1, 3] if tipo == "CDC" else [3, 3],
                    tip=p.tip(f"{rotulo}{' ' + sentido if 'dir' in e else ''} · nivel {e['nivel']:.1f}"))
            p.texto(e["idx"], e["nivel"], rotulo, color, "tl", 10, min_sp=0 if tipo == "CDC" else MIN_SP["textos"])
        return len(eventos)
    return dibujar


def capa_lg(v, p):
    h, l = v.df["high"].to_numpy(float), v.df["low"].to_numpy(float)
    eventos = [e for e in v.m15["eventos"] if e["tipo"] == "LG"]
    if v.tope_estructura:
        eventos = eventos[-v.tope_estructura:]
    for e in eventos:
        alto = e["lado"] == "alto"
        p.linea(e["idx_nivel"], e["idx"], e["nivel"], color="#e0e0e0", ancho=1, dash=[2, 3],
                tip=p.tip(f"barrido de liquidez {'alta' if alto else 'baja'}{' (EQ)' if e.get('eq') else ''} · "
                          f"nivel {e['nivel']:.1f}"))
        p.marcador(e["idx"], float(h[e["idx"]] if alto else l[e["idx"]]), "circulo", "#e0e0e0", 4,
                   tip=p.tip(f"LG: la mecha cruzó {e['nivel']:.1f} y cerró dentro"), min_sp=MIN_SP["textos"])
    return len(eventos)


def _caja_tr_lw(v, p, tr, color, ancho, dash, medio):
    cerrado = tr["idx_fin"] is not None
    opacidad = 0.28 if cerrado else 0.8
    sentido = "alcista" if tr["dir"] == 1 else "bajista"
    fin = tr["idx_fin"] if cerrado else None
    col = f"rgba({color},{opacidad})"
    p.rect(tr["idx_ancla"], fin, tr["bajo"], tr["alto"], linea=col, ancho=ancho, dash=dash,
           tip=p.tip(f"TR {sentido} {'cerrado' if cerrado else 'vigente'}<br>{tr['bajo']:.1f}–{tr['alto']:.1f}"))
    if medio:
        p.linea(tr["idx_ancla"], fin, (tr["alto"] + tr["bajo"]) / 2, color=col, dash=[5, 4],
                tip=p.tip(f"50 % del TR · {(tr['alto'] + tr['bajo']) / 2:.1f}"))
    return fin, sentido


def capa_tr_trabajo_lw(v, p):
    """#9: TR de trabajo + 50 %, el TR en formación (línea fina, «en formación») y el tinte muy suave de las dos
    mitades del TR de trabajo vigente (verde-azulado bajo el 50 %, rojo sobre él; va detrás de las velas)."""
    cerrados = [t for t in v.m15["trs"] if t["estado"] == "establecido"]
    for t in cerrados:
        _caja_tr_lw(v, p, t, "255,213,79", 1, None, True)
    tr = v.m15["tr_trabajo"]
    if tr is not None:
        medio = (tr["alto"] + tr["bajo"]) / 2
        p.rect(tr["idx_ancla"], None, tr["bajo"], medio, relleno="rgba(38,166,154,0.05)",
               tip=p.tip(f"Descuento (bajo el 50 %) · {tr['bajo']:.1f}–{medio:.1f}"))
        p.rect(tr["idx_ancla"], None, medio, tr["alto"], relleno="rgba(239,83,80,0.05)",
               tip=p.tip(f"Premium (sobre el 50 %) · {medio:.1f}–{tr['alto']:.1f}"))
        fin, sentido = _caja_tr_lw(v, p, tr, "255,213,79", 1.5, None, True)
        p.texto(fin, medio, f"TR de trabajo {sentido} · 50%", "#ffd54f", "tl", 11)
    sin_establecer = [t for t in v.m15["trs"] if t["estado"] != "establecido"]
    for t in sin_establecer:
        _caja_tr_lw(v, p, t, "188,170,164", 0.8, [2, 3], False)
    formacion = v.m15["tr_formacion"]
    if formacion is not None:
        fin, sentido = _caja_tr_lw(v, p, formacion, "188,170,164", 0.8, [2, 3], False)
        p.texto(fin, formacion["bajo"], f"TR {sentido} en formación", "#bcaaa4", "bl", 9)
    return len(cerrados) + (tr is not None) + len(sin_establecer) + (formacion is not None)


OPACIDAD_FVG = {"fresca": 0.22, "parcial": 0.13, "rellena": 0.06}


def fin_fvg(e, h, l):
    """Vela donde el precio rellenó todo el hueco (None si aún no): bajo el borde inferior de un FVG alcista o sobre
    el superior de uno bajista, a partir de la vela siguiente a la que lo cierra."""
    j0 = e["idx"] + 1
    if j0 >= len(h):
        return None
    cond = (l[j0:] <= e["bajo"]) if e["dir"] == 1 else (h[j0:] >= e["alto"])
    return int(j0 + np.argmax(cond)) if cond.any() else None


def separacion_ob_fvg(z, fvg=None):
    """Separación en precio (puntos) entre un OB y su FVG ligado: compra: fvg.bajo − ob.alto; venta: ob.bajo −
    fvg.alto. Si se solapan es 0 o negativa."""
    fvg = fvg or z["fvg"]
    return float(fvg["bajo"] - z["alto"]) if z["signo"] == 1 else float(z["bajo"] - fvg["alto"])


def pares_ob_fvg(v):
    """Pares (n, zona, FVG, separación en puntos, separación en ATR, ¿OB vivo?) que #14b dibuja: OB vivos y
    terminados con FVG ligado por el núcleo (z["fvg"], ≤ 5 velas) cuya separación en precio es <=
    CONFIG_VISOR["OB_FVG_SEPARACION_ATR"] ATR de la zona. Los demás siguen en #12/#13."""
    huecos = {e["idx"]: e for e in v.elementos.get("fvg", [])}
    out = []
    for n, z in v.vivas + v.terminadas:
        e = huecos.get(z["fvg"]["idx"]) if z["fvg"] is not None else None
        if e is None:
            continue
        pts = separacion_ob_fvg(z)
        atr = pts / z["atr"] if z["atr"] > 0 else 0.0
        if atr > CONFIG_VISOR["OB_FVG_SEPARACION_ATR"]:
            continue
        out.append((n, z, e, pts, atr, any(z is w for _, w in v.vivas)))
    return out


def _fvg_ligados(v):
    """{idx de la vela que completa el FVG: zona} de los pares que dibuja #14b (con el filtro de separación)."""
    return {e["idx"]: z for _, z, e, *_ in pares_ob_fvg(v)}


NOTAS_CAPA = {"14": "azul = alcista, naranja = bajista; más fuerte = fresco, más tenue = parcial; "
                    "borde claro = ligado a un OB"}
AMARILLO = "255,214,0"                   # #ffd600: OB + FVG ligado (#14b)
TRAZO_FVG_14B = {"fresca": 0.95, "parcial": 0.65, "rellena": 0.40}


def _dibujados_por_14b(v):
    """{idx del FVG: ¿depende de #23?} de los FVG que #14b dibuja: los de un OB vivo siempre; los de un OB terminado
    solo con #23 encendida."""
    salida = {}
    for _, z, e, _, _, viva in pares_ob_fvg(v):
        if viva:
            salida[e["idx"]] = False
        else:
            salida.setdefault(e["idx"], True)
    return salida


def capa_fvg_lw(v, p):
    """#14: FVG vigentes (fresca o parcial; nunca los rellenos), sin tope, de la vela t-2 al borde derecho. Azul
    alcista, naranja bajista; opacidad según estado; el borde es más claro si el FVG está ligado a un OB. Los que
    #14b ya dibuja se omiten mientras #14b (y #23, si su OB está terminado) estén encendidas."""
    if "fvg" not in v.elementos:
        return None
    ligados = _fvg_ligados(v)
    en_14b = _dibujados_por_14b(v)
    vigentes = [e for e in v.elementos["fvg"] if e["estado"] != "rellena"]
    for e in vigentes:
        rgb = "79,195,247" if e["dir"] == 1 else "255,171,145"
        z = ligados.get(e["idx"])
        oculta = None if e["idx"] not in en_14b else (["14b", "23"] if en_14b[e["idx"]] else ["14b"])
        p.rect(e["idx_ini"], None, e["bajo"], e["alto"], relleno=f"rgba({rgb},{OPACIDAD_FVG[e['estado']]})",
               linea=f"rgba({rgb},{0.95 if z else 0.45})", ancho=1.4 if z else 0.6, oculta_con=oculta,
               tip=p.tip(f"FVG {'alcista' if e['dir'] == 1 else 'bajista'} {e['estado']} · relleno "
                         f"{e['pct_relleno'] * 100:.0f}% · {e['bajo']:.1f}–{e['alto']:.1f}"
                         + (" · ligado a un OB" if z else "")))
        p.texto(None, e["alto"], f"FVG {'↑' if e['dir'] == 1 else '↓'} {e['estado']}", f"rgb({rgb})", "tl", 9,
                min_sp=MIN_SP["fvg_texto"])
    return len(vigentes)


def capa_ob_fvg_lw(v, p):
    """#14b: solo los OB con un FVG ligado Y pegado a ellos (separación <= OB_FVG_SEPARACION_ATR ATR de la zona),
    juntos y en amarillo (#ffd600). OB: contorno sólido (punteado si está terminado), relleno suave y altura mínima
    visible de ~4 px (solo visual; el tooltip da el rango real); FVG: contorno y relleno rayado a 45° con trazo según
    estado; si ya está relleno su caja termina en la vela de relleno con un ancho mínimo de ~10 px. Etiqueta a la
    izquierda del OB «N · EXT + FVG» / «N · DEC + FVG». Los OB vivos siempre; los terminados solo con #23 (`si`)."""
    if "fvg" not in v.elementos:
        return None
    h, l = v.df["high"].to_numpy(float), v.df["low"].to_numpy(float)
    pares = pares_ob_fvg(v)
    for n, z, e, pts, atr, viva in pares:
        fin_ob = None if viva else next(i for i, st in z["historial"] if st == z["estado"])
        trazo = TRAZO_FVG_14B[e["estado"]]
        antes = len(p.items)
        tipo = "EXT" if z["tipo"] == "Extremo" else "DEC"
        sep = f"separación OB–FVG: {pts:.1f} pts ({atr:.2f} ATR)"
        p.rect(z["idx_ob"], fin_ob, z["bajo"], z["alto"], relleno=f"rgba({AMARILLO},0.14)",
               linea=f"rgba({AMARILLO},0.95)", ancho=1.4, dash=None if viva else [2, 3], min_h=4,
               flecha=_flecha_txt(v, z, str(n)) if viva else None,
               tip=p.tip(f"{n} · {tipo} + FVG ligado<br>{detalle(z)}<br>{sep}"))
        p.rect(e["idx_ini"], fin_fvg(e, h, l), e["bajo"], e["alto"], linea=f"rgba({AMARILLO},{trazo})", ancho=1.2,
               patron=f"rgba({AMARILLO},{trazo})", min_w=10,
               tip=p.tip(f"FVG ligado al OB {n} · {e['estado']} · {e['bajo']:.1f}–{e['alto']:.1f}<br>{sep}"))
        p.texto(z["idx_ob"], (z["bajo"] + z["alto"]) / 2, f"{n} · {tipo} + FVG", f"rgb({AMARILLO})", "l", 11,
                anclar=True)
        if not viva:                      # los elementos de un OB terminado dependen de #23
            for it in p.items[antes:]:
                it["si"] = "23"
    return len(pares)


def resultado_ob(z, alto_v, bajo_v, k=None):
    """Resultado de una zona con primer toque, independiente de su estado en el núcleo. Desde la vela del primer
    toque (inclusive), la primera condición que ocurra manda; si una vela cumple las dos, ROTO.
    Compra: low < bajo → roto; high >= alto + k·ATR de la zona → respetado. Venta: espejo (high > alto → roto;
    low <= bajo − k·ATR → respetado). Devuelve (veredicto, vela de resolución): "respetado" | "roto" |
    "sin resolver" (idx None) | None si la zona nunca fue tocada."""
    t0 = z["primer_toque"]
    if t0 is None:
        return None, None
    k = CONFIG_VISOR["RESPETO_ATR"] if k is None else k
    umbral = k * z["atr"]
    for t in range(t0, len(alto_v)):
        if z["signo"] == 1:
            roto, respeta = bajo_v[t] < z["bajo"], alto_v[t] >= z["alto"] + umbral
        else:
            roto, respeta = alto_v[t] > z["alto"], bajo_v[t] <= z["bajo"] - umbral
        if roto:
            return "roto", t
        if respeta:
            return "respetado", t
    return "sin resolver", None


def capa_resultado_lw(v, p):
    """#23 · Resultado del OB (Extremo y Decisional, toda la ventana), según `resultado_ob`: respetado ✓ (verde-
    azulado), roto ✗ (rojo), «entró, sin resolver» (gris, sin símbolo). Se dibuja del nacimiento a la vela de
    resolución (sin resolver: hasta el borde derecho). Las frescas (sin toque) no se clasifican. El ✓/✗ va al
    centro del recuadro; el resumen del contador va al panel."""
    numero = {id(z): n for n, z in v.vivas + v.terminadas}
    h, l = v.df["high"].to_numpy(float), v.df["low"].to_numpy(float)
    ultima = len(v.df) - 1
    cuenta = {"respetado": 0, "roto": 0, "sin resolver": 0}
    for z in v.m15["zonas"]:
        veredicto, fin = resultado_ob(z, h, l)
        if veredicto is None or z["estado"] == "en_formacion":
            continue
        cuenta[veredicto] += 1
        n = numero.get(id(z), "–")
        rgb, color = {"respetado": ("38,166,154", "#26a69a"), "roto": ("239,83,80", "#ef5350"),
                      "sin resolver": ("158,158,158", "#9e9e9e")}[veredicto]
        est = z["estado"]
        nucleo = f"núcleo: {est}"
        if est in ("mitigada", "invalidada", "vencida"):
            ie = next(i for i, e in z["historial"] if e == est)
            nucleo += f" por cierre en vela {ie}" if est == "invalidada" else f" en vela {ie}"
        texto = {"respetado": "respetado ✓", "roto": "roto ✗", "sin resolver": "entró, sin resolver"}[veredicto]
        tip = (f"{z['tipo']} {z['dir']} {z['bajo']:.1f}–{z['alto']:.1f} · {texto}"
               f"<br>primer toque: vela {z['primer_toque']} ({v.hora(z['primer_toque'])})"
               f"<br>resolución: {'—' if fin is None else f'vela {fin} ({v.hora(fin)})'}"
               f"<br>edad: {(ultima if fin is None else fin) - z['idx_ob']} velas<br>{nucleo}")
        p.rect(z["idx_ob"], fin, z["bajo"], z["alto"], linea=f"rgba({rgb},0.85)", ancho=0.9, dash=[2, 3],
               tip=p.tip(tip))
        if veredicto != "sin resolver":
            p.centro(z["idx_ob"], fin, (z["bajo"] + z["alto"]) / 2, "✓" if veredicto == "respetado" else "✗", color)
    total = sum(cuenta.values())
    pct = 100 * cuenta["respetado"] / total if total else 0
    p.resumen = (f"respetados {cuenta['respetado']} · rotos {cuenta['roto']} · sin resolver {cuenta['sin resolver']} "
                 f"({pct:.0f} % respetados)")
    return total


def _capa_zonas_tf_lw(tf):
    def dibujar(v, p):
        if tf not in v.res:
            return None
        r, rgb = v.res[tf], RGB[tf]
        zonas = [z for z in r["zonas"] if z["estado"] in smc.ESTADOS_CANDIDATOS]
        for z in zonas:
            rotulo = f"{tf} {'EXT' if z['tipo'] == 'Extremo' else 'DEC'} {z['dir'][0]}"
            i0 = _i_de(v, r["index"][z["idx_ob"]])
            p.rect(i0, None, z["bajo"], z["alto"], relleno=f"rgba({rgb},{0.20 if z['estado'] == 'fresca' else 0.09})",
                   linea=f"rgba({rgb},0.8)", ancho=1, tip=p.tip(f"{rotulo} · {z['estado']}<br>{detalle(z)}"),
                   flecha=_flecha_txt(v, z, rotulo))
            p.texto(i0, z["alto"], rotulo, f"rgb({rgb})", "tr", 9, anclar=True)
        return len(zonas)
    return dibujar


def _corte(v, tipo, nivel, desde):
    """Primera vela >= desde cuya mecha supera el nivel (tipo "alto": high > nivel; "bajo": low < nivel), o None."""
    serie = v.df["high" if tipo == "alto" else "low"].to_numpy(float)[desde:]
    hit = (serie > nivel) if tipo == "alto" else (serie < nivel)
    return int(desde + np.argmax(hit)) if hit.any() else None


def capa_eqhl_lw(v, p):
    """#28 EQH/EQL: sin tope; cada línea va del primer pivote al borde derecho aunque ya la hayan barrido (las
    barridas, más tenues y con la marca «barrido»)."""
    if "eqhl" not in v.elementos:
        return None
    todas = eq_sin_barrer(v.elementos["eqhl"], v.df)
    for e in todas:
        barrido = not e["sin_barrer"]
        color = "rgba(158,158,158,0.4)" if barrido else GRIS
        rotulo = f"{e['tipo']}{' barrido' if barrido else ''}"
        p.nivel(e["idx1"], None, e["alto"], rotulo, color,
                tip=p.tip(f"{e['tipo']} · dos pivotes a la misma altura · {e['alto']:.1f} · "
                          f"{'barrido' if barrido else 'sin barrer'}"))
    return len(todas)


def capa_irl_erl_lw(v, p):
    """#29 IRL/ERL: sin tope; cada línea nace en la punta de su pivote y termina en la vela donde una mecha la corta
    (si no la cortó, llega al borde derecho)."""
    if "irl_erl" not in v.elementos:
        return None
    for e in v.elementos["irl_erl"]:
        fin = _corte(v, e["tipo"], e["alto"], e["idx"] + 1)
        p.nivel(e["idx"], fin, e["alto"], e["clase"] if fin is None else None, GRIS,
                tip=p.tip(f"{e['clase']} · {e['alto']:.1f} · "
                          f"{'sin barrer' if fin is None else f'cortada en la vela {fin}'}"))
    return len(v.elementos["irl_erl"])


def capa_albercas_lw(v, p):
    """#30 Albercas: PDH/PDL (azul) y PWH/PWL (naranja); cada línea nace al inicio del periodo y termina en la vela
    donde el precio la corta (si no, llega al borde derecho), con la marca barrido / sin barrer."""
    if "albercas" not in v.elementos:
        return None
    for e in v.elementos["albercas"]:
        color = "#42a5f5" if e["nombre"].startswith("PD") else "#ffa726"
        fin = _corte(v, e["tipo"], e["alto"], e["idx_desde"])
        estado = "barrido" if e["barrido"] else "sin barrer"
        p.nivel(e["idx_desde"], fin, e["alto"], f"{e['nombre']} {e['alto']:.0f} ({estado})", color, dash=None,
                tip=p.tip(f"{e['nombre']} · {e['alto']:.1f} · {estado}"
                          + ("" if fin is None else f" · cortada en la vela {fin}")))
    return len(v.elementos["albercas"])


def capa_inducement_lw(v, p):
    if "inducement" not in v.elementos:
        return None
    elegidos = v.seleccionar(v.elementos["inducement"])
    for e in elegidos:
        i_piv = _i_de(v, e["t_pivote"])
        p.linea(i_piv, e["idx_lg"], e["alto"], color=GRIS, ancho=0.8, dash=[2, 3],
                tip=p.tip(f"Inducement {e['clase']} · {e['alto']:.1f}"))
        p.marcador(e["idx_lg"], e["alto"], "x", GRIS, 6, f"Inducement {e['clase']}", "t" if e["tipo"] == "alto" else "b",
                   p.tip(f"Inducement {e['clase']} · LG de un pivote IRL (n=2)"))
    return len(elegidos)


def capa_smt_lw(v, p):
    if "smt" not in v.elementos:
        return None
    marcadas = {e["id"] for e in v.elementos["smt"]}
    zonas = [(n, z) for n, z in v.vivas if z["id"] in marcadas and v.dentro(z)][:v.tope(v.max_capa)]
    for n, z in zonas:
        p.marcador(z["idx_ob"], z["bajo"], "estrella", "#ffeb3b", 9, f"SMT · {n}", "br",
                   p.tip(f"SMT · zona {n} contra el sesgo H1, dentro de un POI H1 opuesto"))
    return len(zonas)


COLOR_EMA = {7: "#ffee58", 50: "#42a5f5", 200: "#ef5350"}


def capa_emas_lw(v, p):
    """#35f: EMAs 7 (amarilla) / 50 (azul) / 200 (roja) sobre el cierre de la temporalidad; círculo del color de la
    EMA al acercarse o tocarla (primera vez tras estar lejos) y rombo en cruces (lleno) o por cruzarse (hueco)."""
    if "emas" not in v.f3:
        return None
    marcas = 0
    for e in v.f3["emas"]:
        if e["clase"] == "serie":
            p.serie(0, e["serie"], COLOR_EMA.get(e["periodo"], "#fff59d"), 1.2)
        elif e["clase"] == "toque":
            if e["ema"] == 7:                  # la EMA 7 no lleva círculos
                continue
            p.marcador(e["idx"], e["precio"], "circulo", COLOR_EMA[e["ema"]], 5, min_sp=MIN_SP["estructura"],
                       tip=p.tip(f"El cierre toca la EMA {e['ema']} · {e['precio']:.1f}"))
            marcas += 1
        else:
            a, b = e["par"]
            p.marcador(e["idx"], e["precio"], "diamante" if e["lleno"] else "diamante_v", "#fafafa", 5, min_sp=MIN_SP["estructura"],
                       tip=p.tip(f"EMA {a} × {b} · {'cruzaron' if e['lleno'] else 'por cruzarse'} · {e['precio']:.1f}"))
            marcas += 1
    return marcas + sum(1 for e in v.f3["emas"] if e["clase"] == "serie")


def capa_wick_poi_lw(v, p):
    """#35b: mecha de un pivote mayor como zona (punta de la mecha → borde del cuerpo), con los estados de un OB.
    Solo las vivas (fresca/tocada), del pivote al borde derecho; borde fino y etiqueta «WICK»."""
    if "wick_poi" not in v.f3:
        return None
    vivas = [e for e in v.f3["wick_poi"] if e["estado"] in ("fresca", "tocada")]
    for e in vivas:
        rgb = RGB["COMPRA" if e["dir"] == 1 else "VENTA"]
        p.rect(e["idx"], None, e["bajo"], e["alto"],
               relleno=f"rgba({rgb},{0.30 if e['estado'] == 'fresca' else 0.12})", linea=f"rgba({rgb},0.9)", ancho=0.8,
               tip=p.tip(f"Wick POI {'compra' if e['dir'] == 1 else 'venta'} · {e['estado']} · "
                         f"{e['bajo']:.1f}–{e['alto']:.1f}"))
        p.texto(e["idx"], e["alto"], "WICK", f"rgb({rgb})", "tr", 9, anclar=True)
    return len(vivas)


def capa_fvg_invertido_lw(v, p):
    """#35c: FVG que una vela cerró más allá de su borde lejano; conserva el rango con la dirección contraria
    (rectángulo punteado, etiqueta «FVG inv.»). Solo los vigentes (no cerrados al otro lado), con una marca en el
    primer retorno al rango."""
    if "fvg_breaker" not in v.f3:
        return None
    vigentes = [e for e in v.f3["fvg_breaker"] if e["idx_fin"] is None]
    for e in vigentes:
        rgb = RGB["COMPRA" if e["dir"] == 1 else "VENTA"]
        sentido = "soporte (compra)" if e["dir"] == 1 else "resistencia (venta)"
        p.rect(e["idx_ini"], None, e["bajo"], e["alto"], relleno=f"rgba({rgb},0.10)", linea=f"rgba({rgb},0.9)",
               ancho=1, dash=[3, 3], tip=p.tip(f"FVG invertido → {sentido} · {e['bajo']:.1f}–{e['alto']:.1f} · "
                                              f"invertido en la vela {e['idx']}"))
        p.texto(e["idx"], e["alto"], "FVG inv.", f"rgb({rgb})", "tr", 9, anclar=True)
        if e["idx_ret"] is not None:
            arriba = e["dir"] == -1
            p.marcador(e["idx_ret"], e["bajo"] if arriba else e["alto"], "tri_abajo" if arriba else "tri_arriba",
                       f"rgb({rgb})", 5, tip=p.tip(f"Primer retorno al FVG invertido · vela {e['idx_ret']}"),
                       min_sp=MIN_SP["estructura"])
    return len(vigentes)


def capa_ruptura_falsa_lw(v, p):
    """#35d: un cierre rompe un pivote mayor y otro cierra de vuelta dentro en ≤ 3 velas; marca en la vela del
    regreso y una línea fina al nivel roto (del pivote al regreso)."""
    if "modelos_trampa" not in v.f3:
        return None
    for e in v.f3["modelos_trampa"]:
        arriba = e["tipo"] == "alto"
        p.linea(e["idx_pivote"], e["idx"], e["nivel"], color="#f06292", ancho=0.8, dash=[2, 3],
                tip=p.tip(f"Nivel roto por un cierre en la vela {e['idx_ruptura']}: {e['nivel']:.1f}"))
        p.marcador(e["idx"], e["nivel"], "tri_abajo" if arriba else "tri_arriba", "#f06292", 6, "Ruptura falsa",
                   "t" if arriba else "b", p.tip(f"Ruptura falsa · rompió en la vela {e['idx_ruptura']}, regresó en la "
                                                 f"{e['idx']} · {e['nivel']:.1f}"), min_sp=MIN_SP["estructura"])
    return len(v.f3["modelos_trampa"])


def capa_trendline_lw(v, p):
    """#35: línea inclinada punteada gris por 3 pivotes menores alineados, prolongada con su pendiente hasta que la
    rompe un cierre, caduca (1 semana sin eventos) o llega a la última vela; marca «barrido» (mecha fuera, cierre
    dentro) en cada vela de barrido. Formato del núcleo: i0, p0, i1, p1 (+ pendiente)."""
    if "trendline_liquidez" not in v.f3:
        return None
    for e in v.f3["trendline_liquidez"]:
        nombre = "soporte" if e["tipo"] == "soporte" else "resistencia"
        fin = "sigue vigente" if e["idx_fin"] is None else f"termina en la vela {e['idx_fin']} ({e['eventos'][-1][1]})"
        p.linea(e["i0"], e["i1"], e["p0"], e["p1"], color=GRIS, ancho=1.1, dash=[3, 3],
                tip=p.tip(f"Trendline de liquidez ({nombre}) · 3 pivotes · {fin}"))
        for t, nom in e["eventos"]:
            if nom == "barrido":
                y = e["p0"] + e["pendiente"] * (t - e["i0"])
                p.marcador(t, y, "x", GRIS, 5, "barrido", "b" if e["tipo"] == "soporte" else "t",
                           p.tip(f"Barrido de la trendline · vela {t}"), min_sp=MIN_SP["estructura"])
    return len(v.f3["trendline_liquidez"])


ETIQUETA_FIGURA = {"doble_techo": "DT", "doble_suelo": "DS", "triple_techo": "TT", "triple_suelo": "TS",
                   "hch": "HCH", "hch_inverso": "HCHi", "tri_s": "TRI-S", "tri_a": "TRI-A", "tri_d": "TRI-D",
                   "cuna_a": "CUÑA-A", "cuna_d": "CUÑA-D", "canal": "CANAL", "rect": "RECT", "bandera": "BANDERA"}
NOMBRE_FIGURA = {"doble_techo": "Doble techo", "doble_suelo": "Doble suelo", "triple_techo": "Triple techo",
                 "triple_suelo": "Triple suelo", "hch": "Hombro-cabeza-hombro", "hch_inverso": "HCH inverso",
                 "tri_s": "Triángulo simétrico", "tri_a": "Triángulo ascendente", "tri_d": "Triángulo descendente",
                 "cuna_a": "Cuña ascendente", "cuna_d": "Cuña descendente", "canal": "Canal", "rect": "Rectángulo",
                 "bandera": "Bandera"}
COLOR_SESGO = {1: "#26a69a", -1: "#ef5350", 0: "#9e9e9e"}      # alcista verde-azulado, bajista rojo, neutra gris


def capa_figuras_lw(v, p):
    """#35e: cada figura con sus líneas (cuello, o techo y suelo) y una etiqueta corta (DT, DS, TT, TS, HCH, HCHi,
    TRI-S, TRI-A, TRI-D, CUÑA-A, CUÑA-D, CANAL, RECT, BANDERA). Color por sesgo (alcista verde-azulado, bajista rojo,
    neutra gris; una figura neutra completa toma el color de su ruptura). Las vencidas no se dibujan. Tooltip: vela de
    inicio, vela de ruptura y dirección. Las líneas llegan hasta la ruptura o la última vela."""
    if "figuras" not in v.f3:
        return None
    visibles = [e for e in v.f3["figuras"] if e["estado"] != "vencida"]
    for e in visibles:
        sesgo = e["dir"] or e["ruptura_dir"]
        color = COLOR_SESGO[sesgo]
        nombre, etiqueta = NOMBRE_FIGURA[e["figura"]], ETIQUETA_FIGURA[e["figura"]]
        fin = e["idx_fin"] if e["idx_fin"] is not None else v.n - 1
        rup = {1: "alcista (hacia arriba)", -1: "bajista (hacia abajo)"}.get(e["ruptura_dir"], "")
        texto = (f"{nombre} · inicio: vela {e['idx_ini']} · "
                 + (f"ruptura: vela {e['idx_fin']} · dirección {rup}" if e["estado"] == "completa"
                    else "en formación (sin romper)"))
        pts = e["pivotes"]
        for (i0, y0), (i1, y1) in zip(pts, pts[1:]):
            p.linea(i0, i1, y0, y1, color=color, ancho=0.9, tip=p.tip(texto))
        lineas = [e["cuello"]] if e["cuello"] else [e["sup"], e["inf"]]
        for pares in lineas:
            (ia, ya) = pares[0]
            if len(pares) == 1:
                yfin = ya
            else:
                (ib, yb) = pares[1]
                yfin = ya + (yb - ya) / (ib - ia) * (fin - ia)
            p.linea(ia, fin, ya, yfin, color=color, ancho=1.0, dash=[3, 3], tip=p.tip(texto))
        p.texto(e["idx_ini"], max(y for _, y in pts) if sesgo != 1 else min(y for _, y in pts), etiqueta, color,
                "t" if sesgo != 1 else "b", 10, min_sp=MIN_SP["textos"])
        if e["estado"] == "completa":
            p.marcador(e["idx_fin"], v.df["close"].iloc[e["idx_fin"]], "cuadrado", color, 5, "completa",
                       "b" if e["ruptura_dir"] == -1 else "t", p.tip(texto), min_sp=MIN_SP["estructura"])
    return len(visibles)


def _capa_futura_lw(clave, color):
    """Indicador aún sin implementar: se dibuja cuando calcular_capas devuelva su clave (series 'serie' o
    elementos con 'bajo', 'alto' y 'idx_ini' o 'idx'). Mientras tanto la capa sale en el panel como pendiente."""
    def dibujar(v, p):
        if clave not in v.elementos:
            return None
        crudos = v.elementos[clave]
        series = [e for e in crudos if "serie" in e]
        for e in series:
            p.serie(0, list(e["serie"]), e.get("color", color))
        elegidos = v.seleccionar([e for e in crudos if "serie" not in e])
        for e in elegidos:
            i0 = e.get("idx_ini", e.get("idx", 0))
            if e["alto"] > e["bajo"]:
                p.rect(i0, None, e["bajo"], e["alto"], linea=color, dash=[2, 3], tip=p.tip(e.get("nombre") or clave))
            else:
                p.nivel(i0, None, e["alto"], None, color, tip=p.tip(e.get("nombre") or clave))
            if e.get("nombre"):
                p.texto(i0, e["alto"], e["nombre"], color, "tr", 9)
        return len(series) + len(elegidos)
    return dibujar


@dataclass(frozen=True)
class CapaLW:
    num: str                 # fila de la hoja «Comparativa de indicadores SMC» (con sufijo si es una variante)
    nombre: str
    grupo: str
    por_defecto: bool
    color: str
    dibujar: object
    clave: str = ""          # clave en smc.calcular_capas (solo las capas opcionales del núcleo)
    solo_m15: bool = False   # el núcleo solo la calcula en M15 (calcular_capas): en H1/H4 sale gris
    solo_vista_m15: bool = False   # no tiene sentido en H1/H4 (zonas H1/H4 sobre M15): se oculta del panel


REGISTRO_LW = (
    CapaLW("2", "Pivotes mayores n=4", "Base", False, "#b0bec5", capa_pivotes(4)),
    CapaLW("3", "Pivotes menores / IRL n=2", "Base", False, "#78909c", capa_pivotes(2)),
    CapaLW("4", "Estructura HH/HL/LH/LL", "Base", False, "#cfd8dc", capa_estructura),
    CapaLW("5", "Strong / Weak point", "Base", False, "#ba68c8", capa_strong_weak_lw),
    CapaLW("6", "BOS", "Base", False, "#4dd0e1", _capa_evento("BOS", "#4dd0e1", "BOS")),
    CapaLW("7", "LG barrido de liquidez", "Base", False, "#e0e0e0", capa_lg),
    CapaLW("8", "CDC", "Base", False, "#ff9800", _capa_evento("CDC", "#ff9800", "CDC")),
    CapaLW("9", "TR de trabajo + 50%", "Base", False, "#ffd54f", capa_tr_trabajo_lw),
    CapaLW("12", "OB Extremo", "Zonas", True, "#26a69a", _capa_ob("Extremo")),
    CapaLW("13", "OB Decisional", "Zonas", True, "#80cbc4", _capa_ob("Decisional")),
    CapaLW("14", "FVG", "Zonas", False, "#4fc3f7", capa_fvg_lw, "fvg"),
    CapaLW("14b", "OB + FVG", "Zonas", True, "#80deea", capa_ob_fvg_lw, "fvg"),
    CapaLW("21", "RSI + divergencia", "Zonas", True, "#ce93d8", capa_rsi_divergencia),
    CapaLW("23", "Resultado del OB", "Vida", False, "#80cbc4", capa_resultado_lw),
    CapaLW("27", "Zonas H1", "Contexto", False, "#42a5f5", _capa_zonas_tf_lw("H1"), solo_vista_m15=True),
    CapaLW("27b", "Zonas H4", "Contexto", False, "#ab47bc", _capa_zonas_tf_lw("H4"), solo_vista_m15=True),
    CapaLW("28", "EQH / EQL", "Liquidez", False, GRIS, capa_eqhl_lw, "eqhl", solo_m15=True),
    CapaLW("29", "IRL / ERL", "Liquidez", False, "#9e9e9e", capa_irl_erl_lw, "irl_erl", solo_m15=True),
    CapaLW("30", "Albercas (PDH/PDL · PWH/PWL)", "Liquidez", False, "#ffa726", capa_albercas_lw, "albercas", solo_m15=True),
    CapaLW("31", "Inducement", "Liquidez", False, "#e0e0e0", capa_inducement_lw, "inducement", solo_m15=True),
    CapaLW("32", "SMT", "Contexto", False, "#ffeb3b", capa_smt_lw, "smt", solo_m15=True),
    CapaLW("35", "Trendline de liquidez", "Fase 3", False, GRIS, capa_trendline_lw, "trendline_liquidez"),
    CapaLW("35b", "Wick POI", "Fase 3", False, "#a1887f", capa_wick_poi_lw, "wick_poi"),
    CapaLW("35c", "FVG invertido", "Fase 3", False, "#7986cb", capa_fvg_invertido_lw, "fvg_breaker"),
    CapaLW("35d", "Ruptura falsa", "Fase 3", False, "#f06292", capa_ruptura_falsa_lw, "modelos_trampa"),
    CapaLW("35e", "Figuras", "Fase 3", False, "#dce775", capa_figuras_lw, "figuras"),
    CapaLW("35f", "EMAs 7 / 50 / 200", "Fase 3", True, "#ffee58", capa_emas_lw, "emas"),
)


def _orden_num(num):
    cifras = "".join(c for c in num if c.isdigit())
    return int(cifras), num[len(cifras):]


RUTA_LIBRERIA = os.path.join(LAB, "vendor", "lightweight-charts.standalone.production.js")


def datos_tf(dfs, res, elementos, tf, texto_titulo, max_capa, tope_estructura=None):
    """Datos de una temporalidad: sus velas, su ATR y una entrada por capa con sus primitivas.
    Una capa sin implementar sale con `pendiente`; una que el núcleo solo calcula en M15, con `solo_m15` en H1/H4
    (ambas sin primitivas); las zonas H1/H4 (#27, #27b) no salen en H1/H4."""
    df = dfs[tf]
    if tf != "M15":     # FVG por temporalidad: la misma función del núcleo sobre las velas y el ATR de esa temporalidad
        elementos = {"fvg": smc.capa_fvg(df, res[tf]["atr"], smc.CONFIG["FVG_MIN_ATR"]),
                     **{k: e for k, e in elementos.items() if k in smc.FASE3_CLAVES}}
    v = Vista(dfs, res, elementos, len(df), max_capa, 0, tf, tope_estructura)
    capas = []
    for capa in sorted(REGISTRO_LW, key=lambda c: _orden_num(c.num)):
        if tf != "M15" and capa.solo_vista_m15:
            continue
        p = Primitivas(capa.num, ESCALA_TF[tf])
        bloqueada = tf != "M15" and capa.solo_m15
        cuantos = None if bloqueada else capa.dibujar(v, p)
        defecto = capa.num in POR_DEFECTO_HTF
        capas.append({"num": capa.num, "nombre": capa.nombre, "grupo": capa.grupo, "color": capa.color,
                      "por_defecto": bool(defecto) and cuantos is not None,
                      "pendiente": cuantos is None and not bloqueada, "solo_m15": bloqueada,
                      "cuantos": int(cuantos or 0), "items": p.items, **({"panel": p.panel} if p.panel else {}),
                      **({"nota": NOTAS_CAPA[capa.num]} if capa.num in NOTAS_CAPA else {}),
                      **({"resumen": p.resumen} if p.resumen else {})})
    return {
        "titulo": texto_titulo,
        "atr": round(float(res[tf]["atr"][-1]), 1),
        "velas": [[int(t.timestamp()), round(float(o), 6), round(float(h), 6), round(float(l), 6), round(float(c), 6)]
                  for t, o, h, l, c in zip(df.index, df["open"], df["high"], df["low"], df["close"])],
        "velas_iniciales": CONFIG_VISOR["VELAS_INICIALES_TF"][tf],
        "capas": capas,
    }


def datos_visor(dfs, res, elementos, titulos, max_capa=4, tope_estructura=None):
    """JSON que consume la página: una entrada por temporalidad (M15, H1, H4) con velas, ATR y capas.
    `titulos`: texto o dict {tf: texto}."""
    titulo_de = (lambda tf: titulos[tf]) if isinstance(titulos, dict) else (lambda tf: titulos)
    return {
        "titulo": titulo_de("M15"),
        "tfs": {tf: datos_tf(dfs, res, elementos, tf, titulo_de(tf), max_capa, tope_estructura) for tf in TFS_VISOR},
        "grupos": list(GRUPOS),
    }


PAGINA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITULO__</title>
<style>
 html,body{height:100%;margin:0;padding:0;background:#111;color:#e0e0e0;font-family:system-ui,sans-serif;overflow:hidden}
 body{display:flex;flex-direction:column;height:100vh}
 #barra{display:flex;flex-wrap:wrap;align-items:center;gap:4px 6px;padding:3px 6px;background:#1b1b1b;
        border-bottom:1px solid #333;font-size:.78rem}
 #barra .tit{color:#aaa;margin-right:6px}
 #barra .grupo{display:flex;align-items:center;gap:3px;margin-right:8px}
 button{background:#2a2a2a;color:#e0e0e0;border:1px solid #444;border-radius:3px;padding:2px 8px;
        font-size:.78rem;cursor:pointer}
 button:hover{background:#3a3a3a} button.act{background:#37506b;border-color:#5b86b0}
 #barra label{cursor:pointer;display:flex;align-items:center;gap:3px}
 #cuerpo{position:relative;flex:1 1 auto;min-height:0;width:100%}
 #grafico{position:absolute;inset:0}
 #capas{position:absolute;top:6px;left:8px;z-index:5;width:max-content;max-width:min(340px,calc(100% - 90px));
        max-height:calc(100% - 40px);overflow:auto;background:rgba(20,20,20,.94);border:1px solid #444;
        border-radius:4px;padding:4px 8px;font-size:.78rem;display:none}
 #capas.abierto{display:block}
 #capas .botones{display:flex;gap:4px;margin:2px 0 4px}
 #capas .botones button{padding:1px 7px;font-size:.72rem}
 #capas h4{margin:6px 0 2px;font-size:.7rem;font-weight:600;color:#8ab4d8;text-transform:uppercase;letter-spacing:.04em}
 #capas .capa{display:flex;align-items:center;gap:5px;padding:1px 0;cursor:pointer;user-select:none;white-space:nowrap}
 #capas .capa.pendiente{color:#666;cursor:default}
 #capas .zoom{color:#888;font-size:.72rem}
 #capas .tira{width:12px;height:3px;border-radius:1px;flex:none}
 #capas .ayuda{color:#888;font-size:.7rem;margin-top:5px;white-space:normal}
 #capas details{margin-top:5px;border-top:1px solid #333;padding-top:3px;color:#bbb;font-size:.72rem}
 #capas summary{cursor:pointer;color:#cfd8dc}
 #ley35f{position:absolute;z-index:5;right:74px;top:12px;max-width:215px;display:none;pointer-events:none;background:rgba(18,18,18,.88);
         color:#ddd;border:1px solid #444;border-radius:4px;padding:5px 8px;font-size:.72rem;line-height:1.55}
 #ley35f svg{vertical-align:middle;margin-right:5px}
 #tip{position:absolute;z-index:6;display:none;pointer-events:none;background:rgba(18,18,18,.95);color:#eee;
      border:1px solid #555;border-radius:4px;padding:4px 7px;font-size:.76rem;line-height:1.35;max-width:320px}
</style></head><body>
<div id="barra">
 <span class="tit" id="tit">__TITULO__</span><span class="tit" id="atr"></span>
 <span class="grupo">Temporalidad:
  <button data-tf="M15">M15</button><button data-tf="H1">H1</button><button data-tf="H4">H4</button></span>
 <span class="grupo">Velas visibles:
  <button data-n="100">100</button><button data-n="200">200</button><button data-n="400">400</button>
  <button data-n="800">800</button><button data-n="0">Todas</button></span>
 <span class="grupo"><button id="ajustar">Ajustar precio</button>
  <button id="reiniciar">Reiniciar vista</button>
  <label><input type="checkbox" id="autoescala" checked>Autoescala vertical</label>
  <button id="btn-capas">Capas</button></span>
</div>
<div id="cuerpo"><div id="grafico"></div><div id="capas"></div><div id="tip"></div>
 <div id="ley35f">
  <div><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="#ffee58" stroke-width="2"/></svg>EMA 7</div>
  <div><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="#42a5f5" stroke-width="2"/></svg>EMA 50</div>
  <div><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="#ef5350" stroke-width="2"/></svg>EMA 200</div>
  <div><svg width="22" height="12"><circle cx="11" cy="6" r="4" fill="#42a5f5"/></svg>el precio está cerca de la EMA 50 o 200 (posible rebote)</div>
  <div><svg width="22" height="12"><polygon points="11,1 17,6 11,11 5,6" fill="#fafafa"/></svg>dos EMAs ya se cruzaron</div>
  <div><svg width="22" height="12"><polygon points="11,1 17,6 11,11 5,6" fill="none" stroke="#fafafa" stroke-width="1.3"/></svg>dos EMAs están por cruzarse</div>
 </div></div>
<script>__LIBRERIA__</script>
<script>
var DATOS = __DATOS__;
var TFS = DATOS.tfs, TF = "M15", T = TFS.M15, VELAS = T.velas, N = VELAS.length;
var porNum = {}, estadoCapas = {};            // num -> capa / visible (de la temporalidad activa)
var ESTADOS = {}, PRIMS = {}, VISTAS = {};    // por temporalidad: estado de capas, primitivas y zoom guardado
Object.keys(TFS).forEach(function(tf){
  ESTADOS[tf] = {}; TFS[tf].capas.forEach(function(c){ ESTADOS[tf][c.num] = c.por_defecto; });
});

var chart = LightweightCharts.createChart(document.getElementById("grafico"), {
  autoSize: true,
  layout: {background: {type: "solid", color: "#111111"}, textColor: "#d1d4dc"},
  grid: {vertLines: {color: "#1e1e1e"}, horzLines: {color: "#1e1e1e"}},
  crosshair: {mode: LightweightCharts.CrosshairMode.Normal},
  rightPriceScale: {autoScale: true, borderColor: "#333", scaleMargins: {top: 0.08, bottom: 0.08}},
  timeScale: {timeVisible: true, secondsVisible: false, borderColor: "#333", rightOffset: 0, barSpacing: 6,
              shiftVisibleRangeOnNewBar: false},
  localization: {locale: "es"},
  handleScroll: {mouseWheel: false, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false},
  handleScale: {mouseWheel: true, pinch: true, axisPressedMouseMove: {time: true, price: true},
                axisDoubleClickReset: {time: true, price: true}}
});
var serie = chart.addSeries(LightweightCharts.CandlestickSeries, {
  upColor: "#26a69a", downColor: "#ef5350", borderUpColor: "#26a69a", borderDownColor: "#ef5350",
  wickUpColor: "#26a69a", wickDownColor: "#ef5350", priceLineVisible: true
});
var precio = chart.priceScale("right"), tiempo = chart.timeScale();
var casilla = document.getElementById("autoescala");

// ---------------------------------------------------------------------------------------------
// Primitivas: cada capa es una ISeriesPrimitive que dibuja su lista de rect / linea / texto / marcador / serie.
// Horizontal: índice de vela (logicalToCoordinate); i1 = null es el borde derecho. Vertical: precio.
// ---------------------------------------------------------------------------------------------
var FLECHAS = {arriba: 0, abajo: 0, programado: false};
function xi(i){ return tiempo.logicalToCoordinate(i); }
function yp(p){ return serie.priceToCoordinate(p); }
function reiniciarFlechas(){ FLECHAS.arriba = 0; FLECHAS.abajo = 0; FLECHAS.programado = false; }
function textoDe(it){ return (it.sw && !estadoCapas[it.sw] && it.txt_sin) ? it.txt_sin : it.txt; }
function ocultoPorOtras(it){     // #14 omite los FVG que ya dibuja #14b: oculto si TODAS las capas de la lista están encendidas
  return !!(it.oculta_con && it.oculta_con.every(function(n){ return prims[n] && prims[n].visible; }));
}
var PATRONES = {};
function patronRayas(ctx, color){          // rayas diagonales a 45° (canvas + createPattern), una por color
  if (!PATRONES[color]){
    var c = document.createElement("canvas"); c.width = c.height = 8;
    var g = c.getContext("2d"); g.strokeStyle = color; g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(0, 8); g.lineTo(8, 0); g.moveTo(-2, 2); g.lineTo(2, -2); g.moveTo(6, 10); g.lineTo(10, 6); g.stroke();
    PATRONES[color] = ctx.createPattern(c, "repeat");
  }
  return PATRONES[color];
}
function trazar(ctx, it, color, w, dash){
  ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
}
function escribir(ctx, texto, x, y, pos, tam, color, W, anclar, negrita){
  ctx.font = (negrita ? "bold " : "") + tam + "px system-ui, sans-serif"; ctx.fillStyle = color;
  var lineas = String(texto).split("\\n"), hl = tam + 2, tw = 0;
  lineas.forEach(function(l){ tw = Math.max(tw, ctx.measureText(l).width); });
  var alto = hl * lineas.length, ax, ay;
  var horiz = pos.length > 1 ? pos.charAt(1) : (pos === "l" ? "l" : (pos === "r" ? "r" : "c"));
  var vert = pos.charAt(0) === "t" ? "t" : (pos.charAt(0) === "b" ? "b" : "m");
  if (horiz === "r") ax = x + 4; else if (horiz === "l") ax = x - 4 - tw; else ax = x - tw / 2;
  if (anclar) ax = Math.max(4, Math.min(ax, W - tw - 4));
  if (vert === "t") ay = y - 4 - alto; else if (vert === "b") ay = y + 4; else ay = y - alto / 2;
  ctx.textAlign = "left"; ctx.textBaseline = "top";
  lineas.forEach(function(l, k){ ctx.fillText(l, ax, ay + k * hl); });
}
function forma(ctx, f, x, y, s, color, borde){
  ctx.beginPath();
  if (f === "circulo") ctx.arc(x, y, s / 2 + 1, 0, 6.2832);
  else if (f === "cuadrado") ctx.rect(x - s / 2, y - s / 2, s, s);
  else if (f === "diamante" || f === "diamante_v"){ ctx.moveTo(x, y - s); ctx.lineTo(x + s, y); ctx.lineTo(x, y + s); ctx.lineTo(x - s, y); ctx.closePath(); }
  else if (f === "tri_arriba"){ ctx.moveTo(x, y - s); ctx.lineTo(x + s, y + s); ctx.lineTo(x - s, y + s); ctx.closePath(); }
  else if (f === "tri_abajo"){ ctx.moveTo(x, y + s); ctx.lineTo(x + s, y - s); ctx.lineTo(x - s, y - s); ctx.closePath(); }
  else if (f === "x"){ ctx.moveTo(x - s, y - s); ctx.lineTo(x + s, y + s); ctx.moveTo(x + s, y - s); ctx.lineTo(x - s, y + s); }
  else if (f === "estrella"){
    for (var k = 0; k < 10; k++){ var r = k % 2 ? s * 0.45 : s, a = -1.5708 + k * 0.62832;
      if (k) ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a)); else ctx.moveTo(x + r * Math.cos(a), y + r * Math.sin(a)); }
    ctx.closePath();
  }
  if (f === "x"){ ctx.lineWidth = 1.5; ctx.strokeStyle = color; ctx.setLineDash([]); ctx.stroke(); return; }
  if (f === "diamante_v"){ ctx.lineWidth = 1.2; ctx.strokeStyle = color; ctx.setLineDash([]); ctx.stroke(); return; }
  ctx.fillStyle = color; ctx.fill();
  if (borde){ ctx.lineWidth = 1; ctx.strokeStyle = borde; ctx.setLineDash([]); ctx.stroke(); }
}
function dibujarFlecha(ctx, W, H, it, color, arriba){
  var k = arriba ? FLECHAS.arriba++ : FLECHAS.abajo++;
  var y = arriba ? 12 + k * 15 : H - 12 - k * 15, x = W - 8;
  ctx.fillStyle = color; ctx.beginPath();
  if (arriba){ ctx.moveTo(x, y - 5); ctx.lineTo(x + 5, y + 4); ctx.lineTo(x - 5, y + 4); }
  else { ctx.moveTo(x, y + 5); ctx.lineTo(x + 5, y - 4); ctx.lineTo(x - 5, y - 4); }
  ctx.closePath(); ctx.fill();
  ctx.font = "10px system-ui, sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  ctx.fillText(it.flecha, x - 9, y);
  if (!FLECHAS.programado){ FLECHAS.programado = true; Promise.resolve().then(reiniciarFlechas); }
}

// Rótulos con `choque` (px): si dos caen a menos de esa distancia vertical y se pisan en horizontal,
// se muestra solo el más reciente (mayor `orden`).
function descartarChoques(ctx, items, W){
  var malos = new Set(), vistos = [];
  items.filter(function(it){ return it.k === "t" && it.choque; })
       .sort(function(a, b){ return b.orden - a.orden; })
       .forEach(function(it){
    var x = it.i === null ? W : xi(it.i), y = yp(it.y);
    if (x === null || y === null) return;
    ctx.font = it.tam + "px system-ui, sans-serif";
    var ancho = ctx.measureText(it.txt).width;
    var choca = vistos.some(function(o){ return Math.abs(o.y - y) < it.choque && Math.abs(o.x - x) < Math.max(ancho, o.ancho); });
    if (choca) malos.add(it); else vistos.push({x: x, y: y, ancho: ancho});
  });
  return malos;
}
function CapaPrim(capa, visible, items, serieDe){
  // items / serieDe: por defecto los de la capa en el panel de precio; el panel de RSI trae los suyos
  var self = this; this.capa = capa; this.visible = visible; this.req = null;
  this.items = items || capa.items; this.serieDe = serieDe || function(){ return serie; };
  function vista(orden, pasada){
    return {zOrder: function(){ return orden; }, renderer: function(){
      return {draw: function(target){ target.useMediaCoordinateSpace(function(s){
        if (self.visible) self.pintar(s.context, s.mediaSize.width, s.mediaSize.height, pasada); }); }};
    }};
  }
  this.vistas = [vista("bottom", 0), vista("top", 1)];
}
CapaPrim.prototype.paneViews = function(){ return this.vistas; };
CapaPrim.prototype.updateAllViews = function(){};
CapaPrim.prototype.attached = function(p){ this.req = p.requestUpdate; };
CapaPrim.prototype.detached = function(){ this.req = null; };
CapaPrim.prototype.pintar = function(ctx, W, H, pasada){
  var sp = tiempo.options().barSpacing;
  var ser = this.serieDe(), yp = function(p){ return ser.priceToCoordinate(p); };   // eje vertical de SU panel
  ctx.save();
  var descartados = pasada === 1 ? descartarChoques(ctx, this.items, W) : new Set();
  this.items.forEach(function(it){
    if (it.si && !(prims[it.si] && prims[it.si].visible)) return;      // elemento que depende de otra capa (#14b → #23)
    if (ocultoPorOtras(it)) return;
    var k = it.k;
    if (k === "r"){
      var x0 = xi(it.i0), x1 = it.i1 === null ? W : xi(it.i1), ya = yp(it.y1), yb = yp(it.y0);
      if (x0 === null || x1 === null || ya === null || yb === null) return;
      if (pasada === 0){
        if (x1 < 0 || x0 > W) return;
        var xa = Math.max(x0, -2), xb = Math.min(x1, W + 2);
        if (it.min_w && x1 - x0 < it.min_w){ x1 = x0 + it.min_w; xb = Math.min(x1, W + 2); }   // ancho mínimo visible
        if (it.min_h && yb - ya < it.min_h){ var cy2 = (ya + yb) / 2; ya = cy2 - it.min_h / 2; yb = cy2 + it.min_h / 2; }   // alto mínimo
        if (it.relleno){ ctx.fillStyle = it.relleno; ctx.fillRect(xa, ya, xb - xa, yb - ya); }
        if (it.patron){ ctx.fillStyle = patronRayas(ctx, it.patron); ctx.fillRect(xa, ya, xb - xa, yb - ya); }
        if (it.linea){ trazar(ctx, it, it.linea, it.w, it.dash); ctx.strokeRect(x0, ya, x1 - x0, yb - ya); }
      } else if (it.flecha){
        var color = it.linea || it.relleno || "#fff";
        if (yb < 0) dibujarFlecha(ctx, W, H, it, color, true);
        else if (ya > H) dibujarFlecha(ctx, W, H, it, color, false);
      }
    } else if (k === "c" && pasada === 1){
      // símbolo de resultado: centro de la parte visible del recuadro; tamaño fijo, con halo oscuro
      var c0 = xi(it.i0), c1 = it.i1 === null ? W : xi(it.i1), cy = yp(it.y);
      if (c0 === null || c1 === null || cy === null || c1 - c0 < it.min_ancho || c1 < 0 || c0 > W) return;
      var cx = (Math.max(c0, 0) + Math.min(c1, W)) / 2;
      ctx.font = "bold " + it.tam + "px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.lineJoin = "round"; ctx.lineWidth = 4; ctx.strokeStyle = "rgba(13,17,23,0.92)"; ctx.setLineDash([]);
      ctx.strokeText(it.txt, cx, cy); ctx.fillStyle = it.color; ctx.fillText(it.txt, cx, cy);
    } else if (k === "l" && pasada === 0){
      var xa2 = xi(it.i0), xb2 = it.i1 === null ? W : xi(it.i1), y0 = yp(it.y0), y1 = yp(it.y1);
      if (xa2 === null || xb2 === null || y0 === null || y1 === null || xb2 < 0 || xa2 > W) return;
      trazar(ctx, it, it.color, it.w, it.dash);
      ctx.beginPath(); ctx.moveTo(xa2, y0); ctx.lineTo(xb2, y1); ctx.stroke();
    } else if (k === "s" && pasada === 0){
      trazar(ctx, it, it.color, it.w, null); ctx.beginPath(); var ini = true;
      for (var j = 0; j < it.ys.length; j++){
        var px = xi(it.i0 + j), py = it.ys[j] === null ? null : yp(it.ys[j]);
        if (px === null || py === null || px < -5 || px > W + 5){ ini = true; continue; }
        if (ini){ ctx.moveTo(px, py); ini = false; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
    } else if (k === "t" && pasada === 1){
      if (it.min_sp > sp || descartados.has(it)) return;
      var tx = it.i === null ? W : xi(it.i), ty = yp(it.y);
      if (ty !== null) ty += it.dy || 0;
      if (tx === null || ty === null || tx < -300 || tx > W + 300 || ty < -10 || ty > H + 10) return;
      escribir(ctx, textoDe(it), tx, ty, it.pos, it.tam, it.color, W, it.anclar, false);
    } else if (k === "m" && pasada === 1){
      if (it.min_sp > sp) return;
      var mx = xi(it.i), my = yp(it.y);
      if (mx !== null) mx += it.dx || 0;
      if (mx === null || my === null || mx < -20 || mx > W + 20 || my < -20 || my > H + 20) return;
      my += it.dy || 0;
      forma(ctx, it.forma, mx, my, it.tam, it.color, it.borde);
      if (it.txt) escribir(ctx, it.txt, mx, my + (it.dy ? 0 : 0), it.pos, 10, it.color, W, false, true);
    }
  });
  ctx.restore();
};
var prims = {};
function actualizarLeyenda(){            // leyenda de #35f: solo con la capa encendida (y disponible)
  document.getElementById("ley35f").style.display = (porNum["35f"] && !bloqueada(porNum["35f"]) && estadoCapas["35f"]) ? "block" : "none";
}
function alCambiarCapa(num, visible){
  if (num === "35f") actualizarLeyenda();
  if (num === "21") mostrarRSI(visible);
  var p = prims[num]; if (!p) return;
  p.visible = visible; if (p.req) p.req();
  if (num === "23" && prims["14b"] && prims["14b"].req) prims["14b"].req();     // #14b muestra sus OB mitigados solo con #23
  actualizarNotasZoom();
}

// ---- Panel inferior de RSI (capa #21): segundo panel de Lightweight Charts (paneIndex 1), mismo eje de tiempo ----
var rsiSerie = null, rsiPrim = null;
function mostrarRSI(visible){
  var capa = porNum["21"];
  if (visible && !rsiSerie && capa && capa.panel){
    rsiSerie = chart.addSeries(LightweightCharts.LineSeries, {
      color: "#b39ddb", lineWidth: 1, priceLineVisible: false, lastValueVisible: true,
      priceFormat: {type: "price", precision: 1, minMove: 0.1},
      autoscaleInfoProvider: function(){ return {priceRange: {minValue: 0, maxValue: 100}}; }
    }, 1);
    rsiSerie.setData(capa.panel.serie.map(function(r){ return r[1] === null ? {time: r[0]} : {time: r[0], value: r[1]}; }));
    [30, 70].forEach(function(nivel){
      rsiSerie.createPriceLine({price: nivel, color: "#78909c", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: ""});
    });
    rsiPrim = new CapaPrim(capa, true, capa.panel.items, function(){ return rsiSerie; });
    rsiSerie.attachPrimitive(rsiPrim);
    var paneles = chart.panes();
    if (paneles.length > 1) paneles[1].setHeight(Math.round(cont.clientHeight * 0.25));
  } else if (!visible && rsiSerie){
    chart.removeSeries(rsiSerie); rsiSerie = null; rsiPrim = null;
    if (chart.panes().length > 1) chart.removePane(1);
  }
}

// ---- Tooltip: pos. %, prof. % y el # de cada elemento viven aquí ----
var tip = document.getElementById("tip"), cont = document.getElementById("grafico");
function distSeg(px, py, ax, ay, bx, by){
  var dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy, t = l2 ? ((px - ax) * dx + (py - ay) * dy) / l2 : 0;
  t = Math.max(0, Math.min(1, t)); var cx = ax + t * dx, cy = ay + t * dy;
  return Math.hypot(px - cx, py - cy);
}
function buscar(mx, my){
  var W = cont.clientWidth - precio.width(), mejor = null, sp = tiempo.options().barSpacing;
  Object.keys(prims).forEach(function(num){
    var p = prims[num]; if (!p.visible) return;
    p.capa.items.forEach(function(it){
      if (!it.tip || (it.si && !(prims[it.si] && prims[it.si].visible)) || ocultoPorOtras(it)) return;
      var prio, area = 0;
      if (it.k === "m"){
        if (it.min_sp > sp) return;
        var x = xi(it.i), y = yp(it.y); if (x === null || y === null) return;
        x += it.dx || 0;
        if (Math.hypot(mx - x, my - (y + (it.dy || 0))) > it.tam + 4) return; prio = 0;
      } else if (it.k === "l"){
        var a = xi(it.i0), b = it.i1 === null ? W : xi(it.i1), y0 = yp(it.y0), y1 = yp(it.y1);
        if (a === null || b === null || y0 === null || y1 === null) return;
        if (distSeg(mx, my, a, y0, b, y1) > 4) return; prio = 1;
      } else if (it.k === "r"){
        var x0 = xi(it.i0), x1 = it.i1 === null ? W : xi(it.i1), ya = yp(it.y1), yb = yp(it.y0);
        if (x0 === null || x1 === null || ya === null || yb === null) return;
        if (mx < x0 || mx > x1 || my < ya || my > yb) return; prio = 2; area = (x1 - x0) * (yb - ya);
      } else return;
      if (!mejor || prio < mejor.prio || (prio === mejor.prio && area < mejor.area)) mejor = {prio: prio, area: area, tip: it.tip};
    });
  });
  return mejor;
}
cont.addEventListener("mousemove", function(e){
  if (e.buttons) { tip.style.display = "none"; return; }
  var r = cont.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  var h = my <= chart.panes()[0].getHeight() ? buscar(mx, my) : null;      // solo sobre el panel de precio
  if (!h){ tip.style.display = "none"; return; }
  tip.innerHTML = h.tip; tip.style.display = "block";
  var tw = tip.offsetWidth, th = tip.offsetHeight;
  tip.style.left = Math.max(4, Math.min(mx + 14, cont.clientWidth - tw - 4)) + "px";
  tip.style.top = Math.max(4, Math.min(my + 14, cont.clientHeight - th - 4)) + "px";
});
cont.addEventListener("mouseleave", function(){ tip.style.display = "none"; });

// ---------------------------------------------------------------------------------------------
// Vista y barra
// ---------------------------------------------------------------------------------------------
function margenDerecha(n){ return Math.max(14, Math.round((n || T.velas_iniciales) * 0.07)); }
function rangoPrecio(i0, i1){
  i0 = Math.max(0, Math.floor(i0)); i1 = Math.min(N - 1, Math.ceil(i1));
  var lo = Infinity, hi = -Infinity;
  for (var i = i0; i <= i1; i++){ if (VELAS[i][3] < lo) lo = VELAS[i][3]; if (VELAS[i][2] > hi) hi = VELAS[i][2]; }
  if (!isFinite(lo)) return null;
  var pad = (hi - lo) * 0.05 || 1;
  return {from: lo - pad, to: hi + pad};
}
function ajustarPrecio(){
  if (casilla.checked){ precio.setAutoScale(true); return; }
  var r = tiempo.getVisibleLogicalRange(); if (!r) return;
  var y = rangoPrecio(r.from, r.to); if (y) precio.setVisibleRange(y);
}
function ultimas(n){
  var desde = n === 0 ? 0 : Math.max(0, N - n), vis = N - desde;
  tiempo.setVisibleLogicalRange({from: desde - 0.5, to: N - 1 + margenDerecha(vis)});
  if (casilla.checked) precio.setAutoScale(true);
  else { var y = rangoPrecio(desde, N - 1); if (y) precio.setVisibleRange(y); }
}
function reiniciar(){ ultimas(T.velas_iniciales); }
document.querySelectorAll("button[data-n]").forEach(function(b){
  b.addEventListener("click", function(){ ultimas(Number(b.dataset.n)); });
});
document.getElementById("ajustar").addEventListener("click", ajustarPrecio);
document.getElementById("reiniciar").addEventListener("click", reiniciar);
casilla.addEventListener("change", function(){
  if (casilla.checked) precio.setAutoScale(true); else ajustarPrecio();
});
function sincronizarCasilla(){ casilla.checked = !!precio.options().autoScale; }
["mouseup", "touchend", "dblclick", "wheel"].forEach(function(e){
  cont.addEventListener(e, function(){ setTimeout(sincronizarCasilla, 0); });
});

// ---------------------------------------------------------------------------------------------
// Panel de capas: ordenado por # y agrupado; plegado por defecto en ventanas < 900 px
// ---------------------------------------------------------------------------------------------
var panel = document.getElementById("capas"), btnCapas = document.getElementById("btn-capas"), filas = {};
function bloqueada(c){ return c.pendiente || c.solo_m15; }
function pintarCapas(){
  T.capas.forEach(function(c){ filas[c.num].querySelector("input").checked = !bloqueada(c) && estadoCapas[c.num]; });
}
function fijarCapa(num, visible){
  if (bloqueada(porNum[num]) || estadoCapas[num] === visible) return;
  estadoCapas[num] = visible; alCambiarCapa(num, visible);
}
function aplicarTodas(f){ T.capas.forEach(function(c){ fijarCapa(c.num, f(c)); }); pintarCapas(); actualizarNotasZoom(); }
// «(acerca el zoom)»: capa encendida con elementos que el ancho de vela actual oculta
function actualizarNotasZoom(){
  var sp = tiempo.options().barSpacing;
  T.capas.forEach(function(c){
    var f = filas[c.num]; if (!f) return;
    var oculta = !bloqueada(c) && estadoCapas[c.num] && c.items.some(function(it){ return it.min_sp > sp; });
    f.querySelector(".zoom").textContent = oculta ? " (acerca el zoom)" : "";
  });
}
function construirPanel(){
  panel.innerHTML = ""; filas = {};
  var botones = document.createElement("div"); botones.className = "botones";
  [["Todas", function(){ return true; }], ["Ninguna", function(){ return false; }],
   ["Por defecto", function(c){ return c.por_defecto; }]].forEach(function(par){
    var b = document.createElement("button"); b.textContent = par[0];
    b.addEventListener("click", function(){ aplicarTodas(par[1]); }); botones.appendChild(b);
  });
  panel.appendChild(botones);
  DATOS.grupos.forEach(function(g){
    var capas = T.capas.filter(function(c){ return c.grupo === g; });
    if (!capas.length) return;
    var h = document.createElement("h4"); h.textContent = g; panel.appendChild(h);
    capas.forEach(function(c){
      var f = document.createElement("label"); f.className = "capa" + (bloqueada(c) ? " pendiente" : "");
      f.innerHTML = '<input type="checkbox"><span class="tira" style="background:' + c.color + '"></span><span class="nom"></span><span class="zoom"></span>';
      var inp = f.querySelector("input"); inp.disabled = bloqueada(c);
      f.querySelector(".nom").textContent = "#" + c.num + " · " + c.nombre +
        (c.pendiente ? " — pendiente" : c.solo_m15 ? " — solo M15" : " (" + (c.resumen || c.cuantos) + ")");
      if (c.nota) f.title = c.nota;
      inp.addEventListener("change", function(e){ fijarCapa(c.num, e.target.checked); });
      f.addEventListener("dblclick", function(e){             // doble clic = aislar; otra vez = estado por defecto
        e.preventDefault(); if (bloqueada(c)) return;
        var solo = T.capas.every(function(o){ return estadoCapas[o.num] === (o.num === c.num); });
        aplicarTodas(function(o){ return solo ? o.por_defecto : o.num === c.num; });
      });
      filas[c.num] = f; panel.appendChild(f);
    });
  });
  var ayuda = document.createElement("div"); ayuda.className = "ayuda";
  ayuda.textContent = "Doble clic en una capa = aislarla (otra vez, estado por defecto). El # es la fila de la hoja de comparativa. Cada temporalidad guarda sus capas y su zoom.";
  panel.appendChild(ayuda);
  pintarCapas(); actualizarNotasZoom();
}
function alternarPanel(abrir){ panel.classList.toggle("abierto", abrir); btnCapas.classList.toggle("act", abrir); }
btnCapas.addEventListener("click", function(){ alternarPanel(!panel.classList.contains("abierto")); });
tiempo.subscribeVisibleLogicalRangeChange(function(){ actualizarNotasZoom(); });

// ---------------------------------------------------------------------------------------------
// Temporalidad: cada una guarda su propio estado de capas y su propio zoom
// ---------------------------------------------------------------------------------------------
function cambiarTf(tf){
  if (PRIMS[TF]){
    if (tf === TF) return;
    var r = tiempo.getVisibleLogicalRange();
    VISTAS[TF] = {rango: r, auto: !!precio.options().autoScale, precio: precio.getVisibleRange()};
    Object.keys(PRIMS[TF]).forEach(function(n){ serie.detachPrimitive(PRIMS[TF][n]); });
    mostrarRSI(false);
  }
  TF = tf; T = TFS[tf]; VELAS = T.velas; N = VELAS.length; estadoCapas = ESTADOS[tf]; porNum = {};
  T.capas.forEach(function(c){ porNum[c.num] = c; });
  serie.setData(VELAS.map(function(v){ return {time: v[0], open: v[1], high: v[2], low: v[3], close: v[4]}; }));
  if (!PRIMS[tf]){
    PRIMS[tf] = {};
    T.capas.forEach(function(c){ if (!bloqueada(c)) PRIMS[tf][c.num] = new CapaPrim(c, estadoCapas[c.num]); });
  }
  prims = PRIMS[tf];
  Object.keys(prims).forEach(function(n){ serie.attachPrimitive(prims[n]); });
  if (estadoCapas["21"]) mostrarRSI(true);
  document.getElementById("tit").textContent = T.titulo;
  document.getElementById("atr").textContent = "ATR14: " + T.atr + " pts";
  document.querySelectorAll("button[data-tf]").forEach(function(b){ b.classList.toggle("act", b.dataset.tf === tf); });
  construirPanel();
  actualizarLeyenda();
  var g = VISTAS[tf];
  if (g && g.rango){
    tiempo.setVisibleLogicalRange(g.rango);
    if (g.auto) precio.setAutoScale(true); else if (g.precio) precio.setVisibleRange(g.precio);
    casilla.checked = g.auto;
  } else reiniciar();
}
document.querySelectorAll("button[data-tf]").forEach(function(b){
  b.addEventListener("click", function(){ cambiarTf(b.dataset.tf); });
});

// #tf=H4 y #capas=todas | #capas=12,13: estado inicial (pruebas)
var hashTf = location.hash.match(/tf=(M15|H1|H4)/);
cambiarTf(hashTf ? hashTf[1] : "M15");
var hashCapas = location.hash.match(/capas=([^&]*)/);
if (hashCapas){
  var pedidas = decodeURIComponent(hashCapas[1]).split(",");
  aplicarTodas(function(c){ return pedidas[0] === "todas" || pedidas.indexOf(c.num) >= 0; });
}
alternarPanel(window.innerWidth >= 900);
</script>
</body></html>
"""


def pagina(datos):
    """Página única y autocontenida: la librería va inline (sin CDN) y los datos como JSON."""
    with open(RUTA_LIBRERIA, encoding="utf-8") as f:
        libreria = f.read()
    cargado = json.dumps(datos, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (PAGINA.replace("__TITULO__", html.escape(datos["titulo"]))
            .replace("__DATOS__", cargado).replace("__LIBRERIA__", libreria))


def leer_argumentos(argv=None):
    ap = argparse.ArgumentParser(description="Laboratorio: visor de 52 días con capas")
    ap.add_argument("--simbolo", default="BOOM500", choices=list(smc.CONFIG["ACTIVOS"]))
    ap.add_argument("--hasta", help='instante UTC, p. ej. "2026-11-09 12:00": solo velas cerradas hasta entonces')
    ap.add_argument("--png", action="store_true", help=f"además, PNG de las últimas {CONFIG_VISOR['VELAS_PNG']} velas")
    ap.add_argument("--sin-descarga", action="store_true", help="no descarga: usa solo las velas ya guardadas")
    ap.add_argument("--actualizar", action="store_true",
                    help="antes, actualiza la caché del laboratorio (lab_datos: 12 meses)")
    ap.add_argument("--max-capa", type=int, default=None,
                    help=f"elementos por capa opcional, los más cercanos al precio (por defecto "
                         f"{smc.CONFIG['CAPA_MAX_ELEMENTOS']}; 0 = sin tope). Si se da, también limita BOS, LG, CDC "
                         f"y Strong/Weak a los últimos N; sin darlo, BOS, LG y CDC salen completos")
    args = ap.parse_args(argv)
    args.max_capa_dado = args.max_capa is not None
    if args.max_capa is None:
        args.max_capa = smc.CONFIG["CAPA_MAX_ELEMENTOS"]
    if args.max_capa < 0:
        ap.error("--max-capa no puede ser negativo")
    return args


def principal(argv=None):
    args = leer_argumentos(argv)
    if args.actualizar:
        asyncio.run(lab_datos.actualizar(args.simbolo))
    hasta = None
    if args.hasta:
        hasta = pd.Timestamp(args.hasta)
        hasta = hasta.tz_localize("UTC") if hasta.tzinfo is None else hasta.tz_convert("UTC")
    m15 = datos_locales(args.simbolo)
    # Con --hasta dentro de lo guardado no hace falta descargar
    cubierto = hasta is not None and len(m15) and hasta <= m15.index[-1] + VELA
    if not (args.sin_descarga or args.actualizar or cubierto):
        m15 = completar_hasta_hoy(args.simbolo, m15)
    if len(m15) == 0:
        raise SystemExit(f"No hay velas M15 de {args.simbolo}: revisa la conexión o ejecuta con --actualizar.")
    fin_datos = m15.index[-1] + VELA
    if hasta is not None and hasta > fin_datos:
        print(f"⚠️ Los datos terminan antes de --hasta ({fin_datos:%Y-%m-%d %H:%M} UTC).")
    elif hasta is None and pd.Timestamp.now(tz="UTC") - fin_datos > pd.Timedelta(hours=1):
        print(f"⚠️ EL GRÁFICO NO LLEGA A HOY: los datos terminan el {fin_datos:%Y-%m-%d %H:%M} UTC.")
    dfs, t_fin = preparar(m15, hasta)
    if (dfs["M15"].index.to_series().diff() > VELA).any():
        print("⚠️ Faltan velas dentro de la ventana: ejecuta con --actualizar.")
    if len(dfs["M15"]) < CONFIG_VISOR["VENTANAS"]["M15"]:
        print(f"⚠️ Solo hay {len(dfs['M15'])} velas M15 hasta esa fecha (la ventana es de 5000).")
    print(f"🧠 Núcleo sobre {len(dfs['M15'])} velas M15 hasta {t_fin:%Y-%m-%d %H:%M} UTC...", flush=True)
    res, elementos = analizar(dfs)
    texto = titulo(args.simbolo, dfs, res, t_fin)
    textos = {tf: titulo(args.simbolo, dfs, res, t_fin, tf) for tf in TFS_VISOR}
    os.makedirs(DIR_VISOR, exist_ok=True)
    datos = datos_visor(dfs, res, elementos, textos, args.max_capa,
                        args.max_capa if args.max_capa_dado else None)
    ruta_html = os.path.join(DIR_VISOR, f"visor_{args.simbolo}.html")
    with open(ruta_html, "w", encoding="utf-8") as f:
        f.write(pagina(datos))
    estados = [z["estado"] for z in res["M15"]["zonas"]]
    print(f"   {texto}\n   zonas M15: " + " · ".join(f"{e} {estados.count(e)}" for e in sorted(set(estados))))
    print(f"✅ HTML: {ruta_html}")
    salidas = [ruta_html]
    if args.png:
        n = CONFIG_VISOR["VELAS_PNG"]
        imagen = figura(dfs, res, elementos, texto, n, args.max_capa, agrupar=int(n * 0.022))
        imagen.update_layout(width=CONFIG_VISOR["ANCHO_PNG"])
        ruta_png = os.path.join(DIR_VISOR, f"visor_{args.simbolo}.png")
        exportar_png(imagen, ruta_png, CONFIG_VISOR["TIMEOUT_PNG_S"])
        print(f"✅ PNG: {ruta_png}")
        salidas.append(ruta_png)
    return salidas


if __name__ == "__main__":
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    principal()
