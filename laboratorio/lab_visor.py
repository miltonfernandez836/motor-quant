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
    "CDC_ULTIMOS": 4,            # fila 8   (con --max-capa 0 se dibujan todos)
    "STRONG_WEAK_ULTIMOS": 6,    # fila 5   (con --max-capa 0 se dibujan todos)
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
    claves = set(smc.CONFIG["CAPAS"]) | {c.clave for c in REGISTRO if c.clave}
    return res, smc.calcular_capas(res, dfs, claves)


def numerar(res, precio):
    """(vivas, mitigadas) como listas de (N, zona). Vivas = frescas y tocadas: COMPRA primero y luego VENTA,
    cada grupo por cercanía al precio (fila 25). Las mitigadas continúan la numeración."""
    def orden(z):
        return z["dir"] != "COMPRA", smc._distancia(z, precio)
    zonas = res["M15"]["zonas"]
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


def etiqueta(n, z):
    tipo = "EXT" if z["tipo"] == "Extremo" else "DEC"
    return " · ".join([f"{n} · {tipo} {z['puntaje']}/4", z["estado"]] + marcas(z))


# =====================================================================
# Vista: lo que necesitan las funciones de dibujo
# =====================================================================
class Vista:
    def __init__(self, dfs, res, elementos, n_velas, max_capa, agrupar):
        self.dfs, self.res, self.elementos, self.max_capa, self.agrupar = dfs, res, elementos, max_capa, agrupar
        self.df = dfs["M15"]
        self.m15 = res["M15"]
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
        self.vivas, self.mitigadas = numerar(res, self.precio)
        self._flechas = {True: 0, False: 0}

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
def titulo(simbolo, dfs, res, t_fin):
    sesgo = lambda tf: res[tf]["sesgo"].replace("rango", "lateral")
    dias = round(len(dfs["M15"]) * 15 / 60 / 24)
    return (f"{smc.CONFIG['ACTIVOS'][simbolo]['nombre']} M15 · {dias} días · hasta {t_fin:%Y-%m-%d %H:%M} UTC · "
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


RUTA_LIBRERIA = os.path.join(LAB, "vendor", "lightweight-charts.standalone.production.js")


def datos_visor(dfs, res, elementos, texto_titulo, max_capa=4):
    """JSON de datos que consume la página (TradingView Lightweight Charts): velas, capas y su estado.
    Las capas salen del REGISTRO tal cual (nombre, color, estado por defecto, conteo); el dibujo de cada una
    en el gráfico nuevo se migra en la Fase B."""
    df = dfs["M15"]
    v = Vista(dfs, res, elementos, len(df), max_capa, 0)
    capas = []
    for capa in REGISTRO:
        cuantos = capa.dibujar(v, Lapiz())
        if cuantos is None:                       # indicador sin implementar: la capa no aparece
            continue
        capas.append({"nombre": capa.nombre, "color": capa.color, "por_defecto": bool(capa.por_defecto),
                      "cuantos": int(cuantos)})
    return {
        "titulo": texto_titulo,
        "velas": [[int(t.timestamp()), round(float(o), 6), round(float(h), 6), round(float(l), 6), round(float(c), 6)]
                  for t, o, h, l, c in zip(df.index, df["open"], df["high"], df["low"], df["close"])],
        "vela_s": int(VELA.total_seconds()),
        "velas_iniciales": CONFIG_VISOR["VELAS_INICIALES"],
        "capas": capas,
        "reglas": LEYENDA_REGLAS,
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
 #barra button{background:#2a2a2a;color:#e0e0e0;border:1px solid #444;border-radius:3px;padding:2px 8px;
               font-size:.78rem;cursor:pointer}
 #barra button:hover{background:#3a3a3a} #barra button.act{background:#37506b;border-color:#5b86b0}
 #barra label{cursor:pointer;display:flex;align-items:center;gap:3px}
 #cuerpo{position:relative;flex:1 1 auto;min-height:0;width:100%}
 #grafico{position:absolute;inset:0}
 #capas{position:absolute;top:6px;left:8px;z-index:5;max-width:min(320px,calc(100% - 90px));max-height:calc(100% - 40px);
        overflow:auto;background:rgba(20,20,20,.92);border:1px solid #444;border-radius:4px;padding:4px 8px;
        font-size:.78rem;display:none}
 #capas.abierto{display:block}
 #capas .capa{display:flex;align-items:center;gap:5px;padding:1px 0;cursor:pointer;user-select:none;white-space:nowrap}
 #capas .tira{width:12px;height:3px;border-radius:1px;flex:none}
 #capas .ayuda{color:#888;font-size:.7rem;margin-top:3px;white-space:normal}
 #capas .reglas{color:#bbb;font-size:.72rem;margin-top:5px;border-top:1px solid #333;padding-top:3px;white-space:normal}
</style></head><body>
<div id="barra">
 <span class="tit">__TITULO__</span>
 <span class="grupo">Velas visibles:
  <button data-n="100">100</button><button data-n="200">200</button><button data-n="400">400</button>
  <button data-n="800">800</button><button data-n="0">Todas</button></span>
 <span class="grupo"><button id="ajustar">Ajustar precio</button>
  <button id="reiniciar">Reiniciar vista</button>
  <label><input type="checkbox" id="autoescala" checked>Autoescala vertical</label>
  <button id="btn-capas">Capas</button></span>
</div>
<div id="cuerpo"><div id="grafico"></div><div id="capas"></div></div>
<script>__LIBRERIA__</script>
<script>
var DATOS = __DATOS__;
var VELAS = DATOS.velas, N = VELAS.length;
var estadoCapas = {};                      // nombre -> visible (Fase B dibuja con esto)
DATOS.capas.forEach(function(c){ estadoCapas[c.nombre] = c.por_defecto; });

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
serie.setData(VELAS.map(function(v){ return {time: v[0], open: v[1], high: v[2], low: v[3], close: v[4]}; }));
var precio = chart.priceScale("right"), tiempo = chart.timeScale();
var casilla = document.getElementById("autoescala");

function margenDerecha(n){ return Math.max(14, Math.round((n || DATOS.velas_iniciales) * 0.07)); }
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
function reiniciar(){ ultimas(DATOS.velas_iniciales); }

document.querySelectorAll("button[data-n]").forEach(function(b){
  b.addEventListener("click", function(){ ultimas(Number(b.dataset.n)); });
});
document.getElementById("ajustar").addEventListener("click", ajustarPrecio);
document.getElementById("reiniciar").addEventListener("click", reiniciar);
casilla.addEventListener("change", function(){
  if (casilla.checked) precio.setAutoScale(true); else ajustarPrecio();
});
// Arrastrar o hacer doble clic en el eje de precio cambia el autoescalado: la casilla lo refleja
function sincronizarCasilla(){ casilla.checked = !!precio.options().autoScale; }
["mouseup", "touchend", "dblclick", "wheel"].forEach(function(e){
  document.getElementById("grafico").addEventListener(e, function(){ setTimeout(sincronizarCasilla, 0); });
});

// ---- Panel de capas (plegable; plegado por defecto en ventanas < 900 px) ----
var panel = document.getElementById("capas"), btnCapas = document.getElementById("btn-capas");
var filas = {};
function alCambiarCapa(nombre, visible){ /* Fase B: mostrar u ocultar el dibujo de la capa */ }
function pintarCapas(){
  DATOS.capas.forEach(function(c){ filas[c.nombre].querySelector("input").checked = estadoCapas[c.nombre]; });
}
function fijarCapa(nombre, visible){
  if (estadoCapas[nombre] === visible) return;
  estadoCapas[nombre] = visible; alCambiarCapa(nombre, visible);
}
DATOS.capas.forEach(function(c){
  var f = document.createElement("label"); f.className = "capa";
  f.innerHTML = '<input type="checkbox"><span class="tira" style="background:' + c.color + '"></span><span></span>';
  f.querySelector("span:last-child").textContent = c.nombre + " (" + c.cuantos + ")";
  f.querySelector("input").addEventListener("change", function(e){ fijarCapa(c.nombre, e.target.checked); });
  f.addEventListener("dblclick", function(e){                 // doble clic = aislar; otra vez = estado por defecto
    e.preventDefault();
    var solo = DATOS.capas.every(function(o){ return estadoCapas[o.nombre] === (o.nombre === c.nombre); });
    DATOS.capas.forEach(function(o){ fijarCapa(o.nombre, solo ? o.por_defecto : o.nombre === c.nombre); });
    pintarCapas();
  });
  filas[c.nombre] = f; panel.appendChild(f);
});
var ayuda = document.createElement("div"); ayuda.className = "ayuda";
ayuda.textContent = "Doble clic en una capa = aislarla (otra vez, estado por defecto)."; panel.appendChild(ayuda);
var reglas = document.createElement("div"); reglas.className = "reglas"; reglas.innerHTML = DATOS.reglas; panel.appendChild(reglas);
pintarCapas();
function alternarPanel(abrir){
  panel.classList.toggle("abierto", abrir); btnCapas.classList.toggle("act", abrir);
}
btnCapas.addEventListener("click", function(){ alternarPanel(!panel.classList.contains("abierto")); });
alternarPanel(window.innerWidth >= 900);

reiniciar();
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
    ap.add_argument("--max-capa", type=int, default=smc.CONFIG["CAPA_MAX_ELEMENTOS"],
                    help="elementos por capa opcional, los más cercanos al precio (0 = sin tope)")
    args = ap.parse_args(argv)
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
    os.makedirs(DIR_VISOR, exist_ok=True)
    datos = datos_visor(dfs, res, elementos, texto, args.max_capa)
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
