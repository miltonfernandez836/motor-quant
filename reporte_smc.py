"""Reporte SMC "lite" (BOOM500, BOOM1000, V75 con --simbolo): zonas vivas como fichas + gráfico M15 + Telegram.

Cada corrida baja una ventana corta (datos_smc), recalcula todo desde cero (smc_nucleo)
y no guarda datos. Variables de entorno: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, DERIV_TOKEN.

Uso:
    python reporte_smc.py --dry-run                      # no envía; guarda PNG y HTML
    python reporte_smc.py --dry-run --capas fvg,eqhl     # capas opcionales (también: variable SMC_CAPAS)
    python reporte_smc.py --velas-grafico 400
"""
import argparse
import asyncio
import copy
import os
import sys
import threading

import pandas as pd
import plotly.graph_objects as go
import requests

import smc_nucleo as smc
from datos_smc import ErrorDescarga, cargar_cache, descargar_todo, guardar_cache

SIMBOLO = "BOOM500"
NOMBRE_ACTIVO = smc.CONFIG["ACTIVOS"][SIMBOLO]["nombre"]   # nombre por defecto de las funciones de presentación
LIMITE_CAPTION = 1024           # máximo de texto de una foto en Telegram
FIN_MENSAJE = "No es señal de entrada."
VELA_S = 900

# Capas opcionales cuya lógica ya está implementada (Fase 1: ninguna)
CAPAS_IMPLEMENTADAS = {"fvg", "eqhl", "irl_erl", "albercas", "inducement", "smt"}   # Fase 2 (apagadas por defecto)
NOMBRE_CAPA = {"fvg": "FVG", "eqhl": "EQH/EQL", "irl_erl": "IRL / ERL", "albercas": "Albercas D1/W1",
               "inducement": "Inducement", "smt": "SMT"}
COLOR_CAPA = {"fvg": "#4fc3f7", "eqhl": "#ffcc80", "irl_erl": "#4dd0e1", "albercas": "#aed581",
              "inducement": "#f48fb1", "smt": "#ffeb3b"}

COLOR = {  # (relleno, borde)
    "COMPRA": ("rgba(38,166,154,0.22)", "rgba(38,166,154,0.95)"),
    "VENTA": ("rgba(239,83,80,0.22)", "rgba(239,83,80,0.95)"),
}


# =====================================================================
# Mensaje (imagen + texto como caption, máx. 1024 caracteres)
# =====================================================================
MESES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")
FLECHA = {"alcista": "↑", "bajista": "↓"}          # 'rango' (u otro) -> ↔
LEYENDA = "R1 barrió liquidez · R2 rompió con cuerpo · R3 retroceso interno · R4 sin mitigar"
LEYENDA_GRAFICO = (LEYENDA + "<br>Pastilla «1·R2» = zona 1, regla R2 · RSI = sobreventa/sobrecompra en la vela del OB"
                   " · DIV = divergencia RSI · FVG = hueco de precio junto al OB")
GRUPO_REGLAS = "Reglas R1–R4"


def encabezado_sesgo(res):
    return f"H4: {res['H4']['sesgo']} | H1: {res['H1']['sesgo']}"


def marcas(z):
    """Confluencias de la zona (no filtran ni puntúan)."""
    return [nombre for nombre, hay in (("RSI", z["rsi_extremo"]), ("DIV", z["div_rsi"]),
                                       ("FVG", z["fvg"] is not None)) if hay]


def etiqueta_corta(n, z):
    return " · ".join([f"{n} · {'EXT' if z['tipo'] == 'Extremo' else 'DEC'} {z['puntaje']}/4"] + marcas(z))


def linea_zona(n, z):
    """N · bajo–alto · tipo · X/4 · falla R# (solo las que fallan) · marcas [· premium/descuento/fuera TR]."""
    fallan = [r for r, ok in (("R1", z["r1"]), ("R2", z["r2"]), ("R3", z["r3"]),
                              ("R4", z["estado"] != "mitigada")) if not ok]
    partes = [str(n), f"{z['bajo']:.0f}–{z['alto']:.0f}", z["tipo"], f"{z['puntaje']}/4"]
    if fallan:
        partes.append("falla " + " ".join(fallan))
    partes += marcas(z)
    pos = z.get("pos_tr")
    if pos is not None:
        partes.append("fuera TR" if pos < 0 or pos > 100 else ("descuento" if pos < 50 else "premium"))
    return " · ".join(partes)


def linea_fuera(fuera):
    """Las 2 zonas H1/H4 fuera del gráfico más cercanas al precio y '+N más'."""
    if not fuera:
        return ""
    partes = [f"{f['tf']} {f['dir'].lower()} {(f['alto'] if not f['arriba'] else f['bajo']):.0f} "
              f"({f['dist_pct']:+.1f}%)" for f in fuera[:2]]
    if len(fuera) > 2:
        partes.append(f"+{len(fuera) - 2} más")
    return "Fuera del gráfico: " + " · ".join(partes)


def armar_mensaje(res, cands, precio, hora, fuera=(), nombre=NOMBRE_ACTIVO):
    """Texto del caption. 'cands' ya viene en el orden de numeración (el mismo del gráfico):
    COMPRA primero y luego VENTA, cada una por cercanía. Si pasa de 1024 caracteres se recorta
    primero la línea de zonas fuera del gráfico; las fichas nunca se recortan."""
    sesgo = lambda tf: FLECHA.get(res[tf]["sesgo"], "↔")
    cab = [f"📊 {nombre} M15 · {hora.day} {MESES[hora.month - 1]} {hora:%H:%M} · Precio {precio:.0f}",
           f"Sesgo: H4 {sesgo('H4')} · H1 {sesgo('H1')}"]
    bloques = []
    for dir_, icono in (("COMPRA", "🟢"), ("VENTA", "🔴")):
        zs = [(n, z) for n, z in enumerate(cands, 1) if z["dir"] == dir_]
        if zs:
            contra = any(z["contra"] for _, z in zs)
            bloques.append([f"{icono} {dir_} " + ("(⚠ contra sesgo)" if contra else "(a favor del sesgo)")]
                           + [linea_zona(n, z) for n, z in zs])
    if not bloques:
        bloques.append(["Sin zonas vivas (frescas o tocadas) por ahora."])

    def armar(con_fuera):
        secciones = ["\n".join(cab)] + ["\n".join(b) for b in bloques] + [LEYENDA]
        if con_fuera and fuera:
            secciones.append(linea_fuera(fuera))
        secciones.append(FIN_MENSAJE)
        return "\n\n".join(secciones)

    texto = armar(True)
    return texto if len(texto) <= LIMITE_CAPTION else armar(False)


# =====================================================================
# Gráfico
# =====================================================================
def _x(index, i):
    return index[i].strftime("%Y-%m-%d %H:%M:%S")


def _rect(x0, x1, y0, y1):
    return [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]


class Capas:
    """Cada capa = un grupo de leyenda de Plotly (se enciende/apaga con un clic)."""

    def __init__(self, fig):
        self.fig = fig
        self.grupos = {}

    def registrar(self, nombre, color, visible=True):
        """Entrada de leyenda del grupo (siempre existe, aunque no tenga dibujos)."""
        if nombre in self.grupos:
            return
        self.grupos[nombre] = color
        self.fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines", name=nombre, legendgroup=nombre,
            showlegend=True, line=dict(color=color, width=3),
            visible=True if visible else "legendonly", hoverinfo="skip"))

    def trazo(self, nombre, **kw):
        kw.setdefault("hoverinfo", "skip")
        self.fig.add_trace(go.Scatter(legendgroup=nombre, showlegend=False, **kw))


def rango_eje_y(df15, n_velas, cands=()):
    """Rango del eje Y = velas visibles + todas las zonas M15 dibujadas, con un margen del 1%.
    Las zonas H1/H4 lejanas NO lo estiran (van como flecha en el borde)."""
    vis = df15.iloc[-n_velas:]
    ymin = min([float(vis["low"].min())] + [z["bajo"] for z in cands])
    ymax = max([float(vis["high"].max())] + [z["alto"] for z in cands])
    pad = (ymax - ymin) * 0.01
    return [ymin - pad, ymax + pad]


def _dibujar_reglas(capas, df15, index, i0, cands, rango_y, rotulos_ocupados=()):
    """Pastillas R1-R4 de las zonas dibujadas, cada una donde ocurre: R1 en la vela del barrido (con una línea
    desde el pivote barrido), R2 en la vela de la ruptura, R3 en el pivote menor y R4 al final de la zona.
    Solo las reglas cumplidas; si el lugar es anterior a la ventana visible, esa pastilla no se dibuja.
    'rotulos_ocupados' = textos ya puestos, como (vela_ini, vela_fin, y_min, y_max): las pastillas los esquivan."""
    h = df15["high"].to_numpy(float)
    l = df15["low"].to_numpy(float)
    N = len(index)
    span = rango_y[1] - rango_y[0]
    alto_px = span * 0.04                                   # alto de una pastilla en unidades de precio
    ancho_velas = max(3, int(round((N - i0 + 8) * 0.022)))  # ancho de una pastilla en velas
    ocupados = list(rotulos_ocupados)

    def x_de(i):   # admite posiciones a la derecha de la última vela (margen del gráfico)
        return (index[min(i, N - 1)] + pd.Timedelta(seconds=VELA_S * max(0, i - N + 1))).strftime("%Y-%m-%d %H:%M:%S")

    def caja(i, y):
        return i - ancho_velas / 2, i + ancho_velas / 2, y - alto_px / 2, y + alto_px / 2

    def libre(i, y):
        a0, a1, b0, b1 = caja(i, y)
        return all(a1 <= c0 or a0 >= c1 or b1 <= d0 or b0 >= d1 for c0, c1, d0, d1 in ocupados)

    def lugar_r4(z):
        """Al final de la zona; si está ocupado, más a la izquierda (sin salir de la zona) o algo arriba/abajo."""
        ini = max(z["idx_ob"], i0) + ancho_velas
        for k in (0, -1, 1, -2, 2, -3, 3):
            for i in range(N + 2, ini - 1, -ancho_velas):
                if libre(i, z["medio"] + k * alto_px):
                    return i, z["medio"] + k * alto_px
        return N + 2, z["medio"]

    y_baja, y_sube = rango_y[0] + alto_px / 2, rango_y[1] - alto_px / 2
    huecos = sorted(((dx, dy) for dx in range(-4, 5) for dy in range(-5, 6)), key=lambda p: (abs(p[0]) * 1.3 + abs(p[1])))

    def cerca(i, y, lado):
        """Hueco libre más cercano a (i, y), dentro del eje; a igual distancia prefiere alejarse hacia 'lado'."""
        base = min(max(y, y_baja), y_sube)
        for dx, dy in sorted(huecos, key=lambda p: (abs(p[0]) * 1.3 + abs(p[1]), p[1] * lado < 0)):
            j, v = i + dx * ancho_velas, base + dy * alto_px
            if y_baja <= v <= y_sube and i0 <= j <= N + 5 and libre(j, v):
                return j, v
        return i, base

    def pastilla(n, regla, i, y, color):
        ocupados.append(caja(i, y))
        capas.trazo(GRUPO_REGLAS, x=[x_de(i)], y=[y], mode="markers+text", text=[f"{n}·{regla}"],
                    textposition="middle center", textfont=dict(size=9, color="white"), cliponaxis=False,
                    marker=dict(symbol="square", size=23, color=color, line=dict(color="white", width=1)))

    for n, z in enumerate(cands, 1):
        compra = z["signo"] == 1
        color = "#00796b" if compra else "#c62828"
        fuera = -1 if compra else 1                          # hacia dónde queda "fuera" de la zona
        lg = z["r1_lg"]
        if z["r1"] and lg is not None and lg["idx"] >= i0:
            capas.trazo(GRUPO_REGLAS, x=[x_de(max(lg["idx_nivel"], i0)), x_de(lg["idx"])],
                        y=[lg["nivel"], lg["nivel"]], mode="lines", line=dict(color="white", width=1.2))
            extremo = l[lg["idx"]] if compra else h[lg["idx"]]
            pastilla(n, "R1", *cerca(lg["idx"], extremo + fuera * alto_px * 0.7, fuera), color)
        t = z["idx_creacion"]
        if z["r2"] and t >= i0:
            extremo = h[t] if compra else l[t]
            pastilla(n, "R2", *cerca(t, extremo - fuera * alto_px * 0.7, -fuera), color)
        piv = z["r3_pivote"]
        if z["r3"] and piv is not None and piv["idx"] >= i0:
            lado = 1 if piv["tipo"] == "alto" else -1
            pastilla(n, "R3", *cerca(piv["idx"], piv["precio"] + lado * alto_px * 0.7, lado), color)
        if z["estado"] != "mitigada":
            pastilla(n, "R4", *lugar_r4(z), color)


def construir_figura(df15, res, cands, n_velas, activas, fuera=(), nombre=NOMBRE_ACTIVO, extra=None):
    m15 = res["M15"]
    index = m15["index"]
    n_tot = len(index)
    i0 = max(0, n_tot - n_velas)
    vis = df15.iloc[i0:]
    xs = [_x(index, i) for i in range(i0, n_tot)]
    x_izq = xs[0]
    x_der = (index[-1] + pd.Timedelta(seconds=VELA_S * 8)).strftime("%Y-%m-%d %H:%M:%S")
    rango_y = rango_eje_y(df15, n_velas, cands)

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=xs, open=vis["open"], high=vis["high"], low=vis["low"], close=vis["close"],
        name=nombre, showlegend=False,
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    capas = Capas(fig)

    # Orden de la leyenda: capas del núcleo siempre activas
    capas.registrar("OB Extremo", "#26a69a")
    capas.registrar("OB Decisional", "#80cbc4")
    capas.registrar(GRUPO_REGLAS, "#eeeeee")
    capas.registrar("TR de trabajo + 50%", "#ffd54f")
    capas.registrar("TR en formación", "#bcaaa4")
    capas.registrar("Strong/Weak points", "#ba68c8")
    capas.registrar("CDC", "#ff9800")
    capas.registrar("Franjas H1", "#90a4ae")
    capas.registrar("Franjas H4", "#78909c")

    # --- Franjas de fondo H1 / H4 (zonas vivas que tocan el rango visible del eje Y)
    precio = float(df15["close"].iloc[-1])
    rotulos = []   # (y, tf, texto) de las franjas: se separan verticalmente al final
    for tf in ("H4", "H1"):
        r = res[tf]
        grupo = f"Franjas {tf}"
        for z in smc.candidatas(r, precio, 10**6):
            if z["alto"] < rango_y[0] or z["bajo"] > rango_y[1]:
                continue
            xr, yr = _rect(x_izq, x_der, z["bajo"], z["alto"])
            capas.trazo(grupo, x=xr, y=yr, mode="lines", fill="toself",
                        fillcolor="rgba(144,164,174,0.10)" if tf == "H1" else "rgba(120,144,156,0.14)",
                        line=dict(color="rgba(144,164,174,0.35)", width=1, dash="dot"))
            rotulos.append((z["alto"], tf, f"{tf} {'EXT' if z['tipo'] == 'Extremo' else 'DEC'} {z['dir'][0]}"))


    # --- Flechas en el borde del gráfico: zonas H1/H4 vivas fuera del eje (el eje no se estira)
    span = rango_y[1] - rango_y[0]
    ys_flechas = []   # posiciones fijas de las etiquetas de flecha (también cuentan para la separación)
    x_flecha = (index[-1] + pd.Timedelta(seconds=VELA_S * 5)).strftime("%Y-%m-%d %H:%M:%S")
    for arriba in (True, False):
        for k, f in enumerate([f for f in fuera if f["arriba"] == arriba]):
            y = rango_y[1] - span * (0.03 + 0.035 * k) if arriba else rango_y[0] + span * (0.03 + 0.035 * k)
            ys_flechas.append(y)
            capas.trazo(f"Franjas {f['tf']}", x=[x_flecha], y=[y], mode="markers+text",
                        marker=dict(symbol="triangle-up" if arriba else "triangle-down", size=11,
                                    color="#cfd8dc"),
                        text=[f"{f['tf']} {f['bajo']:.0f}-{f['alto']:.0f} ({f['dist_pct']:+.1f}%)"],
                        textposition="middle left", textfont=dict(size=10, color="#cfd8dc"))

    # Etiquetas H1/H4 del borde derecho: separación vertical mínima entre ellas y respecto a las flechas
    sep = span * 0.03
    puestas = list(ys_flechas)
    for y, tf, texto in sorted(rotulos):
        paso = sep if y < (rango_y[0] + rango_y[1]) / 2 else -sep   # se aleja hacia el centro del gráfico
        while any(abs(y - q) < sep for q in puestas):
            y += paso
        puestas.append(y)
        capas.trazo(f"Franjas {tf}", x=[x_der], y=[y], mode="text", textposition="top left",
                    text=[texto], textfont=dict(size=10, color="#b0bec5"), cliponaxis=False)

    # --- Último TR de trabajo ya cerrado (si cerró dentro de la ventana): atenuado, hasta su vela de cierre
    cerrados = [x for x in m15["trs"] if x["estado"] == "establecido" and x["idx_fin"] >= i0]
    if cerrados:
        x_tr = cerrados[-1]
        xa, xb = _x(index, max(x_tr["idx_ancla"], i0)), _x(index, x_tr["idx_fin"])
        medio = (x_tr["alto"] + x_tr["bajo"]) / 2
        xr, yr = _rect(xa, xb, x_tr["bajo"], x_tr["alto"])
        capas.trazo("TR de trabajo + 50%", x=xr, y=yr, mode="lines", name="TR cerrado",
                    line=dict(color="rgba(255,213,79,0.25)", width=1))
        capas.trazo("TR de trabajo + 50%", x=[xa, xb], y=[medio, medio], mode="lines", name="TR cerrado 50%",
                    line=dict(color="rgba(255,213,79,0.3)", width=1, dash="dash"))
        capas.trazo("TR de trabajo + 50%", x=[xb], y=[x_tr["alto"]], mode="text", textposition="top left",
                    text=["TR cerrado"], textfont=dict(size=9, color="rgba(255,213,79,0.6)"))

    # --- TR de trabajo (vigente y establecido por un CDC): sigue al precio; su 50% separa premium de descuento
    tr = m15["tr_trabajo"]
    if tr is not None and tr["alto"] > tr["bajo"]:
        xa = _x(index, max(tr["idx_ancla"], i0))
        medio = (tr["alto"] + tr["bajo"]) / 2
        xr, yr = _rect(xa, x_der, tr["bajo"], tr["alto"])
        capas.trazo("TR de trabajo + 50%", x=xr, y=yr, mode="lines",
                    line=dict(color="rgba(255,213,79,0.55)", width=1))
        capas.trazo("TR de trabajo + 50%", x=[xa, x_der], y=[medio, medio], mode="lines",
                    line=dict(color="rgba(255,213,79,0.9)", width=1, dash="dash"))
        capas.trazo("TR de trabajo + 50%", x=[x_der], y=[medio], mode="text", textposition="top left",
                    text=[f"TR de trabajo {'alcista' if tr['dir'] == 1 else 'bajista'} · 50%"],
                    textfont=dict(size=10, color="#ffd54f"))

    # --- TR en formación: aparte, línea fina y etiqueta propia
    trf = m15["tr_formacion"]
    if trf is not None and trf["alto"] > trf["bajo"]:
        xa = _x(index, max(trf["idx_ancla"], i0))
        xr, yr = _rect(xa, x_der, trf["bajo"], trf["alto"])
        capas.trazo("TR en formación", x=xr, y=yr, mode="lines",
                    line=dict(color="rgba(188,170,164,0.6)", width=0.6, dash="dot"))
        capas.trazo("TR en formación", x=[x_der], y=[trf["bajo"]], mode="text", textposition="bottom left",
                    text=[f"TR {'alcista' if trf['dir'] == 1 else 'bajista'} en formación"],
                    textfont=dict(size=9, color="#bcaaa4"))

    # --- Strong / weak points (los más recientes visibles)
    visibles = [p for p in m15["puntos"] if p["idx"] >= i0][-6:]
    nombres = {"strong_low": "Strong L", "strong_high": "Strong H",
               "weak_high": "Weak H", "weak_low": "Weak L"}
    if visibles:
        capas.trazo("Strong/Weak points",
                    x=[_x(index, p["idx"]) for p in visibles], y=[p["precio"] for p in visibles],
                    mode="markers+text", text=[nombres[p["tipo"]] for p in visibles],
                    textposition=["bottom center" if p["tipo"].endswith("low") else "top center" for p in visibles],
                    marker=dict(symbol=["diamond" if p["tipo"].startswith("strong") else "diamond-open"
                                        for p in visibles], size=9, color="#ba68c8"),
                    textfont=dict(size=10, color="#ce93d8"))

    # --- CDC
    for e in [e for e in m15["eventos"] if e["tipo"] == "CDC" and e["idx"] >= i0][-4:]:
        capas.trazo("CDC", x=[_x(index, max(e["idx_nivel"], i0)), _x(index, e["idx"])],
                    y=[e["nivel"], e["nivel"]], mode="lines+text", text=["", "CDC"],
                    textposition="top left", line=dict(color="#ff9800", width=1.5, dash="dashdot"),
                    textfont=dict(size=11, color="#ffb74d"))

    # --- Zonas vivas M15 (rectángulos desde la vela del OB hasta el borde derecho)
    velas_por_px = (n_tot - i0 + 8) / 1320.0                          # ancho útil del gráfico: 1320 px
    # textos ya colocados, para que las pastillas no los tapen: flechas, franjas y (abajo) etiquetas de zona
    ocupados = [(n_tot + 6 - 175 * velas_por_px, n_tot + 7, y - span * 0.018, y + span * 0.018) for y in ys_flechas]
    ocupados += [(n_tot + 7 - 60 * velas_por_px, n_tot + 7, y, y + span * 0.025) for y in puestas[len(ys_flechas):]]
    for n, z in enumerate(cands, 1):
        grupo = f"OB {z['tipo']}"
        relleno, borde = COLOR[z["dir"]]
        nacio_antes = z["idx_ob"] < i0
        xa = _x(index, max(z["idx_ob"], i0))
        xr, yr = _rect(xa, x_der, z["bajo"], z["alto"])
        capas.trazo(grupo, x=xr, y=yr, mode="lines", fill="toself", fillcolor=relleno,
                    line=dict(color=borde, width=1.5, dash="solid" if z["tipo"] == "Extremo" else "dash"))
        capas.trazo(grupo, x=[xa, x_der], y=[z["medio"], z["medio"]], mode="lines",
                    line=dict(color=borde, width=0.8, dash="dot"))
        texto = etiqueta_corta(n, z)
        if nacio_antes:   # nació antes de la ventana visible: se indica su fecha de origen
            texto += f" · desde {index[z['idx_ob']].strftime('%d/%m %H:%M')}"
        # Si la zona empieza cerca del borde derecho, la etiqueta va hacia la izquierda (no se corta)
        cerca_borde = (z["idx_ob"] - i0) / max(1, n_tot - i0 + 8) > 0.8
        x_ini, ancho = max(z["idx_ob"], i0), len(texto) * 7.0 * velas_por_px
        ocupados.append((x_ini - ancho if cerca_borde else x_ini, x_ini if cerca_borde else x_ini + ancho,
                         z["alto"], z["alto"] + span * 0.032))
        capas.trazo(grupo, x=[xa], y=[z["alto"]], mode="text", text=[texto], cliponaxis=False,
                    textposition="top left" if cerca_borde else "top right",
                    textfont=dict(size=12, color="white"))

    _dibujar_reglas(capas, df15, index, i0, cands, rango_y, ocupados)

    # --- Capas opcionales de la Fase 2 (apagadas por defecto; solo dibujo). 'extra' = elementos ya elegidos
    extra = extra or {}
    for clave in [c for c in NOMBRE_CAPA if c in activas]:
        capas.registrar(NOMBRE_CAPA[clave], COLOR_CAPA[clave])
    _dibujar_capas(capas, df15, index, i0, x_izq, x_der, extra, cands)

    fig.update_layout(
        title=f"{nombre} M15 | {encabezado_sesgo(res)}",
        template="plotly_dark", width=1400, height=800, xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=30, t=90, b=95),
        legend=dict(orientation="h", y=1.07, x=0, groupclick="togglegroup"),
        xaxis=dict(range=[x_izq, x_der]), yaxis=dict(range=rango_y))
    fig.add_annotation(xref="paper", yref="paper", x=0, y=0, yshift=-48, xanchor="left", yanchor="top",
                       showarrow=False, align="left", text=LEYENDA_GRAFICO, font=dict(size=11, color="#e0e0e0"))
    return fig


def _dibujar_capas(capas, df15, index, i0, x_izq, x_der, extra, cands):
    """Dibuja las capas de la Fase 2 que vengan en 'extra' (cada una es un grupo de leyenda)."""
    def x_desde(i):
        return _x(index, max(i, i0))

    for e in extra.get("fvg", []):
        g, col = NOMBRE_CAPA["fvg"], COLOR_CAPA["fvg"]
        relleno = "rgba(79,195,247,0.16)" if e["dir"] == 1 else "rgba(255,171,145,0.16)"
        borde = col if e["dir"] == 1 else "#ffab91"
        xr, yr = _rect(x_desde(e["idx_ini"]), x_der, e["bajo"], e["alto"])
        capas.trazo(g, x=xr, y=yr, mode="lines", fill="toself", fillcolor=relleno, line=dict(color=borde, width=0.8))
        capas.trazo(g, x=[x_der], y=[e["alto"]], mode="text", textposition="top left", cliponaxis=False,
                    text=[f"FVG {'↑' if e['dir'] == 1 else '↓'} {e['estado']} {e['pct_relleno'] * 100:.0f}%"],
                    textfont=dict(size=9, color=borde))

    for e in extra.get("eqhl", []):
        g, col = NOMBRE_CAPA["eqhl"], COLOR_CAPA["eqhl"]
        capas.trazo(g, x=[x_desde(e["idx1"]), x_der], y=[e["alto"], e["alto"]], mode="lines+text",
                    text=["", f"{e['tipo']} {e['alto']:.0f}"], textposition="top left", cliponaxis=False,
                    line=dict(color=col, width=1, dash="dot"), textfont=dict(size=9, color=col))

    for e in extra.get("irl_erl", []):
        g = NOMBRE_CAPA["irl_erl"]
        irl = e["clase"] == "IRL"
        col = "#4dd0e1" if irl else "#e0e0e0"
        capas.trazo(g, x=[x_desde(e["idx"]), x_der], y=[e["alto"], e["alto"]], mode="lines+text",
                    text=["", f"{e['clase']} {e['alto']:.0f}"], textposition="top left", cliponaxis=False,
                    line=dict(color=col, width=0.8 if irl else 1.2, dash="dot" if irl else "dash"),
                    textfont=dict(size=9, color=col))

    for e in extra.get("albercas", []):
        g, col = NOMBRE_CAPA["albercas"], COLOR_CAPA["albercas"]
        capas.trazo(g, x=[x_desde(e["idx_desde"]), x_der], y=[e["alto"], e["alto"]], mode="lines+text",
                    text=["", f"{e['nombre']} {e['alto']:.0f} ({'barrido' if e['barrido'] else 'sin barrer'})"],
                    textposition="top left", cliponaxis=False,
                    line=dict(color=col, width=1.2, dash="dash"), textfont=dict(size=9, color=col))

    for e in extra.get("inducement", []):
        g, col = NOMBRE_CAPA["inducement"], COLOR_CAPA["inducement"]
        x_piv = max(e["t_pivote"].strftime("%Y-%m-%d %H:%M:%S"), x_izq)
        capas.trazo(g, x=[x_piv, _x(index, e["idx_lg"])], y=[e["alto"], e["alto"]], mode="lines",
                    line=dict(color=col, width=0.8, dash="dot"))
        capas.trazo(g, x=[_x(index, e["idx_lg"])], y=[e["alto"]], mode="markers+text",
                    text=[f"Inducement {e['clase']}"], textposition="top center" if e["tipo"] == "alto" else "bottom center",
                    marker=dict(symbol="x", size=9, color=col), textfont=dict(size=9, color=col), cliponaxis=False)

    for e in extra.get("smt", []):
        g, col = NOMBRE_CAPA["smt"], COLOR_CAPA["smt"]
        z = next((z for z in cands if z["id"] == e["id"]), None)
        if z is not None:
            capas.trazo(g, x=[x_desde(z["idx_ob"])], y=[z["bajo"]], mode="markers+text", text=["SMT"],
                        textposition="bottom right", marker=dict(symbol="star", size=11, color=col),
                        textfont=dict(size=10, color=col), cliponaxis=False)


# =====================================================================
# Telegram
# =====================================================================
def enviar_telegram(token, chat_id, ruta_png, mensaje):
    """Un único mensaje: la foto con el texto como pie (máx. 1024 caracteres)."""
    with open(ruta_png, "rb") as foto:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto", timeout=60,
                          files={"photo": foto}, data={"chat_id": chat_id, "caption": mensaje})
    if r.status_code != 200:
        print(f"❌ Error al enviar la foto: {r.text}")
        return False
    return True


# =====================================================================
# Orquestación
# =====================================================================
class ErrorReporte(RuntimeError):
    """Fallo del reporte con motivo legible: se avisa a Telegram y el proceso termina con código 1."""


_AVISADO = threading.Event()   # evita avisar dos veces (camino amable + watchdog)


def _sin_secretos(texto, *secretos):
    for s in secretos:
        if s:
            texto = texto.replace(s, "***")
    return texto


def notificar_error(motivo, token, chat_id, dry_run=False, timeout_http=10, nombre=NOMBRE_ACTIVO):
    """Mensaje corto a Telegram con el motivo del fallo (mejor esfuerzo). True si se envió."""
    _AVISADO.set()
    texto = f"⚠️ Reporte SMC {nombre} falló: {_sin_secretos(str(motivo), token, chat_id)}"[:400]
    print(texto, flush=True)
    if dry_run:
        print("(--dry-run: no se avisa a Telegram)", flush=True)
        return False
    if not (token and chat_id):
        print("(sin TELEGRAM_TOKEN / TELEGRAM_CHAT_ID: no se puede avisar)", flush=True)
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=timeout_http,
                          data={"chat_id": chat_id, "text": texto})
        return r.status_code == 200
    except Exception as e:
        print(f"(no se pudo avisar a Telegram: {_sin_secretos(repr(e), token, chat_id)})", flush=True)
        return False


def leer_argumentos(argv=None):
    ap = argparse.ArgumentParser(description="Reporte SMC lite")
    ap.add_argument("--dry-run", action="store_true",
                    help="no envía a Telegram; guarda PNG y HTML en local (y usa/crea la caché de velas)")
    ap.add_argument("--capas", default="", help="capas opcionales separadas por coma")
    ap.add_argument("--velas-grafico", type=int, default=400)
    ap.add_argument("--simbolo", default=SIMBOLO, choices=list(smc.CONFIG["ACTIVOS"]),
                    help="activo de CONFIG[\"ACTIVOS\"] (por defecto BOOM500)")
    ap.add_argument("--modo-largo", action="store_true",
                    help="8 reintentos (20 s x intento) y timeout global de 540 s, en vez del perfil de producción")
    ap.add_argument("--sin-cache", action="store_true",
                    help="con --dry-run: ignora la caché y vuelve a descargar")
    return ap.parse_args(argv)


def configurar_capas(texto, texto_entorno=""):
    """Capas pedidas por --capas (texto) y por la variable SMC_CAPAS (texto_entorno), misma sintaxis
    'a,b'. Una capa desconocida en --capas es un error; en la variable solo se avisa y se ignora
    (un error de tipeo en la variable de GitHub no debe tumbar el reporte)."""
    cfg = copy.deepcopy(smc.CONFIG)
    pedidas = {c.strip() for c in texto.split(",") if c.strip()}
    desconocidas = pedidas - set(cfg["CAPAS"])
    if desconocidas:
        print(f"❌ Capas desconocidas: {sorted(desconocidas)}. Disponibles: {sorted(cfg['CAPAS'])}")
        sys.exit(2)
    del_entorno = {c.strip() for c in texto_entorno.split(",") if c.strip()}
    if del_entorno - set(cfg["CAPAS"]):
        print(f"⚠️ SMC_CAPAS tiene capas desconocidas, se ignoran: {sorted(del_entorno - set(cfg['CAPAS']))}")
    pedidas |= del_entorno & set(cfg["CAPAS"])
    for c in pedidas:
        cfg["CAPAS"][c] = True
        if c not in CAPAS_IMPLEMENTADAS:
            print(f"ℹ️ La capa '{c}' existe en CONFIG pero su lógica llega en una fase posterior; se ignora.")
    return cfg, pedidas


def exportar_png(fig, ruta, timeout_s):
    """Exporta el PNG en un hilo daemon con tope: kaleido puede colgarse sin lanzar ningún error."""
    resultado = {}

    def _trabajo():
        try:
            fig.write_image(ruta)
        except BaseException as e:
            resultado["error"] = e

    hilo = threading.Thread(target=_trabajo, daemon=True)
    hilo.start()
    hilo.join(timeout_s)
    if hilo.is_alive():
        raise ErrorReporte(f"kaleido no respondió (más de {timeout_s:.0f} s exportando el PNG)")
    if "error" in resultado:
        raise ErrorReporte(f"no se pudo generar el PNG (¿kaleido?): {resultado['error']!r}") from resultado["error"]


def perfil_de_red(cfg, args):
    return cfg["RED_LARGO"] if args.modo_largo else cfg["RED"]


async def obtener_datos(args, cfg, red, progreso):
    """Velas de las 4 temporalidades. Con --dry-run reutiliza la caché (< 1 h) y guarda la descarga."""
    if args.dry_run and not args.sin_cache:
        c = cargar_cache(cfg["ACTIVOS"][args.simbolo]["cache"], max_edad_s=cfg["CACHE_MAX_EDAD_S"])
        if c:
            print(f"♻️ --dry-run: uso las velas en caché ({c[1] / 60:.0f} min de antigüedad); "
                  f"--sin-cache fuerza una descarga nueva.")
            return c[0]
    activo = cfg["ACTIVOS"][args.simbolo]
    datos = await descargar_todo(activo["codigo"], red=red, progreso=progreso)
    if args.dry_run:
        try:
            guardar_cache(activo["cache"], datos)
        except OSError as e:
            print(f"⚠️ No se pudo guardar la caché: {e!r}")
    return datos


async def principal(args, cfg, activas, red, progreso, token, chat_id):
    if os.getenv("DERIV_TOKEN"):
        print("🕵️ DERIV_TOKEN detectado (el endpoint público no lo necesita).")
    if not args.dry_run and not (token and chat_id):
        raise ErrorReporte("faltan TELEGRAM_TOKEN / TELEGRAM_CHAT_ID (usa --dry-run para probar sin enviar)")

    activo = cfg["ACTIVOS"][args.simbolo]
    activo_nombre = activo["nombre"]
    datos = await obtener_datos(args, cfg, red, progreso)

    print("🧠 Calculando estructura, zonas y liquidez...")
    res = smc.analizar(datos, cfg)
    df15 = datos["M15"]
    precio = float(df15["close"].iloc[-1])
    # Numeración N (mensaje y gráfico): COMPRA primero y VENTA después, cada una por cercanía al precio
    cands = sorted(smc.candidatas(res["M15"], precio, sin_solape=True),
                   key=lambda z: (z["dir"] != "COMPRA", smc._distancia(z, precio)))
    y_min, y_max = rango_eje_y(df15, args.velas_grafico, cands)
    fuera = smc.zonas_fuera_de_rango(res, precio, y_min, y_max, k=cfg["MAX_FUERA_RANGO"])
    mensaje = armar_mensaje(res, cands, precio, df15.index[-1], fuera, activo_nombre)
    print("\n" + mensaje + "\n")
    print(f"(precio actual {precio:.2f} | zonas M15 totales {len(res['M15']['zonas'])} | "
          f"candidatas {len(cands)} | H1/H4 fuera del eje {len(fuera)})")

    extra = {}
    if activas & CAPAS_IMPLEMENTADAS:   # capas de la Fase 2: solo dibujo, no tocan fichas ni mensaje
        crudo = smc.calcular_capas(res, datos, activas & CAPAS_IMPLEMENTADAS, cfg)
        ids_dibujadas = {z["id"] for z in cands}
        crudo["smt"] = [e for e in crudo.get("smt", []) if e["id"] in ids_dibujadas]
        desde = max(0, len(df15) - args.velas_grafico)
        extra = {k: smc.seleccionar_capa(v, precio, y_min, y_max, desde, cfg["CAPA_MAX_ELEMENTOS"])
                 for k, v in crudo.items()}
        print("🧩 Capas activas: " + ", ".join(f"{NOMBRE_CAPA[k]} ({len(v)})" for k, v in extra.items()))
    fig = construir_figura(df15, res, cands, args.velas_grafico, activas, fuera, activo_nombre, extra)
    ruta_png = activo["png"]
    if args.dry_run:
        ruta_html = activo["html"]
        fig.write_html(ruta_html, include_plotlyjs="cdn")
        print(f"💾 HTML guardado: {os.path.abspath(ruta_html)}")
    exportar_png(fig, ruta_png, cfg["TIMEOUT_PNG_S"])
    print(f"✅ PNG guardado: {os.path.abspath(ruta_png)}")

    if args.dry_run:
        print("🧪 --dry-run: no se envía nada a Telegram.")
        return
    print("📲 Enviando a Telegram...")
    if not enviar_telegram(token, chat_id, ruta_png, mensaje):
        raise ErrorReporte("Telegram rechazó el envío del reporte (revisa token y chat)")
    print("✅ Enviado.")


def correr(args, timeout=None):
    """Ejecuta el reporte. Devuelve el código de salida: 0 = ok; 1 = falló (y se avisó a Telegram)."""
    cfg, activas = configurar_capas(args.capas, os.getenv("SMC_CAPAS", ""))
    red = perfil_de_red(cfg, args)
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    progreso = {}
    limite = timeout if timeout is not None else red["TIMEOUT_GLOBAL_S"] - red["MARGEN_TIMEOUT_S"]
    try:
        asyncio.run(asyncio.wait_for(
            principal(args, cfg, activas, red, progreso, token, chat_id), timeout=limite))
        return 0
    except ErrorReporte as e:
        motivo = str(e)
    except ErrorDescarga as e:
        motivo = f"no se pudo descargar {e.tf} de Deriv: {e.causa!r}"
    except asyncio.TimeoutError:
        tf = progreso.get("tf_actual")
        motivo = f"timeout de {limite:.0f}s" + (f" mientras descargaba {tf}" if tf else "")
    except Exception as e:
        motivo = f"error inesperado ({type(e).__name__}): {e}"
    notificar_error(motivo, token, chat_id, args.dry_run, nombre=cfg["ACTIVOS"][args.simbolo]["nombre"])
    return 1


if __name__ == "__main__":
    for flujo in (sys.stdout, sys.stderr):   # consola de Windows (cp1252) no soporta emojis
        try:
            flujo.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    argumentos = leer_argumentos()
    _red = perfil_de_red(smc.CONFIG, argumentos)

    def _matar_por_cuelgue():
        # Último recurso: si el bucle de eventos queda bloqueado (p. ej. un cierre de websocket que no
        # responde a la cancelación), ni wait_for ni asyncio.run terminan. Esto garantiza el fin del proceso.
        if not _AVISADO.is_set():
            notificar_error(f"el proceso no terminó en {_red['TIMEOUT_GLOBAL_S']}s (watchdog)",
                            os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), argumentos.dry_run,
                            nombre=smc.CONFIG["ACTIVOS"][argumentos.simbolo]["nombre"])
        os._exit(1)

    vigilante = threading.Timer(_red["TIMEOUT_GLOBAL_S"], _matar_por_cuelgue)
    vigilante.daemon = True
    vigilante.start()
    sys.exit(correr(argumentos))
