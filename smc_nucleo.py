"""Núcleo SMC: detección de estructura, OB, zonas, liquidez y sesgo.

Independiente de la red y del gráfico (solo numpy/pandas) para poder reutilizarlo
en una versión "laboratorio".

STRONG POINT y ANCLA DEL TR son cosas distintas:
  - strong point ('fuerte'): origen del ÚLTIMO TRAMO; cambia con cada BOS. Ahí nace el OB Extremo y perderlo
    (con un LG previo) es un CDC.
  - ancla del TR ('ancla'): origen de la TENDENCIA; un BOS no la mueve. El TR solo se cierra con un CDC o con un
    cierre más allá de su ancla.

REGLA ANTI-FUTURO: todo se calcula en UN solo recorrido vela a vela (t = 0..N-1).
En la vela t solo se leen posiciones <= t. Un pivote de ventana n se confirma en
t = idx + n (nunca antes). Por eso los resultados sobre datos hasta t coinciden con
los de los datos completos para todo lo conocido en t (ver tests/test_smc_nucleo.py).
"""
import numpy as np
import pandas as pd

# =====================================================================
# CONFIG: todos los parámetros viven aquí
# =====================================================================
CONFIG = {
    # --- Estructura ---
    "N_PIVOTE": 4,            # ventana del pivote mayor (confirmado n velas después)
    "N_IRL": 2,               # ventana de los pivotes menores (IRL)
    "ATR_VENTANA": 14,        # ATR robusto = MEDIANA móvil del rango verdadero
    "EQ_TOL_ATR": 0.1,        # EQH/EQL: diferencia máxima entre pivotes, en ATR
    # --- Order Blocks ---
    "DESPLAZ_ATR": 1.0,       # cuerpo mínimo (en ATR) de la vela de desplazamiento
    "CUERPO_CLARO": 0.3,      # "vela clara": cuerpo >= 30% de su rango
    "MIN_SEP_OB_ATR": 0.5,    # separación mínima Extremo-Decisional, en ATR
    "R1_VENTANA": 10,         # R1: el LG debe estar dentro de las N velas anteriores al OB (incluida la del OB)
    "ENTRADA": "borde",       # "borde" (borde del OB) o "50" (mitad del OB)
    # --- Confluencias de una zona (marcas; no filtran ni puntúan) ---
    "FVG_MIN_ATR": 0.3,       # tamaño mínimo del hueco, en ATR (zonas y capa fvg)
    "FVG_VINCULO_VELAS": 5,   # el FVG cuenta para la zona si cabe entre la vela del OB y las 5 siguientes
    "RSI_VENTANA": 14,        # RSI con media simple (el mismo cálculo del código anterior)
    "RSI_SOBREVENTA": 30,     # compra: RSI <= 30 en la vela del OB  [calibrar]
    "RSI_SOBRECOMPRA": 70,    # venta:  RSI >= 70 en la vela del OB  [calibrar]
    # --- Estados de zona ---
    "EDAD_MAX": {"M15": 1000, "H1": 500, "H4": 300},  # velas hasta "vencida"
    # --- Salida ---
    "MAX_ZONAS_FICHA": 5,     # zonas vivas más cercanas al precio que se muestran
    "MAX_FUERA_RANGO": 10,    # zonas H1/H4 vivas fuera del rango visible que se listan en el mensaje
    "MAX_LIBRES": 60,         # tope de pivotes sin barrer que se vigilan a la vez
    # --- Red y tiempos (los usan datos_smc.py y reporte_smc.py; el núcleo no los lee) ---
    "RED": {                          # perfil de PRODUCCIÓN (GitHub Actions, timeout-minutes: 5)
        "TIMEOUT_GLOBAL_S": 180,      # watchdog: a los 180 s el proceso se mata
        "MARGEN_TIMEOUT_S": 15,       # el timeout "amable" salta antes (180-15) para poder avisar a Telegram
        "TIMEOUT_PETICION_S": 30,     # tope duro de cada petición a Deriv
        "ESPERAS_S": (20, 40, 60),    # 3 reintentos, con estas esperas antes de cada uno
        "PAUSA_S": 3,                 # pausa entre peticiones
    },
    "RED_LARGO": {                    # --modo-largo: 8 reintentos (20 s x intento), para uso manual
        "TIMEOUT_GLOBAL_S": 540,
        "MARGEN_TIMEOUT_S": 15,
        "TIMEOUT_PETICION_S": 60,
        "ESPERAS_S": tuple(20 * i for i in range(1, 9)),
        "PAUSA_S": 3,
    },
    "CACHE_MAX_EDAD_S": 3600,         # solo --dry-run: reutiliza las velas si tienen menos de 1 hora
    "TIMEOUT_PNG_S": 40,              # tope para exportar el PNG (kaleido puede colgarse sin lanzar error)
    # Activos soportados (--simbolo). Mismos parámetros de detección para todos.
    "ACTIVOS": {
        "BOOM500":  {"codigo": "BOOM500",  "nombre": "BOOM 500",      "png": "reporte_smc.png",         "html": "reporte_smc.html",         "cache": "BOOM500"},
        "BOOM1000": {"codigo": "BOOM1000", "nombre": "BOOM 1000",     "png": "reporte_smc_BOOM1000.png", "html": "reporte_smc_BOOM1000.html", "cache": "BOOM1000"},
        "V75":      {"codigo": "R_75",     "nombre": "Volatility 75", "png": "reporte_smc_V75.png",      "html": "reporte_smc_V75.html",      "cache": "V75"},
    },
    # --- Fase 3 (todo en ATR de la temporalidad; [calibrar] = fácil de cambiar) ---
    "EMAS": (7, 50, 200),
    "EMA_CERCA_ATR": 0.3,        # marca 1: el cierre a <= 0.3 ATR de una EMA  [calibrar]
    "EMA_LEJOS_ATR": 0.5,        # ...solo la primera vez tras haber estado a > 0.5 ATR  [calibrar]
    "EMA_CRUCE_ATR": 0.2,        # marca 2 «por cruzarse»: distancia <= 0.2 ATR y acercándose  [calibrar]
    "EMA_ACERCA_VELAS": 3,       # ...respecto a hace 3 velas
    "WICK_MIN_ATR": 0.5,         # Wick POI: mecha >= 0.5 ATR  [calibrar]
    "WICK_MIN_RANGO": 0.5,       # ...y >= 50 % del rango de la vela  [calibrar]
    "FALSA_VELAS": 3,            # ruptura falsa: regreso dentro de las 3 velas siguientes
    "TL_TOL_ATR": 0.3,           # trendline: el 3er pivote a <= 0.3 ATR de la recta de los 2 primeros  [calibrar]
    "TL_MEMORIA": {"M15": 672, "H1": 168, "H4": 42},   # 1 semana desde el último evento
    "TL_POOL": 10,               # pivotes menores recientes del mismo lado que se prueban como 1º y 2º punto
    # Figuras (#35e): umbrales por temporalidad {tf: valor} [calibrar]; un escalar vale para las tres
    "DT_TOL_ATR": {"M15": 0.2, "H1": 0.2, "H4": 0.2},    # doble/triple techo o suelo: pivotes a <= 0.2 ATR entre sí
    "DT_SEP_VELAS": {"M15": 10, "H1": 10, "H4": 10},     # ...con al menos 10 velas entre cada par
    "DT_VALLE_ATR": {"M15": 1.0, "H1": 1.0, "H4": 1.0},  # ...y un valle (pico) de >= 1 ATR entre ellos
    "HCH_CABEZA_ATR": {"M15": 0.5, "H1": 0.5, "H4": 0.5},   # HCH: la cabeza supera a los hombros en >= 0.5 ATR
    "HCH_HOMBROS_ATR": {"M15": 0.3, "H1": 0.8, "H4": 0.8},  # ...y los hombros difieren <= este valor
    "FIG_TOL_ATR": {"M15": 0.3, "H1": 0.3, "H4": 0.3},      # paso 2: pivotes intermedios a <= 0.3 ATR de su recta
    "FIG_PLANA": {"M15": 0.15, "H1": 0.15, "H4": 0.15},     # «plana» = pendiente <= 0.15 ATR por cada 10 velas
    "FIG_PARALELO": {"M15": 0.2, "H1": 0.2, "H4": 0.2},     # canal: diferencia de pendientes <= 20 %
    "FLAG_IMPULSO_ATR": {"M15": 3.0, "H1": 3.0, "H4": 3.0},  # bandera: impulso >= 3 ATR...
    "FLAG_IMPULSO_VELAS": {"M15": 10, "H1": 10, "H4": 10},   # ...en <= 10 velas
    "FLAG_RETROCESO": {"M15": 0.5, "H1": 0.5, "H4": 0.5},    # retroceso <= 50 % del impulso
    "FLAG_MIN_VELAS": {"M15": 5, "H1": 5, "H4": 5},          # canal de 5 a 20 velas
    "FLAG_MAX_VELAS": {"M15": 20, "H1": 20, "H4": 20},
    "FIG_VENCE_X": {"M15": 2.0, "H1": 2.0, "H4": 2.0},       # sin romper en 2 veces su longitud → «vencida»
    # --- Capas opcionales: solo dibujo (no cambian R1-R4, puntaje, selección de zonas ni el mensaje) ---
    "CAPA_MAX_ELEMENTOS": 4,          # máximo de elementos por capa (los más cercanos al precio)
    "CAPAS": {
        "fvg": False,                 # Fase 2: FVG
        "eqhl": False,                # Fase 2: líneas EQH/EQL
        "irl_erl": False,             # Fase 2: líneas IRL / ERL
        "albercas": False,            # Fase 2: máx/mín del D1 y W1 previos
        "inducement": False,          # Fase 2: LG de un pivote IRL (mediano / mayor)
        "smt": False,                 # Fase 2: zona M15 contra el sesgo H1 dentro de un POI H1 opuesto
        "trendline_liquidez": False,  # Fase 3
        "wick_poi": False,            # Fase 3
        "fvg_breaker": False,         # Fase 3
        "modelos_trampa": False,      # Fase 3 (#35d ruptura falsa)
        "emas": False,                # Fase 3 (#35f)
        "figuras": False,             # Fase 3 (#35e)
    },
}

# Cambia cada vez que cambia una regla: el laboratorio no mezcla resultados de versiones distintas
VERSION_REGLAS = "2b"
ESTADOS_VIVOS = ("en_formacion", "fresca", "tocada")
ESTADOS_CANDIDATOS = ("fresca", "tocada")
NOMBRE_SESGO = {1: "alcista", -1: "bajista", 0: "rango"}


# =====================================================================
# Utilidades
# =====================================================================
def atr_mediana(h, l, c, ventana):
    """ATR robusto: mediana móvil (solo pasado) del rango verdadero."""
    pc = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    return pd.Series(tr).rolling(ventana, min_periods=1).median().to_numpy()


def rsi_media(c, ventana):
    """RSI con medias simples móviles (solo pasado); NaN mientras no hay datos suficientes."""
    delta = pd.Series(c, dtype=float).diff()
    sube = delta.where(delta > 0, 0).rolling(window=ventana).mean()
    baja = (-delta.where(delta < 0, 0)).rolling(window=ventana).mean()
    return (100 - 100 / (1 + sube / baja)).to_numpy()


def fvg_en(h, l, atr, t, min_atr):
    """FVG que se completa en la vela t: (dir, bajo, alto) o None. Alcista si low[t] > high[t-2]."""
    if t < 2:
        return None
    if l[t] > h[t - 2]:
        d, lo, hi = 1, h[t - 2], l[t]
    elif h[t] < l[t - 2]:
        d, lo, hi = -1, h[t], l[t - 2]
    else:
        return None
    if hi - lo < min_atr * atr[t]:
        return None
    return d, float(lo), float(hi)


def profundidad_pct(z):
    """Profundidad de la zona en el movimiento: 0 % = extremo del impulso, 100 % = strong point."""
    largo = abs(z["precio_fuerte"] - z["ext_imp"])
    return float(abs(z["medio"] - z["ext_imp"]) / largo * 100.0) if largo > 0 else None


def posicion_en_tr(precio, tr):
    """Posición de un precio dentro del TR en % (0 = mínimo, 100 = máximo, 50 = equilibrio)."""
    if tr is None or tr["alto"] <= tr["bajo"]:
        return None
    return float((precio - tr["bajo"]) / (tr["alto"] - tr["bajo"]) * 100.0)


def _es_pivote(h, l, p, t, n):
    """¿La vela p es pivote de ventana n, conociéndose datos hasta t = p + n?
    Izquierda estricta, derecha no estricta (con empates gana el primero)."""
    alto = h[p] > h[p - n:p].max() and h[p] >= h[p + 1:t + 1].max()
    bajo = l[p] < l[p - n:p].min() and l[p] <= l[p + 1:t + 1].min()
    return alto, bajo


def _ultima_bajista(o, h, l, c, desde, hasta, cuerpo_min):
    """Última vela 'bajista clara' en [desde, hasta] (búsqueda hacia atrás)."""
    for i in range(hasta, desde - 1, -1):
        rango = h[i] - l[i]
        if rango > 0 and c[i] < o[i] and (o[i] - c[i]) >= cuerpo_min * rango:
            return i
    return None


def _primer_desplazamiento(o, c, desde, hasta, minimo):
    """Primera vela alcista con cuerpo >= minimo en [desde, hasta]; si no hay, 'hasta'."""
    for k in range(desde, hasta + 1):
        if c[k] - o[k] >= minimo:
            return k
    return hasta


# =====================================================================
# Creación de OB (se escribe para el caso compra; la venta es el espejo
# usando precios negados: o'=-o, h'=-l, l'=-h, c'=-c)
# =====================================================================
def _crear_obs(signo, o, h, l, c, s, t, atr_t, idx_hl, cfg):
    """Devuelve [Extremo] o [Extremo, Decisional] en coordenadas reales.

    s = índice del strong point (mínimo si compra / máximo si venta)
    t = vela del BOS/CDC;  idx_hl = pivotes (en espacio negado si venta) internos > s
    """
    if signo == 1:
        o_, h_, l_, c_ = o, h, l, c
    else:
        o_, h_, l_, c_ = -o, -l, -h, -c
    if s > t:
        return []                # si s == t (la vela de ruptura es el extremo) la zona es su mecha
    cuerpo_min = cfg["CUERPO_CLARO"]
    desplaz = cfg["DESPLAZ_ATR"] * atr_t

    # --- OB EXTREMO: última vela bajista antes del primer desplazamiento desde s
    k = _primer_desplazamiento(o_, c_, s + 1, t, desplaz)
    i_ext = _ultima_bajista(o_, h_, l_, c_, s, k - 1, cuerpo_min)
    if i_ext is None:
        # sin vela bajista clara: mecha del mínimo (wick POI)
        i_ext, poi = s, True
        z_bajo, z_alto = l_[s], min(o_[s], c_[s])
        cu_bajo, cu_alto = min(o_[s], c_[s]), max(o_[s], c_[s])
    else:
        poi = False
        z_bajo, z_alto = l_[i_ext], h_[i_ext]
        cu_bajo, cu_alto = c_[i_ext], o_[i_ext]
    crudas = [("Extremo", i_ext, z_bajo, z_alto, cu_bajo, cu_alto, poi)]

    # --- OB DECISIONAL: en el último HL interno, por encima del Extremo
    hl = [p for p in idx_hl if s < p < t]
    if hl:
        h_hl = hl[-1]
        k2 = _primer_desplazamiento(o_, c_, h_hl + 1, t, desplaz)
        i_dec = _ultima_bajista(o_, h_, l_, c_, h_hl, k2 - 1, cuerpo_min)
        if i_dec is not None and i_dec != i_ext:
            if l_[i_dec] - z_alto >= cfg["MIN_SEP_OB_ATR"] * atr_t:
                crudas.append(("Decisional", i_dec, l_[i_dec], h_[i_dec],
                               c_[i_dec], o_[i_dec], False))

    zonas = []
    for tipo, idx, zb, za, cb, ca, poi in crudas:
        if signo == 1:
            bajo, alto, cu_b, cu_a = zb, za, cb, ca
        else:
            bajo, alto, cu_b, cu_a = -za, -zb, -ca, -cb
        zonas.append({"tipo": tipo, "idx_ob": int(idx), "bajo": float(bajo), "alto": float(alto),
                      "cuerpo_bajo": float(cu_b), "cuerpo_alto": float(cu_a),
                      "mecha_poi": bool(poi)})
    return zonas


# =====================================================================
# Detector principal (una temporalidad)
# =====================================================================
def detectar(df, tf="M15", cfg=None):
    """Recorre las velas y devuelve estructura, zonas, liquidez y sesgo de UNA temporalidad."""
    cfg = {**CONFIG, **(cfg or {})}
    n, n2 = cfg["N_PIVOTE"], cfg["N_IRL"]
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    N = len(df)
    atr = atr_mediana(h, l, c, cfg["ATR_VENTANA"])
    rsi = rsi_media(c, cfg["RSI_VENTANA"])
    edad_max = cfg["EDAD_MAX"].get(tf, 10**9)
    max_libres = cfg["MAX_LIBRES"]

    pivotes, eqs, irls = [], [], []
    libres = {"alto": [], "bajo": []}       # pivotes aún sin barrer ni romper
    pool_eq = {"alto": [], "bajo": []}      # pivotes no rotos por cierre (incluye barridos por LG): para EQH/EQL
    ult_precio = {"alto": None, "bajo": None}
    eventos, puntos, zonas, trs = [], [], [], []
    puntos_erl = []                         # definición anterior del weak (el roto): solo la leen las ERL / TP final
    weak = None                             # weak vigente: extremo en vivo del tramo actual (registro de `puntos`)
    bias = 0
    fuerte = None                           # strong point vigente (origen del último tramo): {'idx','precio'}
    lg_desde = {"alto": False, "bajo": False}  # LG ocurrido desde el último CDC o cambio de sentido
    tr = None

    def abrir_tr(d, idx_ancla, t, ancla, extremo, estado):
        """TR en dirección d, desde su ancla (origen de la tendencia) hasta el extremo del movimiento."""
        nonlocal tr
        tr = {"dir": d, "idx_ancla": int(idx_ancla), "ancla": float(ancla), "idx_bos": t, "estado": estado,
              "idx_ini": int(idx_ancla),     # alias que lee reporte_smc.py (se quita en el Bloque 5)
              "bajo": float(ancla if d == 1 else extremo),
              "alto": float(extremo if d == 1 else ancla),
              "idx_fin": None, "cerrado_por": None,
              # Profundidad del retroceso (% del TR hacia el ancla). Es un dato, no un filtro.
              "retroceso_pct": 0.0,          # desde el último extremo
              "retroceso_max_pct": 0.0}      # el mayor de toda la vida del TR

    def cerrar_tr(t, motivo):
        """motivo: 'CDC' o 'ancla' (cierre más allá de su ancla sin CDC)."""
        nonlocal tr
        tr["idx_fin"], tr["cerrado_por"] = t, motivo
        trs.append(tr)
        tr = None

    def pierde_ancla(t):
        """¿La vela t cierra más allá del ancla del TR vigente?"""
        return (c[t] < tr["ancla"]) if tr["dir"] == 1 else (c[t] > tr["ancla"])

    def reemplazar_tr(t):
        """Cierre más allá del ancla sin CDC: se cierra el TR y empieza el contrario, anclado en el extremo del
        movimiento que se revierte. No queda establecido."""
        d, i0 = -tr["dir"], tr["idx_ancla"]
        cerrar_tr(t, "ancla")
        if d == 1:
            s = i0 + int(np.argmin(l[i0:t + 1]))
            abrir_tr(d, s, t, l[s], h[s:t + 1].max(), "en_formacion")
        else:
            s = i0 + int(np.argmax(h[i0:t + 1]))
            abrir_tr(d, s, t, h[s], l[s:t + 1].min(), "en_formacion")

    def seguir_tr(t):
        """El TR vigente sigue al precio: se extiende con cada extremo nuevo a su favor; si no, mide el retroceso."""
        if tr["dir"] == 1 and h[t] > tr["alto"]:
            tr["alto"], tr["retroceso_pct"] = float(h[t]), 0.0
        elif tr["dir"] == -1 and l[t] < tr["bajo"]:
            tr["bajo"], tr["retroceso_pct"] = float(l[t]), 0.0
        elif tr["alto"] > tr["bajo"]:
            fondo_retroceso = (tr["alto"] - l[t]) if tr["dir"] == 1 else (h[t] - tr["bajo"])
            pct = float(fondo_retroceso / (tr["alto"] - tr["bajo"]) * 100.0)
            tr["retroceso_pct"] = max(tr["retroceso_pct"], pct)
            tr["retroceso_max_pct"] = max(tr["retroceso_max_pct"], pct)

    def vincular_fvg(z, k):
        """Anota el primer FVG del mismo sentido que cabe entre la vela del OB y las siguientes."""
        if z["fvg"] is None and z["idx_ob"] + 2 <= k <= z["idx_ob"] + cfg["FVG_VINCULO_VELAS"]:
            hueco = fvg_en(h, l, atr, k, cfg["FVG_MIN_ATR"])
            if hueco is not None and hueco[0] == z["signo"]:
                z["fvg"] = {"idx": k, "bajo": hueco[1], "alto": hueco[2]}

    def marcar_r3(z, irl):
        z["r3"], z["r3_idx"] = True, irl["conocido_en"]
        z["r3_pivote"] = {"idx": irl["idx"], "precio": irl["precio"], "tipo": irl["tipo"]}

    def marcar_zona(z, lgs):
        """Marcas al nacer la zona: R1, R3 (retroactiva), RSI, divergencia, FVG y profundidad."""
        d, i_ob = z["signo"], z["idx_ob"]
        # R1: LG de un pivote confirmado (n=N_PIVOTE) o de EQH/EQL dentro de las R1_VENTANA velas previas al
        # OB (incluida su vela). Se guarda el barrido más reciente (si hay varios en esa vela, el más extremo).
        previos = [e for e in lgs if i_ob - cfg["R1_VENTANA"] <= e["idx"] <= i_ob]
        if previos:
            e = max(previos, key=lambda e: (e["idx"], -d * e["nivel"]))
            z["r1"] = True
            z["r1_lg"] = {"idx": e["idx"], "idx_nivel": e["idx_nivel"], "nivel": float(e["nivel"])}
        # R3 retroactiva: IRL formada entre la vela del OB y hoy (todo conocido en t)
        for irl in irls:
            if irl["idx"] > i_ob and _irl_en_rango(irl["precio"], z):
                marcar_r3(z, irl)
                break
        # RSI en la vela del OB (queda congelado)
        v = rsi[i_ob]
        if not np.isnan(v):
            z["rsi_ob"] = float(v)
            z["rsi_extremo"] = bool(v <= cfg["RSI_SOBREVENTA"] if d == 1 else v >= cfg["RSI_SOBRECOMPRA"])
        # Divergencia RSI: la vela de referencia (Extremo: la del strong point; Decisional: la del OB) frente
        # al pivote mayor anterior del mismo lado: el precio marca un extremo nuevo y el RSI no.
        ref = z["idx_fuerte"] if z["tipo"] == "Extremo" else i_ob
        lado, precios = ("bajo", l) if d == 1 else ("alto", h)
        previo = next((p for p in reversed(pivotes) if p["tipo"] == lado and p["idx"] < ref), None)
        if previo is not None:
            i = previo["idx"]
            if d * (precios[ref] - precios[i]) < 0 and d * (rsi[ref] - rsi[i]) > 0:   # con NaN es False
                z["div_rsi"] = True
                z["div_ref"] = {"idx": int(ref), "idx_previo": int(i)}
        for k in range(i_ob + 2, min(i_ob + cfg["FVG_VINCULO_VELAS"], z["idx_creacion"]) + 1):
            vincular_fvg(z, k)
        if z["tipo"] == "Decisional":
            z["prof_pct"] = profundidad_pct(z)

    def registrar_ruptura(d, tipo, t, ref):
        """BOS/CDC alcista (d=+1) o bajista (d=-1) en la vela t."""
        nonlocal bias, fuerte, weak
        cambio_sentido = bias != 0 and d != bias
        # tramo del impulso: desde el weak point roto (BOS) o desde el strong roto (flip/CDC)
        inicio = ref["idx"] if tipo == "BOS" and ref is not None else fuerte["idx"]
        if d == 1:
            s = inicio + int(np.argmin(l[inicio:t + 1]))
            precio_s = l[s]
            nombre_fuerte, nombre_debil = "strong_low", "weak_high"
        else:
            s = inicio + int(np.argmax(h[inicio:t + 1]))
            precio_s = h[s]
            nombre_fuerte, nombre_debil = "strong_high", "weak_low"
        # Extremo roto: el weak point (BOS de continuación) o el strong point anterior (CDC o cambio de sentido)
        roto = ref if ref is not None else fuerte
        eventos.append({"tipo": tipo, "dir": d, "idx": t, "nivel": float(roto["precio"]),
                        "idx_nivel": int(roto["idx"])})
        # Todo quiebre deja un Strong (origen del tramo) y un Weak (el extremo que se acaba de romper)
        puntos.append({"tipo": nombre_fuerte, "idx": int(s), "precio": float(precio_s), "conocido_en": t})
        # Weak = el extremo en vivo del tramo (alza: el máximo actual; baja: el mínimo), no el nivel roto. Un tramo
        # (una pareja strong + weak) dura hasta el siguiente cambio de sentido (CDC o BOS contrario); dentro de él el
        # weak solo se mueve con cada extremo nuevo (se actualiza vela a vela más abajo). `pasos` guarda esos
        # movimientos (t, idx, precio) para poder reconstruir el weak en cualquier vela t sin mirar el futuro.
        if cambio_sentido and weak is not None:
            weak["idx_fin"] = t
        if weak is None or cambio_sentido:
            if d == 1:
                w = s + int(np.argmax(h[s:t + 1]))
                precio_w = h[w]
            else:
                w = s + int(np.argmin(l[s:t + 1]))
                precio_w = l[w]
            weak = {"tipo": "weak_high" if d == 1 else "weak_low", "idx": int(w), "precio": float(precio_w),
                    "conocido_en": t, "idx_fin": None, "pasos": [(t, int(w), float(precio_w))]}
            puntos.append(weak)
        # definición anterior (el extremo roto): se conserva solo para las ERL / TP final
        puntos_erl.append({"tipo": nombre_fuerte, "idx": int(s), "precio": float(precio_s), "conocido_en": t})
        puntos_erl.append({"tipo": nombre_debil, "idx": int(roto["idx"]), "precio": float(roto["precio"]),
                       "conocido_en": t})

        # --- TR (antes que las zonas: cada zona se mide contra el TR vigente en su vela de nacimiento)
        extremo = h[t] if d == 1 else l[t]
        # CDC: el ancla del TR nuevo es el origen del movimiento que rompe (s), no el strong point roto
        if tipo == "CDC":                       # cierra el vigente y abre el nuevo, que queda establecido
            if tr is not None:
                cerrar_tr(t, "CDC")
            abrir_tr(d, s, t, precio_s, extremo, "establecido")
        elif tr is None:
            abrir_tr(d, s, t, precio_s, extremo, "en_formacion")
        elif pierde_ancla(t):
            reemplazar_tr(t)
        # en cualquier otro BOS el TR vigente sigue: no se re-ancla (el strong point sí avanza)

        # --- OBs (Extremo y, si corresponde, Decisional)
        if d == 1:
            idx_hl = [p["idx"] for p in pivotes if p["tipo"] == "bajo"]
        else:
            idx_hl = [p["idx"] for p in pivotes if p["tipo"] == "alto"]
        lado_lg = "bajo" if d == 1 else "alto"
        lgs_lado = [e for e in eventos if e["tipo"] == "LG" and e["lado"] == lado_lg]
        for z in _crear_obs(d, o, h, l, c, s, t, atr[t], idx_hl, cfg):
            medio = (z["alto"] + z["bajo"]) / 2.0
            entrada = medio if cfg["ENTRADA"] == "50" else (z["alto"] if d == 1 else z["bajo"])
            # Premium/descuento: contra el TR vigente en la vela de nacimiento, con extremos congelados
            tr_nac = {"bajo": tr["bajo"], "alto": tr["alto"]}
            pos = posicion_en_tr(medio, tr_nac)
            z.update({
                "tr_nac": tr_nac, "pos_tr": pos, "etiqueta_pd": clasificar_pd(pos),
                "id": f"{tf}-{'C' if d == 1 else 'V'}-{z['tipo'][:3]}-{z['idx_ob']}",
                "tf": tf, "dir": "COMPRA" if d == 1 else "VENTA", "signo": d,
                "idx_creacion": t, "evento": tipo, "atr": float(atr[t]),
                "medio": float(medio), "entrada": float(entrada),
                "idx_fuerte": int(s), "precio_fuerte": float(precio_s),
                "r1": False, "r1_lg": None,
                "r2": True,                  # R2: la zona nace de un BOS/CDC con cuerpo (vela idx_creacion)
                "r3": False, "r3_idx": None, "r3_pivote": None,
                "rsi_ob": None, "rsi_extremo": False, "div_rsi": False, "div_ref": None,
                "fvg": None, "prof_pct": None,
                "estado": "en_formacion", "n_toques": 0, "primer_toque": None,
                "ext_imp": float(h[t] if d == 1 else l[t]),
                "historial": [(t, "en_formacion")],
            })
            marcar_zona(z, lgs_lado)
            zonas.append(z)

        bias = d
        fuerte = {"idx": int(s), "precio": float(precio_s)}
        if tipo != "BOS":                       # un BOS no borra el LG: solo lo reinicia un CDC
            lg_desde["alto"] = lg_desde["bajo"] = False

    def _irl_en_rango(precio, z):
        lo = min(z["precio_fuerte"], z["ext_imp"])
        hi = max(z["precio_fuerte"], z["ext_imp"])
        return lo < precio < hi      # estricto: los bordes del TR no son IRL (son ERL/strong)

    for t in range(N):
        # ---- 1. Pivotes mayores confirmados en t (pivote en p = t - n)
        p = t - n
        if p >= n:
            es_alto, es_bajo = _es_pivote(h, l, p, t, n)
            for tipo, activo, precio in (("alto", es_alto, h[p]),
                                         ("bajo", es_bajo, l[p])):
                if not activo:
                    continue
                prev = ult_precio[tipo]
                if prev is None:
                    etiqueta = ""            # el primer pivote no tiene con qué compararse
                elif tipo == "alto":
                    etiqueta = "HH" if precio > prev else "LH"
                else:
                    etiqueta = "LL" if precio < prev else "HL"
                ult_precio[tipo] = precio
                pivotes.append({"tipo": tipo, "idx": p, "precio": float(precio),
                                "conocido_en": t, "etiqueta": etiqueta})
                nuevo = {"idx": p, "precio": float(precio), "eq": False}
                for otro in pool_eq[tipo]:  # EQH/EQL: un 2º máximo apenas por encima también cuenta
                    if abs(otro["precio"] - precio) <= cfg["EQ_TOL_ATR"] * atr[t]:
                        otro["eq"] = nuevo["eq"] = True
                        eqs.append({"tipo": "EQH" if tipo == "alto" else "EQL",
                                    "idx1": otro["idx"], "idx2": p,
                                    "precio": float(max(precio, otro["precio"]) if tipo == "alto"
                                                    else min(precio, otro["precio"])),
                                    "conocido_en": t})
                libres[tipo].append(nuevo)
                pool_eq[tipo].append(nuevo)
                for lista in (libres[tipo], pool_eq[tipo]):
                    if len(lista) > max_libres:
                        lista.pop(0)

        # ---- 2. Pivotes menores (IRL) confirmados en t
        p2 = t - n2
        if p2 >= n2:
            a2, b2 = _es_pivote(h, l, p2, t, n2)
            for tipo, activo, precio in (("alto", a2, h[p2]), ("bajo", b2, l[p2])):
                if not activo:
                    continue
                irl = {"tipo": tipo, "idx": p2, "precio": float(precio), "conocido_en": t}
                irls.append(irl)
                for z in zonas:  # R3: formada entre el OB y su primer toque
                    if (not z["r3"] and z["estado"] in ESTADOS_VIVOS and p2 > z["idx_ob"]
                            and (z["primer_toque"] is None or p2 < z["primer_toque"])
                            and _irl_en_rango(precio, z)):
                        marcar_r3(z, irl)

        # FVG que se completa en t: puede sumar a zonas recién nacidas
        for z in zonas:
            vincular_fvg(z, t)

        # El TR vigente avanza con la vela t, salvo que ella cierre más allá de su ancla
        if tr is not None and not pierde_ancla(t):
            seguir_tr(t)

        # ---- 3. Liquidez barrida (LG) y rupturas sobre pivotes sin barrer
        # Weak point a romper = el pivote más extremo aún libre (los pivotes internos menores
        # no son BOS). Con sesgo, solo cuentan los formados después del strong point.
        desde = fuerte["idx"] if fuerte is not None else -1
        c_altos = [p for p in libres["alto"] if p["idx"] > desde]
        c_bajos = [p for p in libres["bajo"] if p["idx"] > desde]
        ref_alto = dict(max(c_altos, key=lambda p: p["idx"])) if c_altos else None
        ref_bajo = dict(max(c_bajos, key=lambda p: p["idx"])) if c_bajos else None
        rompe_alto = ref_alto is not None and c[t] > ref_alto["precio"]
        rompe_bajo = ref_bajo is not None and c[t] < ref_bajo["precio"]
        for lado in ("alto", "bajo"):
            for pv in list(libres[lado]):
                if lado == "alto" and h[t] > pv["precio"]:
                    if c[t] <= pv["precio"]:       # mecha por encima, cierra dentro: LG
                        eventos.append({"tipo": "LG", "lado": "alto", "idx": t,
                                        "idx_nivel": pv["idx"], "nivel": pv["precio"], "eq": pv["eq"]})
                        lg_desde["alto"] = True
                    elif pv in pool_eq[lado]:
                        pool_eq[lado].remove(pv)   # roto por cierre: ya no cuenta para EQ
                    libres[lado].remove(pv)        # barrido o roto: ya no es liquidez libre
                elif lado == "bajo" and l[t] < pv["precio"]:
                    if c[t] >= pv["precio"]:
                        eventos.append({"tipo": "LG", "lado": "bajo", "idx": t,
                                        "idx_nivel": pv["idx"], "nivel": pv["precio"], "eq": pv["eq"]})
                        lg_desde["bajo"] = True
                    elif pv in pool_eq[lado]:
                        pool_eq[lado].remove(pv)
                    libres[lado].remove(pv)

        if bias == 1:
            if c[t] < fuerte["precio"]:            # ruptura del strong low
                registrar_ruptura(-1, "CDC" if lg_desde["alto"] else "BOS", t, None)
            elif rompe_alto:
                registrar_ruptura(1, "BOS", t, ref_alto)
        elif bias == -1:
            if c[t] > fuerte["precio"]:
                registrar_ruptura(1, "CDC" if lg_desde["bajo"] else "BOS", t, None)
            elif rompe_bajo:
                registrar_ruptura(-1, "BOS", t, ref_bajo)
        else:
            if rompe_alto:
                registrar_ruptura(1, "BOS", t, ref_alto)
            elif rompe_bajo:
                registrar_ruptura(-1, "BOS", t, ref_bajo)

        # ---- 3b. El weak vigente sigue al extremo en vivo (solo con velas <= t)
        if weak is not None and weak["idx_fin"] is None:
            if (weak["tipo"] == "weak_high" and h[t] > weak["precio"]) or                     (weak["tipo"] == "weak_low" and l[t] < weak["precio"]):
                weak["idx"], weak["precio"] = int(t), float(h[t] if weak["tipo"] == "weak_high" else l[t])
                weak["pasos"].append((t, weak["idx"], weak["precio"]))

        # ---- 4. Cierre más allá del ancla del TR sin que hubiera BOS/CDC en esta vela
        if tr is not None and tr["idx_bos"] < t and pierde_ancla(t):
            reemplazar_tr(t)

        # ---- 5. Máquina de estados de las zonas
        for z in zonas:
            if z["estado"] not in ESTADOS_VIVOS or t <= z["idx_creacion"]:
                continue
            if t - z["idx_creacion"] > edad_max:
                z["estado"] = "vencida"; z["historial"].append((t, "vencida")); continue
            compra = z["signo"] == 1
            if z["estado"] == "en_formacion":
                if (compra and h[t] > z["ext_imp"]) or (not compra and l[t] < z["ext_imp"]):
                    z["ext_imp"] = float(h[t] if compra else l[t])
                    if z["tipo"] == "Decisional":        # la profundidad se congela al terminar el impulso
                        z["prof_pct"] = profundidad_pct(z)
                    continue
                z["estado"] = "fresca"; z["historial"].append((t, "fresca"))
            if compra:
                invalida = c[t] < z["bajo"]
                entra = l[t] <= z["alto"]
                previo_fuera = l[t - 1] > z["alto"]
                llega_50 = l[t] <= z["medio"]
            else:
                invalida = c[t] > z["alto"]
                entra = h[t] >= z["bajo"]
                previo_fuera = h[t - 1] < z["bajo"]
                llega_50 = h[t] >= z["medio"]
            if invalida:
                z["estado"] = "invalidada"; z["historial"].append((t, "invalidada")); continue
            if not entra:
                continue
            if previo_fuera:                      # toque = entrada tras >= 1 vela completa fuera
                z["n_toques"] += 1
                if z["primer_toque"] is None:
                    z["primer_toque"] = t
            if llega_50 or z["n_toques"] >= 2:
                z["estado"] = "mitigada"; z["historial"].append((t, "mitigada"))
            elif z["estado"] == "fresca":
                z["estado"] = "tocada"; z["historial"].append((t, "tocada"))

    # TR de trabajo = el vigente si está ESTABLECIDO (lo abrió un CDC). Un TR cerrado deja de serlo: tras perder
    # su ancla no hay TR de trabajo hasta que otro CDC establezca uno.
    tr_trabajo = tr if tr is not None and tr["estado"] == "establecido" else None
    tr_formacion = tr if tr is not None and tr["estado"] == "en_formacion" else None

    res = {
        "tf": tf, "index": df.index, "n_velas": N, "atr": atr, "cfg": cfg,
        "pivotes": pivotes, "eqs": eqs, "irls": irls, "eventos": eventos,
        "puntos": puntos, "puntos_erl": puntos_erl, "zonas": zonas, "tr": tr, "trs": trs,
        "tr_trabajo": tr_trabajo, "tr_formacion": tr_formacion,
        "sesgo": NOMBRE_SESGO[bias], "sesgo_num": bias,
    }
    for z in zonas:
        z["puntaje"] = puntaje(z)
        z["confluencias"] = confluencias(z)
    return res


def puntaje(z):
    """Casillas R1-R4 cumplidas (R4 = no mitigada)."""
    return int(z["r1"]) + int(z["r2"]) + int(z["r3"]) + int(z["estado"] != "mitigada")


def confluencias(z):
    """Marcas adicionales de la zona (no filtran ni puntúan)."""
    return [nombre for nombre, hay in (("FVG", z["fvg"] is not None), ("DIV RSI", z["div_rsi"]),
                                       ("RSI", z["rsi_extremo"])) if hay]


# =====================================================================
# Liquidez: TP1 (IRL a favor) y TP final (ERL), día UTC anterior
# =====================================================================
def _sin_barrer(precio, idx_desde, tipo, h, l):
    """True si ninguna mecha posterior a idx_desde superó el nivel."""
    if idx_desde + 1 >= len(h):
        return True
    return (h[idx_desde + 1:].max() < precio) if tipo == "alto" else (l[idx_desde + 1:].min() > precio)


def extremos_dia_anterior(df):
    """(máximo, mínimo, idx_inicio_del_día_actual) del día UTC anterior, o (None, None, None)."""
    dias = df.index.normalize()
    hoy = dias[-1]
    ayer = hoy - pd.Timedelta(days=1)
    m = np.asarray(dias == ayer)
    if not m.any():
        return None, None, None
    idx_hoy = int(np.argmax(np.asarray(dias == hoy)))
    return float(df["high"].to_numpy()[m].max()), float(df["low"].to_numpy()[m].min()), idx_hoy


def calcular_liquidez(res, df):
    """Rellena 'tp1' y 'tp_final' en cada zona y devuelve el resumen de liquidez."""
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    tr = res["tr"]
    pdh, pdl, idx_hoy = extremos_dia_anterior(df)

    # ERL: strong/weak points fuera del TR activo (+ máx/mín del día anterior)
    erl = []
    for pt in res["puntos_erl"]:
        tipo = "alto" if pt["tipo"].endswith("high") else "bajo"
        fuera = tr is None or pt["precio"] > tr["alto"] or pt["precio"] < tr["bajo"]
        if fuera and _sin_barrer(pt["precio"], pt["idx"], tipo, h, l):
            erl.append({"nombre": pt["tipo"], "tipo": tipo, "precio": pt["precio"], "idx": pt["idx"]})
    if pdh is not None:
        if _sin_barrer(pdh, max(idx_hoy - 1, 0), "alto", h, l):
            erl.append({"nombre": "PDH", "tipo": "alto", "precio": pdh, "idx": idx_hoy})
        if _sin_barrer(pdl, max(idx_hoy - 1, 0), "bajo", h, l):
            erl.append({"nombre": "PDL", "tipo": "bajo", "precio": pdl, "idx": idx_hoy})

    # IRL a favor: pivotes menores dentro del TR activo, sin barrer
    irl_vivas = []
    if tr is not None:
        for irl in res["irls"]:
            if tr["bajo"] <= irl["precio"] <= tr["alto"] and _sin_barrer(irl["precio"], irl["idx"], irl["tipo"], h, l):
                irl_vivas.append(irl)

    for z in res["zonas"]:
        if z["signo"] == 1:
            ref = z["alto"]
            tp1 = [x["precio"] for x in irl_vivas if x["tipo"] == "alto" and x["precio"] > ref]
            tpf = [x["precio"] for x in erl if x["tipo"] == "alto" and x["precio"] > ref]
            z["tp1"] = min(tp1) if tp1 else None
            z["tp_final"] = min(tpf) if tpf else None
        else:
            ref = z["bajo"]
            tp1 = [x["precio"] for x in irl_vivas if x["tipo"] == "bajo" and x["precio"] < ref]
            tpf = [x["precio"] for x in erl if x["tipo"] == "bajo" and x["precio"] < ref]
            z["tp1"] = max(tp1) if tp1 else None
            z["tp_final"] = max(tpf) if tpf else None
    return {"erl": erl, "irl": irl_vivas, "pdh": pdh, "pdl": pdl}


# =====================================================================
# Multi-temporalidad y selección de candidatas
# =====================================================================
def analizar(dfs, cfg=None):
    """Corre el detector sobre M15/H1/H4. Las zonas se toman de M15; H1/H4 dan sesgo y franjas."""
    res = {tf: detectar(dfs[tf], tf, cfg) for tf in ("M15", "H1", "H4") if tf in dfs}
    m15 = res["M15"]
    m15["liquidez"] = calcular_liquidez(m15, dfs["M15"])
    for z in m15["zonas"]:
        z["sesgo_h1"] = res["H1"]["sesgo"] if "H1" in res else "rango"
        z["sesgo_h4"] = res["H4"]["sesgo"] if "H4" in res else "rango"
        z["contra"] = contra_sesgo(z)
    return res


def contra_sesgo(z):
    """Temporalidades (H1/H4) cuyo sesgo contradice la dirección de la zona ('rango' no contradice)."""
    opuesto = "bajista" if z["signo"] == 1 else "alcista"
    return [tf for tf, clave in (("H1", "sesgo_h1"), ("H4", "sesgo_h4")) if z[clave] == opuesto]


def clasificar_pd(pos):
    """Etiqueta de una posición % dentro de un TR: menos de 50 = descuento; 50 o más = premium."""
    if pos is None:
        return "sin TR"
    if pos < 0 or pos > 100:
        return "fuera TR"
    return "descuento" if pos < 50 else "premium"


def candidatas(res_tf, precio, k=None, sin_solape=False):
    """Zonas fresca/tocada, ordenadas por cercanía al precio actual (máx. k).

    sin_solape=True: antes de elegir las k más cercanas, de cada grupo de zonas de la misma dirección
    que se solapan en más del 50% de la altura de la menor se conserva la de mayor puntaje (si empatan,
    la más cercana al precio). Se recorre por prioridad: una zona se descarta si solapa con otra ya conservada."""
    k = k or res_tf["cfg"]["MAX_ZONAS_FICHA"]
    vivas = [z for z in res_tf["zonas"] if z["estado"] in ESTADOS_CANDIDATOS]

    def dist(z):
        if z["bajo"] <= precio <= z["alto"]:
            return 0.0
        return min(abs(precio - z["alto"]), abs(precio - z["bajo"]))
    if sin_solape:
        conservadas = []
        for z in sorted(vivas, key=lambda z: (-z["puntaje"], dist(z))):
            def solapa(o):
                comun = min(z["alto"], o["alto"]) - max(z["bajo"], o["bajo"])
                return z["dir"] == o["dir"] and comun > 0.5 * min(z["alto"] - z["bajo"], o["alto"] - o["bajo"])
            if not any(solapa(o) for o in conservadas):
                conservadas.append(z)
        vivas = conservadas
    return sorted(vivas, key=dist)[:k]


def _distancia(z, precio):
    if z["bajo"] <= precio <= z["alto"]:
        return 0.0
    return min(abs(precio - z["alto"]), abs(precio - z["bajo"]))


def ordenar_fichas(zonas, precio):
    """A favor del sesgo H1/H4 primero; dentro de cada grupo, las más cercanas al precio."""
    return sorted(zonas, key=lambda z: (bool(z["contra"]), _distancia(z, precio)))


def zonas_fuera_de_rango(res, precio, y_min, y_max, tfs=("H4", "H1"), k=None):
    """Zonas H1/H4 vivas (fresca/tocada) totalmente fuera de [y_min, y_max].

    Devuelve dicts con la distancia % al precio (borde más cercano de la zona; + arriba, - abajo),
    ordenadas por cercanía y limitadas a k (CONFIG["MAX_FUERA_RANGO"])."""
    k = k or CONFIG["MAX_FUERA_RANGO"]
    fuera = []
    for tf in tfs:
        if tf not in res:
            continue
        for z in candidatas(res[tf], precio, k=10**6):
            if z["bajo"] > y_max:
                arriba, borde = True, z["bajo"]
            elif z["alto"] < y_min:
                arriba, borde = False, z["alto"]
            else:
                continue
            fuera.append({"tf": tf, "tipo": z["tipo"], "dir": z["dir"], "bajo": z["bajo"],
                          "alto": z["alto"], "arriba": arriba,
                          "dist_pct": (borde - precio) / precio * 100.0})
    return sorted(fuera, key=lambda f: abs(f["dist_pct"]))[:k]


# =====================================================================
# Capas opcionales de la Fase 2 (SOLO DIBUJO)
# calcular_capas devuelve todos los elementos con su 'conocido_en' (anti-futuro: nada usa velas > t
# para existir; el estado -fresca/parcial/rellena, barrido- es el de la última vela);
# seleccionar_capa elige los vigentes visibles y más cercanos al precio.
# =====================================================================
MINUTOS_TF = {"M15": 15, "H1": 60, "H4": 240}


def capa_fvg(df, atr, min_atr):
    """FVG: alcista si low[t] > high[t-2]; bajista si high[t] < low[t-2]. 'idx_ini' = vela t-2 (inicio del dibujo)."""
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    N = len(h)
    out = []
    for t in range(2, N):
        hueco = fvg_en(h, l, atr, t, min_atr)
        if hueco is None:
            continue
        d, lo, hi = hueco
        if t + 1 < N:   # relleno: cuánto del hueco recorrió el precio después
            prof = (hi - l[t + 1:].min()) if d == 1 else (h[t + 1:].max() - lo)
        else:
            prof = 0.0
        pct = float(min(max(prof / (hi - lo), 0.0), 1.0))
        out.append({"dir": d, "idx": t, "idx_ini": t - 2, "idx_ifc": t - 2,   # idx_ifc: alias para reporte_smc.py
                    "bajo": lo, "alto": hi,
                    "pct_relleno": pct, "conocido_en": t,
                    "estado": "fresca" if pct <= 0 else ("rellena" if pct >= 1 else "parcial")})
    return out


def capa_eqhl(res):
    """EQH/EQL: dos pivotes confirmados a <= EQ_TOL_ATR (ya detectados en 'eqs'); línea desde el primero."""
    return [{"tipo": e["tipo"], "idx1": e["idx1"], "idx2": e["idx2"], "bajo": e["precio"], "alto": e["precio"],
             "conocido_en": e["conocido_en"]} for e in res["eqs"]]


def capa_irl_erl(res, df):
    """IRL = pivotes n=2 dentro del TR de trabajo; ERL = extremos del TR y strong/weak fuera de él.
    'sin_barrer' indica si alguna mecha posterior ya superó el nivel."""
    tr = res["tr_trabajo"]
    if tr is None:
        return []
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    out = []
    for i in res["irls"]:
        if i["idx"] >= tr["idx_ancla"] and tr["bajo"] < i["precio"] < tr["alto"]:
            out.append({"clase": "IRL", "tipo": i["tipo"], "idx": i["idx"], "bajo": i["precio"], "alto": i["precio"],
                        "conocido_en": i["conocido_en"],
                        "sin_barrer": _sin_barrer(i["precio"], i["idx"], i["tipo"], h, l)})
    for pt in res["puntos_erl"]:
        if not (tr["bajo"] < pt["precio"] < tr["alto"]):
            tipo = "alto" if pt["tipo"].endswith("high") else "bajo"
            out.append({"clase": "ERL", "tipo": tipo, "idx": pt["idx"], "bajo": pt["precio"], "alto": pt["precio"],
                        "conocido_en": pt["conocido_en"], "nombre": pt["tipo"],
                        "sin_barrer": _sin_barrer(pt["precio"], pt["idx"], tipo, h, l)})
    return out


def capa_albercas(df15, d1):
    """Máx/mín del D1 previo y de la W1 previa (derivada de D1) y si el precio ya los barrió."""
    if d1 is None or len(d1) == 0:
        return []
    dias = d1.index.normalize()
    hoy = df15.index[-1].normalize()
    h = df15["high"].to_numpy(float)
    l = df15["low"].to_numpy(float)
    dias15 = df15.index.normalize()
    out = []

    def agregar(nombre, nivel, tipo, desde):
        idx = int(np.argmax(np.asarray(dias15 >= desde)))
        barrido = bool((h[idx:].max() > nivel) if tipo == "alto" else (l[idx:].min() < nivel))
        out.append({"nombre": nombre, "tipo": tipo, "bajo": float(nivel), "alto": float(nivel),
                    "barrido": barrido, "idx_desde": idx, "conocido_en": idx})

    previos = d1[dias < hoy]
    if len(previos):
        agregar("PDH", previos["high"].iloc[-1], "alto", hoy)
        agregar("PDL", previos["low"].iloc[-1], "bajo", hoy)
    lunes = hoy - pd.Timedelta(days=int(hoy.weekday()))
    semana = d1[(dias < lunes) & (dias >= lunes - pd.Timedelta(days=7))]
    if len(semana):
        agregar("PWH", semana["high"].max(), "alto", lunes)
        agregar("PWL", semana["low"].min(), "bajo", lunes)
    return out


def capa_inducement(res, df15):
    """LG (mecha fuera, cierra dentro) de un pivote IRL (n=2). 'mediano' si el pivote es de M15-H1,
    'mayor' si es de H4. No existe 'menor' (no hay datos M1-M10)."""
    idx15 = df15.index
    h = df15["high"].to_numpy(float)
    l = df15["low"].to_numpy(float)
    c = df15["close"].to_numpy(float)
    N = len(h)
    out = []
    for tf, clase in (("M15", "mediano"), ("H1", "mediano"), ("H4", "mayor")):
        if tf not in res:
            continue
        r = res[tf]
        for p in r["irls"]:
            conocido = r["index"][p["conocido_en"]] + pd.Timedelta(minutes=MINUTOS_TF[tf])   # cierre de esa vela
            j0 = int(idx15.searchsorted(conocido))
            if j0 >= N:
                continue
            nivel = p["precio"]
            rotos = np.nonzero((h[j0:] > nivel) if p["tipo"] == "alto" else (l[j0:] < nivel))[0]
            if not len(rotos):
                continue
            j = j0 + int(rotos[0])
            if (c[j] <= nivel) if p["tipo"] == "alto" else (c[j] >= nivel):   # cierra dentro: LG
                out.append({"tf": tf, "clase": clase, "tipo": p["tipo"], "bajo": float(nivel), "alto": float(nivel),
                            "t_pivote": r["index"][p["idx"]], "idx_lg": j, "idx_vis": j, "conocido_en": j})
    return out


def capa_smt(res, precio):
    """Zona M15 viva contra el sesgo H1 y totalmente dentro de un POI H1 vivo de dirección opuesta."""
    if "H1" not in res:
        return []
    pois = candidatas(res["H1"], precio, k=10**6)
    out = []
    for z in candidatas(res["M15"], precio, k=10**6):
        if "H1" not in z["contra"]:
            continue
        for p in pois:
            if p["signo"] == -z["signo"] and z["bajo"] >= p["bajo"] and z["alto"] <= p["alto"]:
                out.append({"id": z["id"], "poi_h1": p["id"], "bajo": z["bajo"], "alto": z["alto"],
                            "conocido_en": z["idx_creacion"]})
                break
    return out


# =====================================================================
# Fase 3 — cada indicador se calcula en M15, H1 y H4 con SU temporalidad (df y res de esa temporalidad).
# calcular_capas devuelve {clave: {tf: [elementos]}}. Todo elemento lleva 'conocido_en' (índice de vela de su
# temporalidad en que se conoce) y, si evoluciona, 'eventos' = [(idx, nombre)]: nada en t usa velas > t.
# =====================================================================
FASE3_IMPLEMENTADAS = {"emas", "wick_poi", "fvg_breaker", "modelos_trampa", "trendline_liquidez", "figuras"}      # las demás claves se irán añadiendo, una por commit
FASE3_CLAVES = ("emas", "wick_poi", "fvg_breaker", "modelos_trampa", "trendline_liquidez", "figuras")


def capa_emas(df, r, cfg, tf):
    """#35f. Elementos:
      {"clase": "serie", "periodo", "serie": [precio | None], "conocido_en": 0}           (una por EMA)
      {"clase": "toque", "ema": periodo, "idx", "precio": EMA en esa vela, "conocido_en"}   círculo del color de la EMA
      {"clase": "cruce", "par": (rápida, lenta), "idx", "precio", "lleno": bool, "conocido_en"}  rombo (hueco = por cruzarse)
    Toque: |cierre − EMA| <= EMA_CERCA_ATR·ATR, solo la primera vez tras haber estado a > EMA_LEJOS_ATR·ATR.
    Cruce: cambia el signo de (rápida − lenta); por cruzarse: |dif| <= EMA_CRUCE_ATR·ATR y menor que hace
    EMA_ACERCA_VELAS velas (una sola marca por episodio)."""
    c = df["close"].to_numpy(float)
    atr = r["atr"]
    N = len(c)
    periodos = cfg["EMAS"]
    ema = {p: pd.Series(c).ewm(span=p, adjust=False).mean().to_numpy() for p in periodos}
    out = []
    for p in periodos:
        out.append({"clase": "serie", "periodo": p, "conocido_en": 0,
                    "serie": [None if t < p - 1 else float(ema[p][t]) for t in range(N)]})
        lejos = False
        for t in range(p, N):
            d = abs(c[t] - ema[p][t]) / atr[t] if atr[t] > 0 else 0.0
            if d > cfg["EMA_LEJOS_ATR"]:
                lejos = True
            elif d <= cfg["EMA_CERCA_ATR"] and lejos:
                out.append({"clase": "toque", "ema": p, "idx": t, "precio": float(ema[p][t]), "conocido_en": t})
                lejos = False
    k = cfg["EMA_ACERCA_VELAS"]
    for a, b in ((periodos[0], periodos[1]), (periodos[0], periodos[2]), (periodos[1], periodos[2])):
        dif = ema[a] - ema[b]
        cerca = False
        for t in range(max(b, k) + 1, N):
            if dif[t] * dif[t - 1] < 0:
                out.append({"clase": "cruce", "par": (a, b), "idx": t, "precio": float((ema[a][t] + ema[b][t]) / 2),
                            "lleno": True, "conocido_en": t})
                cerca = False
            elif abs(dif[t]) <= cfg["EMA_CRUCE_ATR"] * atr[t]:
                if not cerca and abs(dif[t]) < abs(dif[t - k]):
                    out.append({"clase": "cruce", "par": (a, b), "idx": t,
                                "precio": float((ema[a][t] + ema[b][t]) / 2), "lleno": False, "conocido_en": t})
                    cerca = True
            else:
                cerca = False
    return out


def _estados_zona(h, l, c, bajo, alto, signo, desde, edad_max):
    """Máquina de estados de un OB aplicada a una zona [bajo, alto] que nace en `desde` (fresca):
    toque = entrada tras >= 1 vela completa fuera; 2 toques o llegar al 50 % = mitigada; un cierre más allá del
    borde lejano = invalidada; pasada la edad máxima = vencida. Devuelve (estado, eventos, n_toques, primer_toque)."""
    medio = (bajo + alto) / 2
    estado, eventos, toques, primero = "fresca", [(desde, "fresca")], 0, None
    for t in range(desde + 1, len(c)):
        if t - desde > edad_max:
            estado = "vencida"; eventos.append((t, estado)); break
        if signo == 1:
            invalida, entra, previo_fuera, llega = c[t] < bajo, l[t] <= alto, l[t - 1] > alto, l[t] <= medio
        else:
            invalida, entra, previo_fuera, llega = c[t] > alto, h[t] >= bajo, h[t - 1] < bajo, h[t] >= medio
        if invalida:
            estado = "invalidada"; eventos.append((t, estado)); break
        if not entra:
            continue
        if previo_fuera:
            toques += 1
            primero = t if primero is None else primero
        if llega or toques >= 2:
            estado = "mitigada"; eventos.append((t, estado)); break
        if estado == "fresca":
            estado = "tocada"; eventos.append((t, estado))
    return estado, eventos, toques, primero


def capa_wick_poi(df, r, cfg, tf):
    """#35b Wick POI: vela de un pivote mayor (n=4) cuya mecha hacia el extremo mide >= WICK_MIN_ATR·ATR y >=
    WICK_MIN_RANGO del rango. Zona = de la punta de la mecha al borde del cuerpo; nace al confirmarse el pivote y
    sigue los estados de un OB. Pivote alto → zona de VENTA; bajo → COMPRA. Si esa mecha ya es la zona del Extremo
    (`mecha_poi`), no se repite aquí. Elemento: {"dir", "idx", "bajo", "alto", "conocido_en", "estado", "eventos",
    "idx_fin", "n_toques", "primer_toque"}."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = r["atr"]
    ya = {(z["idx_ob"], z["signo"]) for z in r["zonas"] if z["mecha_poi"]}
    out = []
    for pv in r["pivotes"]:
        i, alto_p = pv["idx"], pv["tipo"] == "alto"
        borde = max(o[i], c[i]) if alto_p else min(o[i], c[i])
        mecha = h[i] - borde if alto_p else borde - l[i]
        rango = h[i] - l[i]
        signo = -1 if alto_p else 1
        if rango <= 0 or mecha < cfg["WICK_MIN_ATR"] * atr[i] or mecha < cfg["WICK_MIN_RANGO"] * rango:
            continue
        if (i, signo) in ya:
            continue
        bajo, alto = (float(borde), float(h[i])) if alto_p else (float(l[i]), float(borde))
        estado, eventos, toques, primero = _estados_zona(h, l, c, bajo, alto, signo, pv["conocido_en"],
                                                         cfg["EDAD_MAX"][tf])
        fin = eventos[-1][0] if estado in ("mitigada", "invalidada", "vencida") else None
        out.append({"dir": signo, "idx": i, "bajo": bajo, "alto": alto, "conocido_en": pv["conocido_en"],
                    "estado": estado, "eventos": eventos, "idx_fin": fin, "n_toques": toques,
                    "primer_toque": primero})
    return out


def _primero(cond, desde):
    """Primer índice >= desde donde cond (array bool de toda la serie) es True, o None."""
    sub = cond[desde:]
    return int(desde + np.argmax(sub)) if desde < len(cond) and sub.any() else None


def capa_fvg_breaker(df, r, cfg, tf):
    """#35c FVG invertido: un FVG (>= FVG_MIN_ATR) que aún no se invirtió y tiene menos de EDAD_MAX velas se invierte
    cuando una vela CIERRA más allá de su borde lejano (alcista: close < bajo; bajista: close > alto). Conserva el
    rango y toma la dirección contraria. Se marca el primer retorno al rango (alcista invertido → resistencia: high
    >= bajo; bajista invertido → soporte: low <= alto) y vive hasta que una vela lo cierra al otro lado (close >
    alto / < bajo). Elemento: {"dir": nueva, "dir_orig", "idx_ini", "idx_fvg", "idx": vela de la inversión, "bajo",
    "alto", "conocido_en": idx, "eventos": [(idx, "invertido"), (t, "retorno"), (t, "cerrado")], "idx_ret",
    "idx_fin"}."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    edad = cfg["EDAD_MAX"][tf]
    out = []
    for g in capa_fvg(df, r["atr"], cfg["FVG_MIN_ATR"]):
        t0 = g["idx"]
        lim = min(len(c), t0 + 1 + edad)
        beyond = (c[:lim] < g["bajo"]) if g["dir"] == 1 else (c[:lim] > g["alto"])
        ti = _primero(beyond, t0 + 1)
        if ti is None:
            continue
        nueva = -g["dir"]
        retorno = (h >= g["bajo"]) if nueva == -1 else (l <= g["alto"])
        cierre = (c > g["alto"]) if nueva == -1 else (c < g["bajo"])
        tr_, tf_ = _primero(retorno, ti + 1), _primero(cierre, ti + 1)
        eventos = [(ti, "invertido")]
        if tr_ is not None:
            eventos.append((tr_, "retorno"))
        if tf_ is not None:
            eventos.append((tf_, "cerrado"))
        out.append({"dir": nueva, "dir_orig": g["dir"], "idx_ini": g["idx_ini"], "idx_fvg": t0, "idx": ti,
                    "bajo": g["bajo"], "alto": g["alto"], "conocido_en": ti, "eventos": sorted(eventos),
                    "idx_ret": tr_, "idx_fin": tf_})
    return out


def capa_ruptura_falsa(df, r, cfg, tf):
    """#35d Ruptura falsa: tras confirmarse un pivote mayor (n=4), la primera vela que CIERRA más allá de él y, dentro
    de las FALSA_VELAS siguientes, otra que cierra de vuelta dentro. Se marca en la vela del regreso. (En el LG solo
    rompe la mecha; aquí rompe el cierre.) Pivote alto roto → trampa alcista (dir −1: luego baja); bajo → dir +1.
    Elemento: {"dir", "tipo", "nivel", "idx_pivote", "idx_ruptura", "idx": vela del regreso, "conocido_en": idx}."""
    c = df["close"].to_numpy(float)
    N = len(c)
    out = []
    for pv in r["pivotes"]:
        alto = pv["tipo"] == "alto"
        fuera = (c > pv["precio"]) if alto else (c < pv["precio"])
        t = _primero(fuera, pv["conocido_en"] + 1)
        if t is None:
            continue
        dentro = ~fuera
        t2 = _primero(dentro[:min(N, t + 1 + cfg["FALSA_VELAS"])], t + 1)
        if t2 is None:
            continue
        out.append({"dir": -1 if alto else 1, "tipo": pv["tipo"], "nivel": pv["precio"], "idx_pivote": pv["idx"],
                    "idx_ruptura": t, "idx": t2, "conocido_en": t2})
    return out


def capa_trendline(df, r, cfg, tf):
    """#35 Trendline de liquidez. Une 3 pivotes menores (n=2) del mismo lado alineados: mínimos ascendentes
    (soporte) o máximos descendentes (resistencia). Al confirmarse el 3.º (t = conocido_en) se prueba, entre los
    TL_POOL pivotes anteriores del lado, la pareja (1.º, 2.º) cuya recta pasa a <= TL_TOL_ATR·ATR del 3.º y que no
    tiene ningún cierre más allá de ella entre el 1.º y t. Un pivote que cae sobre una línea viva solo la renueva.
    Vida: se prolonga a la derecha con la misma pendiente hasta TL_MEMORIA[tf] velas (1 semana) desde su último
    evento (3.º pivote, pivote que la renueva o barrido); un cierre más allá la rompe ("rota"). Barrido = la mecha
    sale y el cierre queda dentro (una vez por episodio). Elemento: {"tipo": "soporte"|"resistencia", "i0", "p0",
    "pendiente", "pivotes": [(idx, precio)]*3, "idx": idx del 3.º, "conocido_en", "eventos": [(t, "tercer pivote" |
    "pivote" | "barrido" | "rota" | "vence")], "idx_fin", "i1" (fin o última vela), "p1" (precio de la recta en i1)}."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    atr = r["atr"]
    N = len(c)
    mem, tol = cfg["TL_MEMORIA"][tf], cfg["TL_TOL_ATR"]
    por_t = {}
    for pv in r["irls"]:
        por_t.setdefault(pv["conocido_en"], []).append(pv)
    pool = {"alto": [], "bajo": []}
    lineas, vivas = [], []

    def y_en(ln, t):
        return ln["p0"] + ln["pendiente"] * (t - ln["i0"])

    for t in range(N):
        for ln in list(vivas):                                    # 1. vida de las líneas con la vela t
            if t - ln["ultimo"] > mem:
                ln["eventos"].append((t, "vence")); ln["idx_fin"] = t; vivas.remove(ln); continue
            y = y_en(ln, t)
            sop = ln["tipo"] == "soporte"
            rota = c[t] < y if sop else c[t] > y
            barre = (l[t] < y if sop else h[t] > y) and not rota
            if rota:
                ln["eventos"].append((t, "rota")); ln["idx_fin"] = t; vivas.remove(ln); continue
            if barre and not ln["fuera"]:
                ln["eventos"].append((t, "barrido")); ln["ultimo"] = t
            ln["fuera"] = barre
        for pv in por_t.get(t, []):                               # 2. pivotes menores confirmados en t
            lado = pv["tipo"]
            tipo = "soporte" if lado == "bajo" else "resistencia"
            renueva = [ln for ln in vivas if ln["tipo"] == tipo
                       and abs(pv["precio"] - y_en(ln, pv["idx"])) <= tol * atr[t]]
            for ln in renueva:
                ln["eventos"].append((t, "pivote")); ln["ultimo"] = t
            if not renueva:
                mejor = None
                for a, b in ((a, b) for k, a in enumerate(pool[lado][-cfg["TL_POOL"]:])
                             for b in pool[lado][-cfg["TL_POOL"]:][k + 1:]):
                    m = (b["precio"] - a["precio"]) / (b["idx"] - a["idx"])
                    if (m <= 0) if lado == "bajo" else (m >= 0):
                        continue
                    if (pv["precio"] <= b["precio"]) if lado == "bajo" else (pv["precio"] >= b["precio"]):
                        continue
                    dev = abs(pv["precio"] - (a["precio"] + m * (pv["idx"] - a["idx"])))
                    if dev > tol * atr[t]:
                        continue
                    xs = np.arange(a["idx"], t + 1)
                    recta = a["precio"] + m * (xs - a["idx"])
                    if np.any(c[a["idx"]:t + 1] < recta) if lado == "bajo" else np.any(c[a["idx"]:t + 1] > recta):
                        continue
                    if mejor is None or dev < mejor[0]:
                        mejor = (dev, a, b, m)
                if mejor is not None:
                    _, a, b, m = mejor
                    ln = {"tipo": tipo, "i0": a["idx"], "p0": a["precio"], "pendiente": float(m),
                          "pivotes": [(a["idx"], a["precio"]), (b["idx"], b["precio"]), (pv["idx"], pv["precio"])],
                          "idx": pv["idx"], "conocido_en": t, "eventos": [(t, "tercer pivote")], "idx_fin": None,
                          "ultimo": t, "fuera": False}
                    lineas.append(ln); vivas.append(ln)
            pool[lado].append(pv)
    for ln in lineas:
        ln["i1"] = ln["idx_fin"] if ln["idx_fin"] is not None else N - 1
        ln["p1"] = float(ln["p0"] + ln["pendiente"] * (ln["i1"] - ln["i0"]))
        del ln["ultimo"], ln["fuera"]
    return lineas


def _u(cfg, clave, tf):
    """Umbral por temporalidad: un dict {tf: valor} o un escalar para las tres."""
    v = cfg[clave]
    return v[tf] if isinstance(v, dict) else v


def _recta(p1, p2):
    """(pendiente, f(xs)) de la recta por dos puntos (idx, precio)."""
    (i1, y1), (i2, y2) = p1, p2
    m = (y2 - y1) / (i2 - i1)
    return m, (lambda xs: y1 + m * (np.asarray(xs, float) - i1))


def _final_figura(c, t0, largo, arriba, abajo, vence_x):
    """Fin de una figura confirmada en t0 con `largo` velas de longitud. `arriba` / `abajo`: f(xs) de la línea cuya
    ruptura por un cierre (arriba: close > f; abajo: close < f) la completa, o None. Rompe en <= t0 + vence_x·largo →
    (idx, "completa", ±1); si no, en t0 + vence_x·largo + 1 → (idx, "vencida", 0); si aún no llegó: None."""
    N = len(c)
    hi = min(N - 1, t0 + int(vence_x * largo))
    if hi > t0:
        xs = np.arange(t0 + 1, hi + 1)
        sube = (c[xs] > arriba(xs)) if arriba else np.zeros(len(xs), bool)
        baja = (c[xs] < abajo(xs)) if abajo else np.zeros(len(xs), bool)
        k = np.argmax(sube | baja)
        if (sube | baja)[k]:
            return int(xs[k]), "completa", 1 if sube[k] else -1
    tv = t0 + int(vence_x * largo) + 1
    return (tv, "vencida", 0) if tv <= N - 1 else None


def capa_figuras(df, r, cfg, tf):
    """#35e Figuras con pivotes mayores (n=4); todo con velas <= t (cada figura nace al confirmarse su último pivote,
    `conocido_en`). Umbrales por temporalidad en CONFIG (ver FIG_*, DT_*, HCH_*, FLAG_*).
      Paso 1 (cuello): doble techo/suelo, triple techo/suelo (3 pivotes a <= DT_TOL_ATR, >= DT_SEP_VELAS entre cada par,
        valle/pico de >= DT_VALLE_ATR entre ellos; cuello = el valle más bajo / pico más alto), hombro-cabeza-hombro y su
        inverso.
      Paso 2 (dos líneas): línea superior por 2-3 máximos sucesivos e inferior por 2-3 mínimos sucesivos (intermedios a
        <= FIG_TOL_ATR de su recta, sin cierres fuera de las líneas); se clasifican por pendiente (ATR por 10 velas;
        «plana» <= FIG_PLANA): rect, canal (paralelas <= FIG_PARALELO), tri_a / tri_d / tri_s, cuna_a / cuna_d; y la
        bandera (impulso >= FLAG_IMPULSO_ATR en <= FLAG_IMPULSO_VELAS velas seguido de un canal en contra de
        FLAG_MIN_VELAS–FLAG_MAX_VELAS velas con retroceso <= FLAG_RETROCESO).
      Estado: «en formación» hasta que un cierre rompe una línea o el cuello («completa», con `ruptura_dir`); si no rompe
        en FIG_VENCE_X veces su longitud, «vencida».
    Elemento: {"figura", "dir" (sesgo −1/0/+1), "pivotes": [(idx, precio)], "cuello": [(idx, precio)] (paso 1),
    "sup"/"inf": [(idx, precio)]*2 (paso 2), "conocido_en", "idx_ini", "eventos": [(t, "completa"|"vencida")],
    "idx_fin", "estado", "ruptura_dir"}."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    atr = r["atr"]
    N = len(c)
    u = lambda k: _u(cfg, k, tf)
    out = []

    def agregar(fig, t0, arriba, abajo):
        idxs = [i for i, _ in fig["pivotes"]]
        fin = _final_figura(c, t0, max(idxs) - min(idxs), arriba, abajo, u("FIG_VENCE_X"))
        fig.update({"conocido_en": t0, "idx_ini": min(idxs), "eventos": [(fin[0], fin[1])] if fin else [],
                    "idx_fin": fin[0] if fin else None, "estado": fin[1] if fin else "en formación",
                    "ruptura_dir": fin[2] if fin else 0})
        out.append(fig)
        return fig

    # ---------------- paso 1: figuras con cuello ----------------
    for lado in ("alto", "bajo"):
        techo = lado == "alto"
        pv = [x for x in r["pivotes"] if x["tipo"] == lado]
        interior = (lambda a, b: (int(a + 1 + np.argmin(l[a + 1:b])), float(l[a + 1:b].min()))) if techo else \
                   (lambda a, b: (int(a + 1 + np.argmax(h[a + 1:b])), float(h[a + 1:b].max())))
        cierra = (lambda f: (None, f)) if techo else (lambda f: (f, None))      # el techo se completa hacia abajo

        def hay_valle(a, b, t):
            iv, valle = interior(a["idx"], b["idx"])
            altura = (min(a["precio"], b["precio"]) - valle) if techo else (valle - max(a["precio"], b["precio"]))
            return (iv, valle) if altura >= u("DT_VALLE_ATR") * atr[t] else None

        for a, b in zip(pv, pv[1:]):                                         # doble techo / suelo
            t = b["conocido_en"]
            if (b["idx"] - a["idx"] < max(u("DT_SEP_VELAS"), 2)
                    or abs(a["precio"] - b["precio"]) > u("DT_TOL_ATR") * atr[t]):
                continue
            valle = hay_valle(a, b, t)
            if valle is None:
                continue
            cuello = [valle]
            agregar({"figura": "doble_techo" if techo else "doble_suelo", "dir": -1 if techo else 1,
                     "pivotes": [(a["idx"], a["precio"]), (b["idx"], b["precio"])], "cuello": cuello}, t,
                    *cierra(lambda xs, y=valle[1]: np.full(len(xs), y)))
        for a, b, d in zip(pv, pv[1:], pv[2:]):                              # triple techo / suelo
            t = d["conocido_en"]
            precios = [a["precio"], b["precio"], d["precio"]]
            if max(precios) - min(precios) > u("DT_TOL_ATR") * atr[t]:
                continue
            if b["idx"] - a["idx"] < u("DT_SEP_VELAS") or d["idx"] - b["idx"] < u("DT_SEP_VELAS"):
                continue
            v1, v2 = hay_valle(a, b, t), hay_valle(b, d, t)
            if v1 is None or v2 is None:
                continue
            cuello = [min(v1, v2, key=lambda q: q[1]) if techo else max(v1, v2, key=lambda q: q[1])]
            agregar({"figura": "triple_techo" if techo else "triple_suelo", "dir": -1 if techo else 1,
                     "pivotes": [(x["idx"], x["precio"]) for x in (a, b, d)], "cuello": cuello}, t,
                    *cierra(lambda xs, y=cuello[0][1]: np.full(len(xs), y)))
        for i_, d_, e_ in zip(pv, pv[1:], pv[2:]):                           # hombro-cabeza-hombro
            t = e_["conocido_en"]
            hombros = (i_["precio"], e_["precio"])
            sobre = (d_["precio"] - max(hombros)) if techo else (min(hombros) - d_["precio"])
            if (sobre < u("HCH_CABEZA_ATR") * atr[t]
                    or abs(i_["precio"] - e_["precio"]) > u("HCH_HOMBROS_ATR") * atr[t]):
                continue
            if d_["idx"] - i_["idx"] < 2 or e_["idx"] - d_["idx"] < 2:
                continue
            cuello = [interior(i_["idx"], d_["idx"]), interior(d_["idx"], e_["idx"])]
            if cuello[0][0] == cuello[1][0]:
                continue
            agregar({"figura": "hch" if techo else "hch_inverso", "dir": -1 if techo else 1,
                     "pivotes": [(x["idx"], x["precio"]) for x in (i_, d_, e_)], "cuello": cuello}, t,
                    *cierra(_recta(*cuello)[1]))

    # ---------------- paso 2: figuras de dos líneas ----------------
    def lineas_de(seq, tol):
        """((i1, p1), (i2, p2), f, m) por el primero y el último de `seq`, o None si algún pivote intermedio queda a
        más de `tol` de la recta."""
        p1, p2 = (seq[0]["idx"], seq[0]["precio"]), (seq[-1]["idx"], seq[-1]["precio"])
        m, f = _recta(p1, p2)
        if any(abs(x["precio"] - f([x["idx"]])[0]) > tol for x in seq[1:-1]):
            return None
        return p1, p2, f, m

    def clasificar(su, sl):
        pl, par = u("FIG_PLANA"), u("FIG_PARALELO")
        sp, ip = abs(su) <= pl, abs(sl) <= pl
        if sp and ip:
            return "rect", 0
        if abs(su - sl) <= par * max(abs(su), abs(sl)):
            return "canal", 0
        if sp and sl > pl:
            return "tri_a", 1
        if ip and su < -pl:
            return "tri_d", -1
        if su < -pl and sl > pl:
            return "tri_s", 0
        if su < sl and su > pl and sl > pl:
            return "cuna_a", -1
        if su < sl and su < -pl and sl < -pl:
            return "cuna_d", 1
        return None                                                       # se abre (no converge): no es figura

    todos = sorted(r["pivotes"], key=lambda x: (x["conocido_en"], x["idx"]))
    vistos = {"alto": [], "bajo": []}
    dosl = []                                                              # (conjunto de idx, idx_fin) de las emitidas
    for pv in todos:
        t = pv["conocido_en"]
        vistos[pv["tipo"]].append(pv)
        otro = "bajo" if pv["tipo"] == "alto" else "alto"
        tol = u("FIG_TOL_ATR") * atr[t]
        for ka, kb in ((3, 3), (3, 2), (2, 3), (2, 2)):
            sa = vistos["alto"][-ka:] if len(vistos["alto"]) >= ka else None
            sb = vistos["bajo"][-kb:] if len(vistos["bajo"]) >= kb else None
            if sa is None or sb is None:
                continue
            if pv["idx"] not in {x["idx"] for x in (sa if pv["tipo"] == "alto" else sb)}:
                continue
            if (sa if pv["tipo"] == "alto" else sb)[-1]["idx"] != pv["idx"]:
                continue
            ls, li = lineas_de(sa, tol), lineas_de(sb, tol)
            if ls is None or li is None:
                continue
            i_s = max(sa[0]["idx"], sb[0]["idx"])
            if i_s >= min(sa[-1]["idx"], sb[-1]["idx"]):
                continue
            xs = np.arange(i_s, t + 1)
            fs, fi = ls[2], li[2]
            if np.any(fs(xs) <= fi(xs)) or np.any(c[i_s:t + 1] > fs(xs) + tol) or np.any(c[i_s:t + 1] < fi(xs) - tol):
                continue
            tipo = clasificar(ls[3] * 10 / atr[t], li[3] * 10 / atr[t])
            if tipo is None:
                continue
            idxs = {x["idx"] for x in sa + sb}
            if any(idxs & prev and (fin is None or fin > t) for prev, fin in dosl):
                continue
            fig = agregar({"figura": tipo[0], "dir": tipo[1],
                           "pivotes": sorted((x["idx"], x["precio"]) for x in sa + sb),
                           "cuello": [], "sup": [ls[0], ls[1]], "inf": [li[0], li[1]]}, t, fs, fi)
            dosl.append((idxs, fig["idx_fin"]))
            break

    # ---------------- bandera ----------------
    orden = sorted(r["pivotes"], key=lambda x: x["idx"])
    for a, b in zip(orden, orden[1:]):
        if a["tipo"] == b["tipo"]:
            continue
        mov = b["precio"] - a["precio"]
        tb = b["conocido_en"]
        if abs(mov) < u("FLAG_IMPULSO_ATR") * atr[tb] or b["idx"] - a["idx"] > u("FLAG_IMPULSO_VELAS"):
            continue
        alc = mov > 0
        post = [x for x in orden if b["idx"] < x["idx"] <= b["idx"] + u("FLAG_MAX_VELAS")]
        for j in range(len(post)):
            cand = post[:j + 1]
            t = cand[-1]["conocido_en"]
            sup = ([b] if alc else []) + [x for x in cand if x["tipo"] == "alto"]
            inf = ([] if alc else [b]) + [x for x in cand if x["tipo"] == "bajo"]
            largo = cand[-1]["idx"] - b["idx"]
            if len(sup) < 2 or len(inf) < 2 or largo < u("FLAG_MIN_VELAS"):
                continue
            ret = (b["precio"] - min(x["precio"] for x in inf)) if alc else (max(x["precio"] for x in sup) - b["precio"])
            if ret > u("FLAG_RETROCESO") * abs(mov):
                continue
            tol = u("FIG_TOL_ATR") * atr[t]
            ls, li = lineas_de(sup, tol), lineas_de(inf, tol)
            if ls is None or li is None:
                continue
            su, sl = ls[3] * 10 / atr[t], li[3] * 10 / atr[t]
            en_contra = (su < 0 and sl < 0) if alc else (su > 0 and sl > 0)
            if not en_contra or abs(su - sl) > u("FIG_PARALELO") * max(abs(su), abs(sl)):
                continue
            xs = np.arange(b["idx"], t + 1)
            if (np.any(ls[2](xs) <= li[2](xs)) or np.any(c[b["idx"]:t + 1] > ls[2](xs) + tol)
                    or np.any(c[b["idx"]:t + 1] < li[2](xs) - tol)):
                continue
            agregar({"figura": "bandera", "dir": 1 if alc else -1,
                     "pivotes": [(a["idx"], a["precio"]), (b["idx"], b["precio"])]
                                + [(x["idx"], x["precio"]) for x in cand],
                     "cuello": [], "sup": [ls[0], ls[1]], "inf": [li[0], li[1]]}, t, ls[2], li[2])
            break
    return sorted(out, key=lambda x: (x["conocido_en"], x["figura"]))


def _fase3(clave, res, dfs, cfg):
    fn = {"emas": capa_emas, "wick_poi": globals().get("capa_wick_poi"),
          "fvg_breaker": globals().get("capa_fvg_breaker"), "modelos_trampa": globals().get("capa_ruptura_falsa"),
          "trendline_liquidez": globals().get("capa_trendline"), "figuras": globals().get("capa_figuras")}[clave]
    return {tf: fn(dfs[tf], res[tf], cfg, tf) for tf in ("M15", "H1", "H4") if tf in res and tf in dfs}


def calcular_capas(res, dfs, activas, cfg=None):
    """Elementos de las capas de la Fase 2 pedidas en 'activas' (set de claves de CONFIG["CAPAS"])."""
    cfg = {**CONFIG, **(cfg or {})}
    m15, df15 = res["M15"], dfs["M15"]
    precio = float(df15["close"].iloc[-1])
    capas = {}
    if "fvg" in activas:
        capas["fvg"] = capa_fvg(df15, m15["atr"], cfg["FVG_MIN_ATR"])
    if "eqhl" in activas:
        capas["eqhl"] = capa_eqhl(m15)
    if "irl_erl" in activas:
        capas["irl_erl"] = capa_irl_erl(m15, df15)
    if "albercas" in activas:
        capas["albercas"] = capa_albercas(df15, dfs.get("D1"))
    if "inducement" in activas:
        capas["inducement"] = capa_inducement(res, df15)
    if "smt" in activas:
        capas["smt"] = capa_smt(res, precio)
    for clave in FASE3_CLAVES:
        if clave in activas and clave in FASE3_IMPLEMENTADAS:
            capas[clave] = _fase3(clave, res, dfs, cfg)
    return capas


def seleccionar_capa(elementos, precio, y_min, y_max, desde_idx=0, k=None):
    """Vigentes (FVG no rellenado, IRL/ERL sin barrer), visibles en el eje y en la ventana, y los k más
    cercanos al precio."""
    k = k or CONFIG["CAPA_MAX_ELEMENTOS"]

    def vigente(e):
        return (e.get("estado") != "rellena" and e.get("sin_barrer", True)
                and e["alto"] >= y_min and e["bajo"] <= y_max and e.get("idx_vis", desde_idx) >= desde_idx)

    def dist(e):
        return 0.0 if e["bajo"] <= precio <= e["alto"] else min(abs(precio - e["alto"]), abs(precio - e["bajo"]))
    return sorted([e for e in elementos if vigente(e)], key=dist)[:k]
