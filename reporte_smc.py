"""Reporte SMC "lite" basado en el visor: datos -> núcleo -> JSON de capas -> página HTML -> PNG (Playwright) -> Telegram.

Una sola imagen M15 de las últimas 400 velas con SOLO las capas #12 OB Extremo, #13 OB Decisional, #14b OB + FVG,
#21 RSI + divergencia (con su panel) y #35e Figuras; el texto va de pie de foto (máx. 1024 caracteres).
La página es la misma del laboratorio (smc_visor.py) en «modo imagen»; el PNG lo saca Chromium sin ventana.

Uso:
    python reporte_smc.py --dry-run                      # guarda reporte_smc.png y reporte_smc.html, no envía
    python reporte_smc.py --simbolo BOOM1000 --dry-run
Requiere: pip install playwright && playwright install chromium
Sin --dry-run necesita TELEGRAM_TOKEN y TELEGRAM_CHAT_ID.
"""
import argparse
import asyncio
import os
import sys
import threading

import pandas as pd
import requests

import smc_nucleo as smc
import smc_visor as visor
from datos_smc import ErrorDescarga, cargar_cache, derivar_datos, descargar_m15_derivado, guardar_cache

SIMBOLO = "BOOM500"
NOMBRE_ACTIVO = smc.CONFIG["ACTIVOS"][SIMBOLO]["nombre"]
LIMITE_CAPTION = 1024           # máximo de texto de una foto en Telegram
FIN_MENSAJE = "No es señal de entrada."
CAPAS_LITE = ("12", "13", "14b", "21", "35e")          # únicas capas encendidas en la imagen
VELAS_RSI_DIV = 20              # divergencia «activa»: la del OB de las últimas 20 velas
VELAS_FIGURAS = 50              # figuras con su evento (confirmación o ruptura) en las últimas 50 velas
MAX_FIGURAS = 5
MESES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")
FLECHA = {"alcista": "↑", "bajista": "↓"}          # 'rango' (u otro) -> ↔


# =====================================================================
# Pie de foto
# =====================================================================
def encabezado_sesgo(res):
    f = lambda tf: FLECHA.get(res[tf]["sesgo"], "↔")
    return f"Sesgo: H4 {f('H4')} · H1 {f('H1')}"


def distancia_pct(z, precio):
    """% del precio entre el precio y el borde más cercano de la zona (0 si el precio está dentro)."""
    if z["bajo"] <= precio <= z["alto"]:
        return 0.0
    return min(abs(precio - z["bajo"]), abs(precio - z["alto"])) / precio * 100


def linea_zona(n, z, con_fvg, precio):
    tipo = "EXT" if z["tipo"] == "Extremo" else "DEC"
    d = distancia_pct(z, precio)
    partes = [str(n), f"{z['bajo']:.0f}–{z['alto']:.0f}", tipo] + (["+FVG"] if con_fvg else []) \
        + ["en la zona" if d == 0 else f"a {d:.1f} %"]
    return " · ".join(partes)


def linea_rsi(v):
    """RSI 14 actual y la divergencia activa (la de un OB de las últimas VELAS_RSI_DIV velas), si la hay."""
    ult = len(v.df) - 1
    valor = v.rsi[-1]
    texto = "RSI 14: " + ("—" if pd.isna(valor) else f"{valor:.0f}")
    activas = [z for z in v.m15["zonas"] if z["div_rsi"] and ult - z["div_ref"]["idx"] <= VELAS_RSI_DIV]
    if activas:
        z = max(activas, key=lambda w: w["div_ref"]["idx"])
        texto += (f" · divergencia {'alcista' if z['signo'] == 1 else 'bajista'} "
                  f"(hace {ult - z['div_ref']['idx']} velas)")
    return texto


def linea_figuras(v):
    """Figuras (#35e) en formación o completas con su evento en las últimas VELAS_FIGURAS velas, las más
    recientes primero: «DT completa ↓ (hace 12 velas)»; None si no hay."""
    ult = len(v.df) - 1
    fila = []
    for e in v.f3.get("figuras", []):
        if e["estado"] == "vencida":
            continue
        ref = e["idx_fin"] if e["estado"] == "completa" else e["conocido_en"]
        if ult - ref > VELAS_FIGURAS:
            continue
        estado = "completa " + visor.FLECHA_RUPTURA[e["ruptura_dir"]] if e["estado"] == "completa" else "en formación"
        fila.append((ref, f"{visor.ETIQUETA_FIGURA[e['figura']]} {estado} (hace {ult - ref} velas)"))
    if not fila:
        return None
    fila.sort(key=lambda x: -x[0])
    return "Figuras: " + " · ".join(t for _, t in fila[:MAX_FIGURAS])


def armar_mensaje(res, v, hora, nombre=NOMBRE_ACTIVO, limite=LIMITE_CAPTION):
    """Pie de foto. `v` = visor.Vista M15 (misma numeración N que las etiquetas del gráfico). Orden: título, sesgo,
    COMPRA, VENTA, RSI, figuras, aviso. Si pasa de `limite` se quita primero la línea de figuras; si aún así no cabe,
    se acortan las zonas más lejanas (con «+N más»), nunca el resto."""
    precio = v.precio
    con_fvg = {z["id"] for _, z, *_ in visor.pares_ob_fvg(v)}
    cabeza = [f"📊 {nombre} M15 · {hora.day} {MESES[hora.month - 1]} {hora:%H:%M} UTC · Precio {precio:.0f}",
              encabezado_sesgo(res)]
    bloques = []
    for dir_, icono in (("COMPRA", "🟢"), ("VENTA", "🔴")):
        lineas = [linea_zona(n, z, z["id"] in con_fvg, precio) for n, z in v.vivas if z["dir"] == dir_]
        if lineas:
            bloques.append((f"{icono} {dir_}", lineas))
    cola = [linea_rsi(v)]
    figuras = linea_figuras(v)

    def armar(con_figuras, recorte):
        partes = list(cabeza)
        for titulo, lineas in bloques:
            partes.append(titulo)
            partes += lineas[:len(lineas) - recorte.get(titulo, 0)]
            if recorte.get(titulo):
                partes.append(f"+{recorte[titulo]} más")
        partes += cola + ([figuras] if con_figuras and figuras else []) + [FIN_MENSAJE]
        return "\n".join(partes)

    texto = armar(True, {})
    if len(texto) <= limite:
        return texto
    texto = armar(False, {})
    recorte = {}
    while len(texto) > limite and any(len(l) - recorte.get(t, 0) > 1 for t, l in bloques):
        # quita la zona más lejana del bloque más largo
        t = max(bloques, key=lambda b: len(b[1]) - recorte.get(b[0], 0))[0]
        recorte[t] = recorte.get(t, 0) + 1
        texto = armar(False, recorte)
    return texto


# =====================================================================
# Página y PNG
# =====================================================================
def construir_html(dfs, res, elementos, v, nombre, n_velas):
    """Página en modo imagen: SOLO M15 (las demás temporalidades solo sirven para el sesgo), n_velas visibles."""
    titulo = f"{nombre} M15 · {v.df.index[-1]:%Y-%m-%d %H:%M} UTC · H1 {res['H1']['sesgo']} · H4 {res['H4']['sesgo']}"
    d = visor.datos_tf(dfs, res, elementos, "M15", titulo, smc.CONFIG["CAPA_MAX_ELEMENTOS"])
    d["velas_iniciales"] = n_velas
    return visor.pagina({"titulo": titulo, "tfs": {"M15": d}, "grupos": list(visor.GRUPOS)})


def url_imagen(ruta_html):
    return "file:///" + os.path.abspath(ruta_html).replace("\\", "/").lstrip("/") + \
        "#tf=M15&modo=imagen&capas=" + ",".join(CAPAS_LITE)


async def capturar_png(ruta_html, ruta_png, timeout_s, ancho=1600, alto=900, escala=2):
    """Abre la página con Chromium sin ventana y guarda la captura cuando el gráfico avisa `window.__listo`.
    Falla con ErrorReporte si Playwright no está, si la página lanza un error JS o si se agota `timeout_s`."""
    try:
        from playwright.async_api import async_playwright
    except ImportError as e:
        raise ErrorReporte("falta playwright (pip install playwright && playwright install chromium)") from e
    errores = []

    async def _trabajo():
        async with async_playwright() as pw:
            nav = await pw.chromium.launch(headless=True, args=["--no-sandbox"])
            try:
                pagina = await nav.new_page(viewport={"width": ancho, "height": alto}, device_scale_factor=escala)
                pagina.on("pageerror", lambda e: errores.append(str(e)))
                await pagina.goto(url_imagen(ruta_html))
                await pagina.wait_for_function("window.__listo === true", timeout=timeout_s * 1000)
                if errores:
                    raise ErrorReporte(f"la página del gráfico falló: {errores[0]}")
                await pagina.screenshot(path=ruta_png)
            finally:
                await nav.close()

    try:
        await asyncio.wait_for(_trabajo(), timeout_s + 5)
    except ErrorReporte:
        raise
    except asyncio.TimeoutError as e:
        raise ErrorReporte(f"Chromium no terminó el gráfico (más de {timeout_s:.0f} s)") from e
    except Exception as e:
        if errores:
            raise ErrorReporte(f"la página del gráfico falló: {errores[0]}") from e
        raise ErrorReporte(f"no se pudo generar el PNG (¿playwright / chromium?): {e!r}") from e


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
    ap = argparse.ArgumentParser(description="Reporte SMC lite (imagen del visor + pie de foto)")
    ap.add_argument("--dry-run", action="store_true",
                    help="no envía a Telegram; guarda PNG y HTML en local (y usa/crea la caché de velas)")
    ap.add_argument("--velas-grafico", type=int, default=400)
    ap.add_argument("--simbolo", default=SIMBOLO, choices=list(smc.CONFIG["ACTIVOS"]),
                    help="activo de CONFIG[\"ACTIVOS\"] (por defecto BOOM500)")
    ap.add_argument("--modo-largo", action="store_true",
                    help="8 reintentos (20 s x intento) y timeout global de 540 s, en vez del perfil de producción")
    ap.add_argument("--sin-cache", action="store_true",
                    help="con --dry-run: ignora la caché y vuelve a descargar")
    return ap.parse_args(argv)


def perfil_de_red(cfg, args):
    return cfg["RED_LARGO"] if args.modo_largo else cfg["RED"]


async def obtener_datos(args, cfg, red, progreso):
    """{M15, H1, H4, D1}: M15 = 5000 velas y el resto derivado. Con --dry-run reutiliza la caché (< 1 h; solo guarda
    M15) y guarda la descarga."""
    activo = cfg["ACTIVOS"][args.simbolo]
    if args.dry_run and not args.sin_cache:
        c = cargar_cache(activo["cache"], tfs=("M15",), max_edad_s=cfg["CACHE_MAX_EDAD_S"])
        if c:
            print(f"♻️ --dry-run: uso las velas en caché ({c[1] / 60:.0f} min de antigüedad); "
                  f"--sin-cache fuerza una descarga nueva.")
            return derivar_datos(c[0]["M15"])
    dfs, m15 = await descargar_m15_derivado(activo["codigo"], red=red, progreso=progreso)
    if args.dry_run:
        try:
            guardar_cache(activo["cache"], {"M15": m15})
        except OSError as e:
            print(f"⚠️ No se pudo guardar la caché: {e!r}")
    return dfs


async def principal(args, cfg, red, progreso, token, chat_id):
    if os.getenv("DERIV_TOKEN"):
        print("🕵️ DERIV_TOKEN detectado (el endpoint público no lo necesita).")
    if not args.dry_run and not (token and chat_id):
        raise ErrorReporte("faltan TELEGRAM_TOKEN / TELEGRAM_CHAT_ID (usa --dry-run para probar sin enviar)")

    activo = cfg["ACTIVOS"][args.simbolo]
    dfs = await obtener_datos(args, cfg, red, progreso)

    print("🧠 Calculando estructura, zonas y capas...")
    res, elementos = visor.analizar(dfs)
    v = visor.Vista(dfs, res, elementos, args.velas_grafico, cfg["CAPA_MAX_ELEMENTOS"], 0)
    mensaje = armar_mensaje(res, v, dfs["M15"].index[-1], activo["nombre"])
    print("\n" + mensaje + "\n")
    print(f"(precio actual {v.precio:.2f} | zonas M15 {len(res['M15']['zonas'])} | vivas {len(v.vivas)} | "
          f"velas M15 {len(dfs['M15'])})")

    ruta_html, ruta_png = activo["html"], activo["png"]
    with open(ruta_html, "w", encoding="utf-8") as f:
        f.write(construir_html(dfs, res, elementos, v, activo["nombre"], args.velas_grafico))
    if args.dry_run:
        print(f"💾 HTML guardado: {os.path.abspath(ruta_html)}")
    await capturar_png(ruta_html, ruta_png, cfg["TIMEOUT_PNG_S"])
    print(f"✅ PNG guardado: {os.path.abspath(ruta_png)}")
    if not args.dry_run:
        try:
            os.remove(ruta_html)       # solo se conserva en --dry-run
        except OSError:
            pass

    if args.dry_run:
        print("🧪 --dry-run: no se envía nada a Telegram.")
        return
    print("📲 Enviando a Telegram...")
    if not enviar_telegram(token, chat_id, ruta_png, mensaje):
        raise ErrorReporte("Telegram rechazó el envío del reporte (revisa token y chat)")
    print("✅ Enviado.")


def correr(args, timeout=None):
    """Ejecuta el reporte. Devuelve el código de salida: 0 = ok; 1 = falló (y se avisó a Telegram)."""
    cfg = smc.CONFIG
    red = perfil_de_red(cfg, args)
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    progreso = {}
    limite = timeout if timeout is not None else red["TIMEOUT_GLOBAL_S"] - red["MARGEN_TIMEOUT_S"]
    try:
        asyncio.run(asyncio.wait_for(
            principal(args, cfg, red, progreso, token, chat_id), timeout=limite))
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
        # Último recurso: si el bucle de eventos queda bloqueado, ni wait_for ni asyncio.run terminan.
        if not _AVISADO.is_set():
            notificar_error(f"el proceso no terminó en {_red['TIMEOUT_GLOBAL_S']}s (watchdog)",
                            os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), argumentos.dry_run,
                            nombre=smc.CONFIG["ACTIVOS"][argumentos.simbolo]["nombre"])
        os._exit(1)

    vigilante = threading.Timer(_red["TIMEOUT_GLOBAL_S"], _matar_por_cuelgue)
    vigilante.daemon = True
    vigilante.start()
    sys.exit(correr(argumentos))
