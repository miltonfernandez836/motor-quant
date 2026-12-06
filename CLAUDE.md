# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

La especificación vigente está en ESPECIFICACION_SMC.md; manda sobre el código actual.

## Overview

Quantitative "Smart Money Concepts" (SMC) backtest/report bot for Deriv synthetic indices (V75 = `R_75`, `BOOM500`, `BOOM1000`). Each `reporte_*.py` script downloads 5000 15‑min candles from the Deriv API, detects Order Blocks (OB) after a break of structure, backtests them, renders a Plotly chart, and sends the stats + image to Telegram. Code, comments and output are in Spanish.

## Commands

No build/lint/test setup exists. Python deps (mirrors `.github/workflows/bot_diario.yml`; there is no `requirements.txt`):

```
pip install websockets pandas numpy "plotly<6" requests kaleido==0.2.1
```

Run a report (needs env vars `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID`; without them the Telegram `requests.post` fails and the script exits 1):

```
python reporte_v75.py      # also: reporte_boom500.py, reporte_boom1000.py
```

Locally, image export needs `kaleido`; without it the scripts run download + backtest and then fail at `fig.write_image`.

CI: `.github/workflows/bot_diario.yml` is **`workflow_dispatch` only** — an external cron service triggers it, so do not add a `schedule:`. Python 3.10, 10‑minute timeout, runs the three reports (`reporte_v75.py`, `reporte_boom500.py`, `reporte_boom1000.py`) independently and fails the job if any fails. Secrets: `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` (`DER_TOK` is no longer used). Don't use `cache: 'pip'` in `setup-python` (no requirements file → step errors).

## Architecture

- **Data source (`deriv_datos.py`)**: `descargar_velas(simbolo, granularidad, cantidad)` uses Deriv's public, token‑less WebSocket `wss://api.derivws.com/trading/v1/options/ws/public`. The legacy endpoints (`ws.derivws.com` / `ws.binaryws.com`, `app_id=1089`, `python-deriv-api`) return HTTP 520 and hang — don't go back to them. The new endpoint caps at 1000 candles per request, so the function paginates backwards via `end`.
- **The three `reporte_*.py` scripts are near-identical copies** (`reporte_boom500.py` and `reporte_v75.py` differ only in `ACTIVO`, report title and output image name; `reporte_boom1000.py` has its own hard-coded IA thresholds). There is no shared backtest module — a logic fix must be applied to every copy.
- Each script has two parts:
  1. `motor_principal()` — calls `descargar_velas` (`ACTIVO`, `INTERVALO=900`, `CANTIDAD=5000`) and computes sensors: RSI(14), swing `Pico`/`Valle` (rolling window `2n+1`, n=4), `FVG_Alcista`/`FVG_Bajista`. Returns `None` on error.
  2. `main()` — the "Juez": iterates candles; a close beyond the last swing high/low (BOS) plus an FVG within 5 candles of the OB defines a buy/sell OB. Entry = OB edge, SL = opposite edge, TP = 2R. Outcome simulated forward (Win/Loss/Pendiente).
- Error handling: any failure (no data, 120 s `asyncio.wait_for` timeout, Telegram non‑200) ends with `sys.exit(1)` so the Actions job shows red. Don't reintroduce a blanket `sys.exit(0)`.
- Setups are labelled `⭐` (base), `⭐F` (OB in discount/premium half), `⭐R` (RSI divergence), `⭐FR` (both); `👁️` marks the hard-coded "IA" filter. Win/loss counters are kept separately for buys (`_c`) and sells (`_v`) and per label.
- The "IA" filter is a decision tree with thresholds **hard-coded per asset** (e.g. `cuerpo_bos <= 252.63`, `156.10 < tamano_ob <= 173.55` in BOOM1000), derived offline in the notebooks; re-derive per asset, don't copy between scripts.
- Every run overwrites `dataset_sintetico_ml.csv` (features: `Tipo, Velas_Impulso, Tamano_OB, Cuerpo_BOS, Profundidad_Pts, Delta_RSI, Target`) in the cwd — all assets write the same filename, so the last one run wins.
- Chart is written with `fig.write_image` (kaleido) after converting the datetime index to strings, then posted to Telegram via `sendPhoto`.

## Notebooks / data

`motor_v1.ipynb`, `laboratorio_boom500.ipynb`, `laboratorio_boom1000.ipynb` are the research labs where the engine and the ML thresholds are developed before being pasted into the scripts. `datos_v1_limpios.csv` and `auditoria_OB*.csv` are saved datasets/audit outputs from those experiments.

## Versión SMC "lite" (archivos nuevos, independientes de los `reporte_*.py`)

Reporte de zonas vivas (OB Extremo/Decisional) con fichas de verificación para BOOM500. **No toca** `reporte_*.py`, `deriv_datos.py` ni `bot_diario.yml`. Cada corrida baja una ventana corta y recalcula todo desde cero; no guarda datos en el repo.

- `datos_smc.py`: descarga M15=2000, H1=1000, H4=500, D1=120 con el mismo endpoint público pero **con reintentos** ante RateLimit y fallos de red, y 3 s de pausa entre peticiones. Producción (`CONFIG["RED"]`): tope de 30 s por petición y 3 reintentos con esperas de 20/40/60 s; `--modo-largo` (`CONFIG["RED_LARGO"]`): 8 reintentos (20 s × intento) y tope de 60 s. Descarta la vela en formación. Devuelve OHLC con índice UTC. Si una temporalidad falla lanza `ErrorDescarga` con el TF.
- `smc_nucleo.py`: toda la detección, sin red ni gráfico (reutilizable en un "laboratorio"). Todos los parámetros están en el bloque `CONFIG` (incluye el dict `CAPAS` de capas opcionales, todas en `False`). Un solo recorrido vela a vela: **nada en t usa velas > t** y un pivote de ventana n se confirma en `idx + n`. ATR = mediana móvil del rango verdadero (los umbrales de tamaño van en ATR, no en puntos).
  - Flujo: pivotes → HH/HL/LH/LL → LG (mecha fuera, cierra dentro) vs BOS (cierre de cuerpo) → CDC (LG + ruptura del strong point opuesto) → TR → OB → R1–R4 → estados → liquidez (TP1 = IRL a favor, TP final = ERL) → sesgo.
  - **Strong point y ancla del TR son distintos.** *Strong point* (`precio_fuerte` en cada zona) = origen del último tramo; avanza con cada BOS, ahí nace el OB Extremo y perderlo con un LG previo es un CDC. *Ancla* (`tr["ancla"]`, `tr["idx_ancla"]`) = origen de la tendencia; un BOS no la mueve.
  - **TR (rango de trabajo)**: va del ancla al extremo del movimiento y sigue al precio en vivo (cada extremo nuevo a su favor extiende la caja y su 50 %). Un CDC cierra el vigente y abre el nuevo, del origen del movimiento que rompe al extremo de la vela de ruptura, y ese queda `establecido`. Un cierre más allá del ancla sin CDC lo cierra (`cerrado_por="ancla"`) y abre el contrario `en_formacion`. `tr_trabajo` = el vigente solo si está establecido (si no, `None`); `tr_formacion` = el vigente sin establecer; `trs` = los cerrados, con `idx_fin`. El 50 % y la profundidad del retroceso (`retroceso_pct`, `retroceso_max_pct`) son datos, no filtros.
  - **Premium/descuento**: cada zona se mide contra el TR vigente en su vela de nacimiento, con extremos congelados (`tr_nac`, `pos_tr`, `etiqueta_pd`).
  - **Marcas de zona** (no filtran ni puntúan): `fvg` (mismo sentido, dentro de las `FVG_VINCULO_VELAS` = 5 velas tras el OB), `div_rsi`, `rsi_extremo` (RSI 30/70 en la vela del OB) y, solo en el Decisional, `prof_pct` (profundidad; puede caer antes del 50 %). `VERSION_REGLAS` cambia con las reglas de zona: el replay del laboratorio no reanuda un avance de otra versión.
  - **R1** (barrió liquidez) exige un LG del lado correcto (de un pivote confirmado n=4 o de EQH/EQL) dentro de las `CONFIG["R1_VENTANA"]` = **10 velas previas al OB**, contando la vela del OB; se mide contra la vela de cada OB (Extremo y Decisional por separado).
  - Estados de zona: `en_formacion → fresca → tocada → mitigada | invalidada | vencida`. Solo fresca/tocada son candidatas. Un *toque* = entrada tras ≥ 1 vela completa fuera; 2 toques o llegar al 50% = mitigada.
  - Edad máxima por temporalidad en `CONFIG["EDAD_MAX"]` (M15=1000, H1=500, H4=300).
- `reporte_smc.py`: orquesta datos → núcleo → fichas → imagen → Telegram. Args: `--dry-run` (guarda `reporte_smc.png` y `reporte_smc.html`, no envía), `--capas a,b`, `--velas-grafico 400`, `--modo-largo`, `--sin-cache`. Cada capa del gráfico es un `legendgroup` de Plotly (rectángulos como `Scatter` con `fill="toself"`, para que la leyenda los apague). Todo llega en **un único mensaje**: la foto con el texto como caption (máx. 1024 caracteres; si se pasa, se recorta primero la línea de zonas fuera del gráfico y nunca las fichas).
  - **Tiempos de producción** (`CONFIG["RED"]`): timeout global 180 s (un hilo watchdog mata el proceso; el timeout "amable" salta 15 s antes para poder avisar), 30 s por petición, exportar el PNG con tope de `CONFIG["TIMEOUT_PNG_S"]` = 40 s (si se agota falla con "kaleido no respondió"). `bot_smc.yml` usa `timeout-minutes: 5`. `--modo-largo` usa `CONFIG["RED_LARGO"]` (540 s, 8 reintentos).
  - **Fallos**: cualquier fallo (descarga con el TF, timeout, PNG, Telegram rechaza, error inesperado) envía un mensaje corto a Telegram con el motivo (sin el token) y termina con código 1. En `--dry-run` no se avisa a Telegram.
  - **Caché del dry-run**: solo con `--dry-run` se guardan las velas de la última descarga exitosa en `.cache_smc/` (ignorada por git) y se reutilizan si tienen menos de 1 hora (`CONFIG["CACHE_MAX_EDAD_S"]`); `--sin-cache` fuerza una descarga nueva. Producción nunca lee ni escribe la caché.
- **Activos** (`--simbolo`, tabla `CONFIG["ACTIVOS"]`): `BOOM500` (por defecto), `BOOM1000` y `V75` (código Deriv `R_75`). Misma configuración para los tres; cada uno tiene su nombre de título/mensaje, sus archivos de salida (`reporte_smc.png/html` para BOOM500, `reporte_smc_{simbolo}.png/html` para los otros) y su caché separada en `.cache_smc/`.
- `.github/workflows/bot_smc.yml` ("Reporte SMC Lite", un solo workflow para los tres activos): `workflow_dispatch` only, mismos secrets, con entrada opcional `simbolo` (TODOS por defecto, BOOM500, BOOM1000, V75); sin entradas (disparo por API) corre los tres. Un único job (`timeout-minutes: 15`) instala las dependencias una vez (con `cache: 'pip'`; como no hay `requirements.txt`, la clave de la caché es el propio `bot_smc.yml` vía `cache-dependency-path`) y luego tiene un paso por activo (`timeout-minutes: 4`, `if: !cancelled()` para que corran aunque el anterior falle; el job queda en rojo si alguno falla) que ejecuta `python reporte_smc.py --simbolo <activo>`. Con un activo concreto solo corre su paso.
- Tests: `python -m pytest tests` (velas armadas a mano + test anti-futuro que compara datos hasta t contra datos completos en muchos cortes). Requiere `pytest`.
  - **Mensaje** (`armar_mensaje`): línea 1 `📊 BOOM 500 M15 · {día mes hh:mm UTC de la última vela} · Precio {entero}`; línea 2 `Sesgo: H4 ↑/↓/↔ · H1 ↑/↓/↔`; bloques `🟢 COMPRA` y `🔴 VENTA` (se omite el vacío) con `(a favor del sesgo)` o `(⚠ contra sesgo)`; una línea por zona `N · bajo–alto · Extremo/Decisional · X/4 · falla R# (solo las que fallan) · TP {TP1}` + `premium`/`descuento`/`fuera TR`; leyenda R1–R4; una línea con las 2 zonas H1/H4 fuera del gráfico más cercanas (precio del borde más cercano y distancia %) y `+N más`; última línea `No es señal de entrada.` La numeración N (COMPRA primero, VENTA después, cada una por cercanía al precio) es la misma de la etiqueta del gráfico (`1 · EXT 3/4`). El dry-run imprime el mismo texto.
  - **Fase 1.5**: las zonas llevan sesgo H1/H4, marca de contra sesgo y posición en su TR. El gráfico dibuja el TR de trabajo (vivo) y el TR en formación aparte, con línea fina y etiqueta «en formación».
  - **El Lite (`reporte_smc.py`, `datos_smc.py`, `bot_smc.yml`) no se modifica hasta el Bloque 5**: aún muestra TP e IFC y no dibuja las marcas ni las pastillas (eso está en el visor del laboratorio). El núcleo conserva para él los alias `tr["idx_ini"]` y `idx_ifc` (capa fvg); `tests/test_compat_lite.py` lo protege.
  - **Zonas H1/H4 fuera del eje**: el eje Y no se estira; el mensaje añade una línea por zona viva fuera del rango (tipo, rango, distancia % al precio) y el gráfico una flecha en el borde. Zonas M15 nacidas antes de la ventana visible se dibujan desde el borde izquierdo con su fecha de origen en la etiqueta.
- Fases: la 1, la 1.5 y la 2 están hechas. Fase 3 (trendline de liquidez, wick POI, FVG breaker, modelos trampa) solo tiene la estructura en `CONFIG["CAPAS"]` y se ignora si se pide.
- **Capas de la Fase 2** (solo dibujo, APAGADAS por defecto; no cambian R1–R4, el puntaje X/4, la selección de zonas ni el texto del mensaje; sin pedirlas el reporte sale idéntico). Claves de `CONFIG["CAPAS"]`: `fvg`, `eqhl`, `irl_erl`, `albercas`, `inducement`, `smt`. Se activan con `--capas fvg,eqhl` o con la variable de entorno `SMC_CAPAS` (misma sintaxis; se suman). Una capa desconocida en `--capas` es error; en `SMC_CAPAS` solo se avisa y se ignora. Cada capa es un grupo de leyenda propio (también en el HTML). Máximo `CONFIG["CAPA_MAX_ELEMENTOS"]` = 4 elementos por capa: los vigentes, visibles en el eje y más cercanos al precio. Lógica en `smc_nucleo.calcular_capas` / `seleccionar_capa`, dibujo en `reporte_smc._dibujar_capas`.
  - `fvg`: alcista si `low[t] > high[t-2]`, bajista si `high[t] < low[t-2]`; tamaño mínimo `CONFIG["FVG_MIN_ATR"]` = 0.3 ATR; estado fresca / parcial / rellena y % rellenado (solo se dibujan los vigentes). IFC = la vela `t-2` que abre el hueco, marcada con un círculo; si coincide con la vela de un OB dibujado la etiqueta dice `IFC = OB N` y se imprime un aviso.
  - `eqhl`: dos pivotes confirmados a ≤ `EQ_TOL_ATR` (0.1 ATR); línea horizontal desde el primero, prolongada a la derecha.
  - `irl_erl`: IRL = pivotes n=2 dentro del TR de trabajo (y posteriores a su ancla); ERL = extremos del TR y strong/weak fuera de él; solo los no barridos. Líneas finas: IRL punteada cian, ERL discontinua gris.
  - `albercas`: máx/mín del D1 previo (PDH/PDL) y de la W1 previa (PWH/PWL, semana lunes–domingo derivada de D1) con la marca barrido / sin barrer.
  - `inducement`: LG (mecha fuera, cierra dentro) de un pivote IRL (n=2). `mediano` si el pivote es de M15/H1, `mayor` si es de H4. No existe `menor` (no hay M1–M10).
  - `smt`: marca sobre una zona M15 dibujada que va contra el sesgo H1 y está totalmente dentro de un POI H1 vivo de dirección opuesta.
  - **Variable `SMC_CAPAS` en GitHub**: `bot_smc.yml` la lee de `vars.SMC_CAPAS` (variable de repositorio, vacía por defecto). Crear: repositorio → Settings → Secrets and variables → Actions → pestaña Variables → New repository variable → Name `SMC_CAPAS`, Value p. ej. `fvg,eqhl` → Add variable. Para apagarlas, vaciar o borrar la variable.
- Local en Windows: el script fuerza UTF-8 en la salida (la consola cp1252 rompe con emojis). El `.venv` local es entorno de desarrollo y usa `plotly>=6` + `kaleido>=1` (kaleido 1.x necesita Chrome); **no alinearlo con el CI** (`plotly<6` + `kaleido==0.2.1`) porque en Windows `kaleido==0.2.1` se cuelga al exportar cualquier figura (visto con Python 3.10 y 3.14). Instalar con `uv pip install "plotly>=6,<7" "kaleido>=1,<2"` (cerrar antes procesos kaleido colgados, que bloquean archivos). El CI en Linux no se ha probado con esta rama.

## Visor del laboratorio (`laboratorio/lab_visor.py`, sección 5 de la especificación)

Vista de 52 días con todos los indicadores como capas. Aquí se dibuja lo de cada bloque mientras el Lite no se toque (se unificará en el Bloque 5). Solo dibuja: las reglas están en `smc_nucleo.py`.

```
python laboratorio/lab_visor.py --simbolo BOOM500 [--hasta "2026-11-09 12:00"] [--png] [--sin-descarga] [--actualizar] [--max-capa N]
```

- Por defecto llega hasta la **última vela cerrada**: descarga lo que falte (`completar_hasta_hoy`, perfil `CONFIG["RED"]`) y lo guarda en `laboratorio/datos/visor_{simbolo}_M15.csv`, sin modificar la caché del laboratorio; si la descarga falla, avisa y usa lo guardado. `--sin-descarga` no usa la red; con `--hasta` dentro de lo guardado tampoco se descarga.
- Datos: últimas 5000 velas M15; H1/H4/D1 derivadas y recortadas a 1250/312/52 (`CONFIG_VISOR["VENTANAS"]`, no toca `smc.CONFIG`). `--hasta` (UTC) deja solo velas **cerradas** hasta ese instante. `--actualizar` corre antes `lab_datos` (modifica la caché del laboratorio: añade lo nuevo y recorta a 12 meses).
- Salida en `laboratorio/visor/` (ignorada por git): `visor_{simbolo}.html`, **un solo archivo autocontenido** con TradingView Lightweight Charts v5 (Apache 2.0; `laboratorio/vendor/lightweight-charts.standalone.production.js` + `LICENSE` + `NOTICE`, embebida inline, sin CDN) y las 5000 velas. Con `--png`, la imagen de las últimas 800 velas, que **sigue por la ruta Plotly** de siempre (`figura()`, `Lapiz`, `REGISTRO`: no se tocan, no se usan en el HTML).
  - **Arquitectura**: `datos_visor()` corre cada capa de `REGISTRO_LW` con `Primitivas` (en lugar de `Lapiz`) y entrega un JSON (velas, ATR, capas con sus primitivas). El JS adjunta una `ISeriesPrimitive` por capa que dibuja `rect`, `linea`, `texto`, `marcador` y `serie` en canvas. Horizontal = índice de vela (`i1: null` = borde derecho); vertical = precio. Cálculo (`preparar`, `analizar`, `numerar`, estados, etiquetas, selección con `--max-capa`) sin cambios; el núcleo no se tocó.
  - **Navegación**: arrastrar mueve, rueda acerca, arrastrar el eje de precio estira en vertical, arrastrar el eje de tiempo comprime/estira velas, doble clic en un eje autoescala, crosshair con precio y hora (UTC). Barra: «Velas visibles» 100/200/400/800/Todas, «Ajustar precio», «Reiniciar vista», casilla «Autoescala vertical» (se sincroniza si arrastras el eje) y «ATR14: N pts» (último ATR del núcleo, mediana móvil del rango verdadero). Vista inicial: últimas 400 velas con margen a la derecha.
  - **Panel de capas** (botón «Capas»; plegado si la ventana mide < 900 px): ordenado por # y agrupado en Base, Zonas, Reglas, Vida, Contexto, Liquidez y Fase 3; «Todas / Ninguna / Por defecto»; doble clic en una capa = aislarla (otra vez, estado por defecto); leyenda R1–R4 en un `<details>` del panel. Capa sin implementar: aparece gris, casilla deshabilitada y «— pendiente». `#capas=todas` o `#capas=12,13` al final de la URL fija el estado inicial (útil para pruebas).
  - **Capas** (`REGISTRO_LW`, `CapaLW(num, nombre, grupo, por_defecto, …)`; el # es la fila de «Comparativa de indicadores SMC» y va en el nombre y en el tooltip). ON: #8 CDC, #9 TR de trabajo + 50 %, #12 OB Extremo (borde sólido), #13 OB Decisional (borde punteado), #16–#19 R1–R4 (una capa por regla, pastillas en su vela exacta; R1 además dibuja la línea del pivote barrido), #20 Puntaje X/4 (solo conmuta «X/4» en las etiquetas). OFF: #2 pivotes n=4, #3 pivotes n=2 (IRL), #4 HH/HL/LH/LL, #5 Strong/Weak, #6 BOS, #7 LG (línea + círculo en la punta de la mecha), #9b TR en formación, #10 premium/descuento, #14 FVG, #21 divergencia RSI, #21b RSI extremo, #23 zonas mitigadas (borde punteado hasta su vela de mitigación), #27/#27b zonas H1/H4, #28 EQH/EQL, #29 IRL/ERL, #30 albercas, #31 inducement, #32 SMT. Fase 3 (pendientes hasta que `calcular_capas` devuelva su clave): #35 trendline de liquidez, #35b wick POI, #35c FVG invertido, #35d ruptura falsa, #35e figuras, #35f EMAs. Sin capa propia: #1 (ATR, en la barra), #24/#25 (reglas internas), #26 (en el título).
  - **Zonas fuera del rango visible**: flecha en el borde del gráfico (arriba/abajo, apiladas) con `N bajo–alto (±%)`; se calcula en el JS con el rango vertical que se ve en cada momento.
  - **Tooltip** (HTML, hit-test propio sobre las primitivas): lleva el # de la capa y, en las zonas, «pos. X %» y «prof. X %» (solo ahí, no hay tabla).
- `--max-capa N` (4; 0 = sin tope) limita FVG, EQH/EQL, IRL/ERL, albercas, inducement y SMT. Las zonas OB no tienen tope; CDC muestra los últimos 4 y Strong/Weak los últimos 6 (con 0, todos).
- Capas: registro `REGISTRO` (nombre, estado por defecto, color, función, clave). Encendidas: zonas vivas, TR de trabajo + 50 %, CDC y pastillas R1–R4. Una función que devuelve `None` = indicador sin implementar: la capa no aparece. Las de la Fase 3 (y EMAs, figuras) aparecen solas cuando `smc.calcular_capas` devuelva su clave, con elementos `{bajo, alto, idx|idx_ini, nombre?}` o `{serie}`.
- Zonas vivas = `fresca` y `tocada` (no `en_formacion`), numeradas COMPRA primero y VENTA después por cercanía; el eje Y no se estira (flecha con rango y distancia %). Las pastillas van en su vela exacta; en el PNG las cercanas se juntan en un rótulo.
- Hasta el Bloque 2b el núcleo sigue marcando `vencida` por edad (`CONFIG["EDAD_MAX"]`) y no ignora las primeras ~100 velas de la ventana: el visor muestra lo que hace el núcleo.
- Tests: `tests/test_lab_visor.py` (el JSON de capas, # y estados por defecto, pendientes deshabilitadas, pastillas en su vela, anti-futuro con `--hasta`; el dibujo en canvas solo se comprueba abriendo el HTML).
