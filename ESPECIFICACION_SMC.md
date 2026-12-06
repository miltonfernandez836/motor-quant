# ESPECIFICACIÓN SMC — reglas aprobadas

Fuente: hoja "Comparativa indicadores SMC" (revisión 38, 29 nov 2026). Solo reglas **aprobadas**.
Los números de fila (1, 2, … 21b, … 35f) son los de la columna "#" de la hoja. Código, comentarios y salida en español.

## 0. Cómo usar este documento

- Esta especificación manda sobre el código actual. Si el código y este documento difieren, se cambia el código.
- Se implementa por **bloques** (sección 3), en orden. Cada bloque se verifica antes de pasar al siguiente.
- Un cambio de lógica se hace **una sola vez** en `smc_nucleo.py` (compartido). Nada de copias por activo.
- No tocar los reportes viejos (`reporte_v75.py`, `reporte_boom500.py`, `reporte_boom1000.py`), ni `deriv_datos.py`, ni `bot_diario.yml`. **Sí se pueden modificar** `smc_nucleo.py` y todo `laboratorio/` (incluido `lab_replay.py`). El Lite (`reporte_smc.py`, `datos_smc.py`, `bot_smc.yml`) se rehízo en el Bloque 5 sobre el visor (sección «Lite» más abajo).
- Todo parámetro nuevo va en el bloque `CONFIG`, con el nombre indicado entre paréntesis.
- Los tests (`python -m pytest tests`) deben seguir pasando, en especial el test anti-futuro. Cada regla nueva lleva su test con velas armadas a mano.
- Las cosas marcadas **[calibrar]** son valores de partida, no verdades: se afinan en el laboratorio, por activo.

## 1. Decisiones globales

### 1.1 Alcance de cada versión
- **Lite = visualizador.** Solo muestra indicadores. Nada de análisis ni estadística.
- **Laboratorio = análisis.** 12 meses de M15, descarga incremental (ya existe en `lab_datos.py`). H1, H4 y D1 se derivan de M15. Es el único que analiza.
- El **núcleo** (`smc_nucleo.py`) es compartido: ahí viven todas las reglas. Sin red ni gráfico.

### 1.2 Sin mirar al futuro
Nada en la vela t usa velas posteriores a t. Un pivote de ventana n se confirma en `idx + n`.

### 1.3 Umbrales en ATR, no en puntos
ATR = **mediana** móvil de 14 velas del rango verdadero (`ATR_VENTANA = 14`). Umbrales: 1.0 desplazamiento, 0.5 separación entre OB, 0.3 FVG, 0.1 EQH/EQL.

### 1.4 Ventana de memoria de 52 días
- Visualizador: M15 = 5000 velas (~52 días); H1 ≈ 1250; H4 ≈ 312; D1 ≈ 52.
- **El replay del laboratorio usa la misma ventana** que el visualizador (hoy `VENTANAS` de `lab_replay.py` usa 2000/1000/500/120: cambiar). Así el laboratorio es espejo de lo que ve el visualizador.
- Las zonas nacidas en las primeras ~100 velas de la ventana se ignoran (ATR y pivotes aún no se estabilizan).
- Hasta el Bloque 5 la ventana de 52 días se aplica solo al núcleo, al replay y al visor del laboratorio. La descarga del Lite (`datos_smc.py`) pasó a M15 = 5000 con H1/H4/D1 derivados (Bloque 5).

### 1.5 Vida de las zonas
- Una zona vive hasta ser **mitigada** o **invalidada**. Al salir de la ventana de 52 días desaparece de la memoria.
- **Se elimina el estado `vencida` y `CONFIG["EDAD_MAX"]`.** Se guarda la **edad** de cada zona como dato (para análisis en el laboratorio).

### 1.6 Gráfico limpio
- Los porcentajes (posición en el TR, profundidad) **no se dibujan sobre el gráfico**. Van en una leyenda/ficha aparte. La forma exacta está por definir.
- Todo indicador opcional es una **capa** (`legendgroup` de Plotly) **apagada por defecto**. Siempre visibles por defecto: zonas vivas y el TR de trabajo.

### 1.7 Colores
| Elemento | Color |
|---|---|
| Zona de compra | verde-azulado |
| Zona de venta | rojo |
| Zonas H1 | azul |
| Zonas H4 | morado |
| PDH / PDL (día previo) | azul |
| PWH / PWL (semana previa) | naranja |
| EMA 7 / 50 / 200 | amarilla / azul / roja |
| Líneas de liquidez (EQH/EQL, IRL, ERL, trendline) | punteadas, gris |

Vigilar: hay tres azules (zonas H1, PDH/PDL, EMA 50). Se distinguen por forma (banda / línea fina / línea de EMA), pero hay que verificarlo en la imagen.

### 1.8 Formato del mensaje y de la ficha (cambios frente a hoy)
- Línea 2 del mensaje: dirección general `H1 alcista · H4 bajista` (o lateral). Se **quita** `(a favor del sesgo)` / `(⚠ contra sesgo)` por zona.
- Se **quita** `TP {TP1}` de la ficha de cada zona.
- La ficha lleva el **estado** (fresca / tocada) y las marcas RSI y SMT cuando aplican.
- Máximo 5 zonas en el **texto** (límite de 1024 caracteres del pie de foto). El **gráfico** dibuja todas las zonas vivas.
- El gráfico lleva una **leyenda de R1–R4** con el significado de cada una (ver filas 16–19).

## 2. Descartado (no implementar; quitar si existe)

| Fila | Qué | Nota |
|---|---|---|
| 15 | IFC (vela que abre el FVG) | Fusionada en el FVG. Quitar `IFC = OB N` y el círculo. |
| 22 | Filtro "IA" 👁️ | Árbol con umbrales fijos. No va en el núcleo nuevo. |
| 33 | Entrada / SL / TP | El usuario opera manualmente. Quitar `TP1` de la ficha. |
| 34 | Estadística y control al azar | Postergada. El análisis del laboratorio se define más adelante. |
| 36 | Escala de profundidad global | Cada fila (10 y 13) marca su propio %. |

## 3. Orden de implementación

| Bloque | Contenido | Filas |
|---|---|---|
| 1. Base | ATR, pivotes, estructura, strong/weak, BOS, LG, CDC, TR, premium/descuento por zona | 1–10 |
| 2. Zonas y vida | OB, FVG, R1–R4, X/4, RSI, estados, ventana de 52 días, selección | 11–14, 16–21b, 23–25 |
| 3. Contexto y liquidez | Dirección H1/H4, zonas H1/H4, EQH/EQL, IRL/ERL, albercas, inducement, SMT | 26–32 |
| 4. Fase 3 | Trendline, Wick POI, FVG invertido, ruptura falsa, figuras (paso 1), EMAs | 35–35f |
| 5. Lite | Dibujo, leyendas y capas del visualizador | todo lo de "Dibujo" |

El laboratorio verifica cada bloque (replay + `lab_galeria.py`). El Lite se adapta al final porque solo cambia el dibujo.

**El visor del laboratorio (sección 5) se construye ahora, antes del Bloque 2b, y crece con cada bloque.** El dibujo de las marcas de cada bloque va en el visor, no en `reporte_smc.py`. Mientras el Lite no se toque, el visor tendrá su propio código de dibujo; al llegar al Bloque 5 se unifica en un módulo compartido.

---

## 4. Reglas por fila

### BLOQUE 1 — BASE

#### 1. ATR
Cuánto se mueve el precio en una vela, en puntos. Mediana de las últimas 14 velas del rango verdadero, donde rango verdadero = máx(alto−bajo, |alto−cierre anterior|, |bajo−cierre anterior|). Se usa mediana porque un spike de Boom inflaría el promedio. Interno, no se dibuja.

#### 2. Pivote mayor (n=4)
Ventana centrada de 9 velas (4 antes, la vela, 4 después). Pico = su alto es el máximo de las 9. Valle = su bajo es el mínimo. Se da por válido **4 velas después** de formarse. `N_PIVOTE = 4`. Interno.

#### 3. Pivote menor / IRL (n=2)
Igual, con 5 velas (2 por lado), confirmado 2 velas después. `N_IRL = 2`. Alimenta R3, IRL, inducement y trendline. Se dibuja solo vía capas.

#### 4. Estructura HH / HL / LH / LL
Cada pivote mayor nuevo se etiqueta comparándolo con el anterior del mismo lado. Alza = HH + HL. Baja = LH + LL. Interno.

#### 5. Strong / Weak point
- **Strong** = extremo de origen del último tramo (alza: el mínimo desde el que sube; baja: el máximo desde el que cae). Si se rompe con cierre, la tendencia cambia.
- **Weak** = el extremo **actual** del movimiento, el que el precio todavía no superó y se espera que busque o rompa (alza: el máximo actual; baja: el mínimo actual). Sigue al extremo en vivo: cada máximo nuevo (alza) o mínimo nuevo (baja) lo mueve. Solo usa velas ≤ t.
- Ambos son un precio: la punta de la mecha de su vela.
- Una sola pareja vigente: en alza `strong_low` + `weak_high`; en baja `strong_high` + `weak_low`. La pareja (el **tramo**) dura hasta el siguiente cambio de sentido (CDC o BOS contrario); ahí el weak del tramo anterior termina en la vela del cambio y nace el del nuevo (mínimo/máximo desde el strong nuevo hasta esa vela).
- Sin escalera: de cada tramo se conserva un solo weak con su valor final (`pasos` guarda los movimientos solo para reconstruirlo en cualquier t). El strong no cambia: avanza con cada BOS.
- Las ERL y el TP final siguen leyendo la definición anterior del weak (el nivel roto, `res["puntos_erl"]`) hasta que se decida si pasan al weak nuevo.
- **Strong point ≠ ancla del TR.** Tras un BOS, el strong point pasa a ser el origen del **último tramo** (p. ej. un HL interno en 5 100): ahí nace el OB Extremo y un CDC se activa al perderlo (con LG previo). El **TR** conserva su propia **ancla**, el origen de la tendencia (5 000). Ver fila 9.
- Dibujo (visor, capa #5): líneas moradas desde la vela de origen hasta donde termina cada punto; solo la pareja vigente llega al borde derecho. Strong termina cuando lo reemplaza otro del mismo tipo o una vela cierra más allá; Weak, en la vela del cambio de sentido que cierra su tramo. Se muestran los últimos N puntos (`--max-capa`; 0 = todos) y la etiqueta va pegada al extremo derecho de su línea (si dos se pisan, solo la más reciente).

#### 6. BOS
Cierre de **cuerpo** más allá del **último pivote libre** de ese lado (el de mayor `idx`, posterior al strong point; con sesgo 0, cualquiera). Ya no es el pivote más extremo: un máximo (o mínimo) viejo sin romper no bloquea los BOS siguientes. Si solo la mecha pasa y cierra dentro, no es BOS (es LG). Interno; genera los OB. Dibujo (visor, capa #6): línea corta del pivote roto a la vela de cierre; sin tope salvo `--max-capa`.

#### 7. LG (barrido de liquidez)
Mecha fuera de un pivote (o de un EQH/EQL) y cierre dentro. Alimenta R1 y el CDC. Hoy basta cualquier penetración **[calibrar penetración mínima en ATR]**. Interno (la capa inducement dibuja los de pivotes IRL).

#### 8. CDC (cambio de carácter)
Dos pasos: (1) un LG del lado de la tendencia desde el último **CDC** (un BOS no lo borra: solo un CDC reinicia el LG; con un BOS entre el barrido y la ruptura, la ruptura sigue siendo CDC); (2) un cierre de cuerpo más allá del strong point contrario. Sin el paso 1, esa ruptura es un BOS que cambia el sentido. Abre un TR nuevo. Dibujo: línea naranja "CDC" (todos; `--max-capa` los limita a los últimos N).

#### 9. TR (rango de trabajo) y su 50 %
- Un TR va de su **ancla** (origen de la tendencia) al extremo del movimiento. **Un BOS no re-ancla el TR:** lo extiende hasta el nuevo extremo y conserva su ancla. Un **CDC** cierra el TR vigente y abre el TR **nuevo**, en sentido contrario, desde el origen del movimiento que rompe (no desde el strong point roto) hasta el extremo de la vela de ruptura. Ese TR nuevo (el que abre el CDC, no el que cierra) es el **establecido**. `tr_trabajo` = el último establecido. El TR en formación (aún sin CDC que lo establezca) se dibuja aparte.
- El TR se extiende mientras hace nuevos extremos en su dirección: **la caja y su 50 % siguen al precio en vivo**. Que el precio supere el extremo del TR a favor de su dirección es una **extensión**, no una ruptura. Un retroceso no crea TR.
- Un cierre más allá de su **ancla**, sin CDC, cierra el TR y abre el TR contrario, **no establecido**. Un TR cerrado deja de ser TR de trabajo: su caja termina en esa vela y no hay TR de trabajo hasta que un CDC establezca otro.
- **El 50 % es informativo.** No valida ni termina un TR (Boom explota tras retrocesos pequeños). La profundidad del retroceso se guarda como **dato**, no como filtro.
- Dibujo: caja amarilla + línea del 50 % (TR de trabajo); caja fina gris-marrón con etiqueta "en formación" (TR en formación). Los extremos del TR se dibujan **en vivo**.
- **Fin del dibujo** (decisión aceptada): un TR cerrado por un CDC termina de dibujarse en la vela del CDC, atenuado.

#### 10. Premium / Descuento (regla por zona)
- Cada zona se mide contra el **TR vigente en su vela de nacimiento**, con extremos **congelados** en ese momento.
- Zona nacida de un **BOS**: el TR vigente (mismo strong point), con su extremo hasta esa vela. Zona nacida de un **CDC**: el TR **nuevo** (del origen del movimiento que rompe al extremo de la vela de ruptura; ejemplo: 5 000–5 215).
- **Caso de verificación (alza):** strong low 5 000, HL interno 5 100, BOS hasta 5 300. La zona nacida de ese BOS se mide contra el TR 5 000–5 300, **no** 5 100–5 300. Si el TR se re-anclara en cada BOS, el OB Extremo (pegado al strong point) saldría siempre cerca de 0 % (descuento en compra) y la medida no informaría.
- `posición % = (punto medio de la zona − fondo del TR) ÷ (techo del TR − fondo del TR)`.
- Menos de 50 % = descuento. 50 % o más = premium. Fuera de 0–100 % = "fuera TR".
- Se etiqueta la zona tal como queda (una venta nacida a 25 % dice "descuento").
- Ejemplo: CDC alcista, TR nuevo 5 000–5 215, zona 5 005–5 025 → 7 % (descuento).
- La **etiqueta** queda congelada; el **TR dibujado** sigue vivo.
- El % **no va sobre el gráfico** (leyenda aparte, por definir).
- **Cambio de código:** hoy todas las zonas se miden contra un solo TR (el último establecido al momento del reporte) → pasar a un TR por zona. Afecta el campo `pos_tr` del laboratorio y sus tablas, y los tests de posición en el TR. Sin escala global: la fila 10 marca su propio %.

### BLOQUE 2 — ZONAS Y VIDA

#### 11. Order Block (OB) — general
Por cada BOS/CDC se crean hasta **dos** zonas: Extremo y Decisional. Compra = última vela bajista antes del impulso; venta = espejo. La zona es el rango completo de la vela (bajo–alto). Vela clara = cuerpo ≥ 30 % de su rango (`CUERPO_CLARO`). Desplazamiento = cuerpo ≥ 1.0 ATR (`DESPLAZ_ATR`). Dibujo: compra verde-azulado, venta rojo.

#### 12. OB Extremo
Desde el strong point busca la **primera** vela de desplazamiento y toma la última vela contraria justo antes (compra: la última bajista con cuerpo ≥ 30 %). Si no hay vela clara, usa la mecha del extremo. Siempre se crea si hay strong point. Borde sólido, etiqueta `EXT`.

#### 13. OB Decisional
Parte del último HL interno (compra) o LH (venta) entre el strong point y el quiebre; busca el primer desplazamiento desde ahí y toma la última vela contraria antes. Se descarta si es la misma vela del Extremo o si la separación con el Extremo es < 0.5 ATR (`MIN_SEP_OB_ATR`). Puede no existir. Borde punteado, etiqueta `DEC`.
- Marca su propio **% de profundidad**: 0 % = extremo del movimiento, 100 % = strong point. Profundidad = |zona − extremo| ÷ |strong − extremo|. No se asume que caiga pasado el 50 %: en BOOM500 (12 meses, 113 casos) la mediana es 48.5 % y 60 de 113 caen antes del 50 %. Es **dato de la ficha, no filtro**: si cae antes del 50 % la zona igual existe. No va sobre el gráfico.

#### 14. FVG
- Alcista si `low[t] > high[t−2]`; bajista si `high[t] < low[t−2]`. Tamaño mínimo 0.3 ATR (`FVG_MIN_ATR`). Estado: fresca / parcial / rellena, con % rellenado. Solo se dibujan los vigentes (máx. `CAPA_MAX_ELEMENTOS` = 4).
- **Ya no es filtro:** es un indicador adicional que suma a la lista de confluencias de la zona.
- **Vínculo con una zona** (decisión aceptada): cuenta si es del mismo sentido, ≥ 0.3 ATR, dentro de las 5 velas siguientes al OB.
- Capa `fvg`, apagada.

#### 16–19. R1 a R4 (lista de chequeo)
Cada zona cumple o no cada regla. Es una lista de chequeo, no una medida de calidad.
- **R1 — Barrió liquidez:** hay un LG del lado correcto (de un pivote n=4 o de EQH/EQL) en las 10 velas previas al OB, contando la vela del OB (`R1_VENTANA = 10`). Se mide por separado para Extremo y Decisional. El mínimo (o máximo) barrido se dibuja: línea corta desde el pivote hasta la vela del barrido.
- **R2 — BOS con cuerpo:** la zona nació de una ruptura con cierre real. Hoy siempre es True.
- **R3 — IRL antes del primer toque:** un pivote n=2 formado después de la vela del OB, entre el strong point y el extremo del impulso, antes del primer toque.
- **R4 — Sin mitigar:** el estado de la zona no es `mitigada`.
- Ficha: `· falla R#` solo para las que fallan (R2 nunca aparece).
- **Requisito de dibujo:** pastillas R1–R4 en el lugar donde ocurre cada una (R1 en la vela del barrido, R2 en la vela de la ruptura, R3 en el pivote menor, R4 junto a la zona) y **una leyenda en el gráfico** con el significado: R1 "barrió liquidez", R2 "rompió con cuerpo", R3 "retroceso interno", R4 "sin mitigar".

#### 20. Puntaje X/4
Suma R1+R2+R3+R4. Por ahora cuentan las cuatro (filtrar, por ejemplo solo R1+R3, más adelante). Se muestra en la etiqueta del gráfico y en la ficha (`3/4`). En el laboratorio 4/4 no rindió distinto del azar.

#### 21. Divergencia RSI (marca)
El RSI (14 velas) marca un mínimo o máximo distinto al del precio. Se **recupera** del código anterior (marca ⭐R) como marca de la zona. Sin estrellas por ahora: solo la marca.

#### 21b. RSI (sobrecompra / sobreventa) — indicador aparte
Compra: RSI(14) ≤ 30 en la vela del OB. Venta: RSI(14) ≥ 70 en la vela del OB. El valor se congela cuando nace la zona. **[calibrar 30 y 70 por activo]**. Independiente de la divergencia (fila 21): pueden aparecer juntos o por separado. Marca `RSI` en la ficha y en la etiqueta de la zona.

#### 23. Estado de la zona
`en_formacion → fresca → tocada → mitigada | invalidada`. Sin `vencida`.
- Toque = el precio entra a la zona tras ≥ 1 vela completa fuera. 2 toques o llegar al 50 % = `mitigada`.
- `invalidada` = el precio **cierra** más allá del borde lejano (compra: bajo el inferior; venta: sobre el superior).
- `en_formacion` dura mientras el impulso siga haciendo nuevos extremos.
- Solo `fresca` y `tocada` son candidatas.
- **Dibujo (termómetro):**
  - fresca = relleno **fuerte** (verde compra, rojo venta), borde 1.5 px;
  - tocada = mismo color, relleno **tenue**;
  - mitigada = **sin relleno**, borde fino punteado, hasta la vela donde se mitigó, en **capa opcional**;
  - invalidada: no se dibuja.
  - La etiqueta lleva el estado, p. ej. `1 · EXT 4/4 · fresca`.

#### 24. Ventana de memoria (reemplaza el vencimiento por edad)
Ver 1.4 y 1.5. Visualizador: ventana móvil de 52 días. Laboratorio: 12 meses de datos para análisis y replay con ventana de 52 días. El Lite descarga cada corrida M15 = 5000 y deriva H1/H4/D1 (ver «Lite»).

#### 25. Selección de zonas mostradas
El gráfico dibuja **todas** las zonas vivas (fresca y tocada), sin máximo. Numeradas: COMPRA primero, luego VENTA, cada grupo por cercanía al precio; la misma numeración en el gráfico y en el texto. El máximo de 5 aplica solo al texto del mensaje.

### BLOQUE 3 — CONTEXTO Y LIQUIDEZ

#### 26. Dirección H1 / H4 (leyenda general)
Último BOS/CDC de cada temporalidad: hacia arriba = alcista ↑; hacia abajo = bajista ↓; sin estructura clara = lateral ↔. Una sola leyenda en el gráfico y en la línea 2 del mensaje (`H1 alcista · H4 bajista`). Sin marca por zona. El laboratorio sigue guardando la dirección H1/H4 como dato.

#### 27. Zonas H1 / H4
El mismo detector de OB corre sobre H1 y H4 (misma ventana de 52 días) y se dibujan como bandas sobre el gráfico M15. **Capa apagada por defecto**, activable a mano. Color propio: H1 azul, H4 morado. La dirección compra/venta va en la etiqueta (p. ej. `H1 EXT V`). Fuera del rango del eje: flecha con rango y distancia %. Con la capa apagada también se oculta la línea "fuera del gráfico" del mensaje. Hoy se dibujan siempre: cambia.

#### 28. EQH / EQL
Dos pivotes confirmados (n=4) a ≤ 0.1 ATR de diferencia (`EQ_TOL_ATR = 0.1`). Línea **punteada gris** que une los dos pivotes y se prolonga a la derecha, horizontal, al nivel del más extremo, hasta que se barre. Etiqueta EQH o EQL. Capa `eqhl`.

#### 29. IRL / ERL
- **IRL** = pivotes n=2 dentro del TR de trabajo (posteriores a su inicio). **ERL** = extremos del TR y strong/weak fuera de él. Solo los no barridos.
- Cada uno es **un** nivel horizontal desde la punta de su pivote hacia la derecha hasta que se barre.
- Todos **punteados grises**; se distinguen por la etiqueta IRL / ERL (hoy IRL es cian y ERL discontinua: cambia). Capa `irl_erl`.
- Las líneas inclinadas no son esto: son la trendline (fila 35).

#### 30. Albercas
Máx/mín del día previo (PDH/PDL) y de la semana previa (PWH/PWL; semana lunes–domingo derivada de D1). Línea fina con etiqueta y marca barrido / sin barrer. Día previo en **azul**, semana previa en **naranja**. Capa `albercas`.

#### 31. Barrido de liquidez interna (inducement)
Un LG sobre un pivote menor IRL (n=2): mecha fuera, cierre dentro. `mediano` si el pivote es de M15/H1; `mayor` si es de H4. No existe `menor`. Capa `inducement`.

#### 32. SMT
Marca de aviso sobre una zona M15 que queda **completamente dentro** de una zona H1 viva de dirección **opuesta**. Sin condición de sesgo. En BOOM500 dio 0 casos. Capa `smt`. Nombre: SMT por ahora ("Conflicto M15 / H1" queda como opción).

### BLOQUE 4 — FASE 3 (todo en capas apagadas)

#### 35. Trendline de liquidez
3 pivotes menores (n=2) alineados sobre una línea (mínimos ascendentes o máximos descendentes). **[calibrar tolerancia de alineación]**. Barrido = mecha fuera de la línea y cierre dentro. La línea se **prolonga a la derecha con la misma pendiente** y se mantiene hasta **1 semana (672 velas M15)** desde su último evento (tercer pivote o último barrido). Si el precio la vuelve a tocar en ese plazo, se marca otro barrido. Dibujo: punteada gris inclinada con marca "barrido".
**Implementación:** `smc_nucleo.capa_trendline`, en M15, H1 y H4 (memoria 672 / 168 / 42 velas). Formato propio de línea inclinada: `{tipo: soporte|resistencia, i0, p0, i1, p1, pendiente, pivotes: [(idx, precio)]*3, idx, conocido_en, eventos, idx_fin}` (`i1`/`p1` = fin de la línea o última vela). Se prueba el 3.º pivote contra las parejas de los `TL_POOL` (10) pivotes anteriores del lado, con tolerancia `TL_TOL_ATR` (0.3 ATR, ATR en la vela de confirmación) y sin ningún cierre más allá de la recta entre el 1.º pivote y la confirmación. **Decisiones no pedidas:** un cierre más allá de la recta la **rompe** (`rota`, termina la línea: ya no es liquidez a barrer); un pivote que cae sobre una línea viva la renueva (evento `pivote`, reinicia la memoria) en vez de crear otra; un barrido cuenta una sola vez por episodio (la mecha de la vela anterior ya estaba fuera → no se repite).

#### 35b. Wick POI
Vela de un pivote mayor (n=4) con la mecha hacia el extremo ≥ 0.5 ATR y ≥ 50 % del rango de la vela. Zona = de la punta de la mecha al borde del cuerpo. Mismos estados que un OB. Si la mecha ya es la zona del Extremo, se muestra una sola vez. **[calibrar]**. Rectángulo de borde fino, etiqueta `WICK`.
**Implementación:** `smc_nucleo.capa_wick_poi`, en M15, H1 y H4. Pivote alto → zona de VENTA, bajo → COMPRA; nace al confirmarse el pivote (`conocido_en`) y aplica la misma máquina de estados que un OB (`_estados_zona`: toque tras ≥ 1 vela fuera, 2 toques o el 50 % = mitigada, cierre más allá del borde lejano = invalidada, edad máxima = vencida). Elemento `{dir, idx, bajo, alto, conocido_en, estado, eventos, idx_fin, n_toques, primer_toque}`. Umbrales: `WICK_MIN_ATR`, `WICK_MIN_RANGO`. El visor dibuja solo las vivas.

#### 35c. FVG breaker (FVG invertido)
Un FVG vivo (≥ 0.3 ATR) pasa a "invertido" cuando una vela cierra con el cuerpo más allá de su borde lejano. Conserva el rango y toma la dirección contraria. Vive mientras el precio no lo vuelva a cerrar al otro lado. Se marca en el primer retorno al rango. Rectángulo punteado, etiqueta `FVG inv.`
**Implementación:** `smc_nucleo.capa_fvg_breaker`, en M15, H1 y H4. Parte de los FVG de `capa_fvg` (≥ 0.3 ATR); «vivo» = aún no invertido y con menos de `EDAD_MAX[tf]` velas. Inversión = un **cierre** más allá del borde lejano (alcista: close < bajo; bajista: close > alto). Retorno = primera vela posterior que vuelve a tocar el rango; cierra (`idx_fin`) la primera vela que cierra al otro lado. Elemento `{dir, dir_orig, idx_ini, idx_fvg, idx, bajo, alto, conocido_en, eventos, idx_ret, idx_fin}`. El visor dibuja los vigentes y una marca en el retorno.

#### 35d. Modelos trampa
Se empieza con un solo modelo: **ruptura falsa**. Una vela cierra con el cuerpo más allá de un pivote mayor (n=4) y, dentro de las 3 velas siguientes, otra cierra de vuelta dentro. Se marca en la vela del regreso, con una línea fina al nivel roto. Se diferencia del LG: en el LG solo rompe la mecha; aquí rompe el cierre. Otros modelos se añaden cuando el usuario los identifique.
**Implementación:** `smc_nucleo.capa_ruptura_falsa` (clave `modelos_trampa`), en M15, H1 y H4. Se mira la primera vela que cierra más allá del pivote tras confirmarse (`conocido_en + 1`) y las `FALSA_VELAS` (3) siguientes. Elemento `{dir, tipo, nivel, idx_pivote, idx_ruptura, idx, conocido_en}` (`dir` −1 si se rompió un máximo, +1 si un mínimo; `idx` = vela del regreso).

#### 35e. Figuras gráficas (en 2 pasos)
- **Paso 1** (solo pivotes, sin líneas): *doble techo/suelo* = 2 pivotes mayores (n=4) a ≤ 0.2 ATR, con ≥ 10 velas entre ellos y un valle de ≥ 1 ATR. *Hombro-cabeza-hombro* = 3 pivotes donde el central supera a los hombros en ≥ 0.5 ATR y los hombros difieren ≤ 0.3 ATR. La figura queda "completa" cuando un cierre rompe la línea de cuello. **[calibrar]**.
- **Paso 2** (con dos líneas, `smc_nucleo.capa_figuras`, pivotes mayores n=4): línea superior por 2–3 máximos sucesivos e inferior por 2–3 mínimos sucesivos; los pivotes intermedios a ≤ 0.3 ATR de su recta (`FIG_TOL_ATR`), sin cierres fuera de las líneas, que se solapan en el tiempo y no se cruzan. Se clasifican por pendiente (ATR por cada 10 velas; «plana» ≤ 0.15, `FIG_PLANA`):
  - **RECT** rectángulo: ambas planas · **CANAL**: paralelas (diferencia de pendientes ≤ 20 %, `FIG_PARALELO`) con pendiente · **TRI-S** simétrico: superior baja, inferior sube · **TRI-A** ascendente (sesgo alcista): superior plana, inferior sube · **TRI-D** descendente (bajista): inferior plana, superior baja · **CUÑA-A** (sesgo bajista): ambas suben y convergen · **CUÑA-D** (alcista): ambas bajan y convergen. Las que se abren (no convergen) no son figura. Una figura nueva no se emite si comparte un pivote con otra de dos líneas todavía viva.
  - **BANDERA**: impulso ≥ 3 ATR en ≤ 10 velas entre dos pivotes sucesivos, seguido de un canal paralelo en contra (pendientes del signo opuesto al impulso) de 5 a 20 velas con retroceso ≤ 50 % del impulso (`FLAG_*`). La línea de la punta del impulso cuenta como primer punto del canal; hacen falta ≥ 2 máximos y ≥ 2 mínimos del canal (con n=4 son pocas en 20 velas).
- **Triple techo / suelo (TT, TS):** 3 pivotes a ≤ 0.2 ATR entre sí, ≥ 10 velas entre cada par y un valle (pico) de ≥ 1 ATR entre cada par; cuello = el valle más bajo (pico más alto). Se emiten además los dobles que lo componen (no se suprimen: no se podría saber en t).
- **Estados de toda figura:** «en formación» hasta que un cierre rompe una línea o el cuello → «completa» con la dirección de la ruptura (`ruptura_dir`); si no rompe en `FIG_VENCE_X` (2) veces su longitud (último − primer pivote) contadas desde su confirmación → «vencida» (no se dibuja). Umbrales por temporalidad en CONFIG (`HCH_HOMBROS_ATR` = M15 0.3, H1 0.8, H4 0.8; el resto igual en las tres).
- Etiquetas del visor: DT, DS, TT, TS, HCH, HCHi, TRI-S, TRI-A, TRI-D, CUÑA-A, CUÑA-D, CANAL, RECT, BANDERA; color por sesgo (alcista verde-azulado, bajista rojo, neutra gris).
- Dibujo: contorno fino con el nombre de la figura y marca "completa" al romper el cuello.
- **Implementación (paso 1):** `smc_nucleo.capa_figuras`, en M15, H1 y H4, con pivotes mayores **consecutivos** del mismo lado (ATR en la vela de confirmación del último pivote). Doble techo/suelo: `DT_TOL_ATR` 0.2, `DT_SEP_VELAS` 10, `DT_VALLE_ATR` 1.0; cuello horizontal en el valle (pico) intermedio. HCH y su inverso: `HCH_CABEZA_ATR` 0.5, `HCH_HOMBROS_ATR` 0.3; cuello inclinado por el valle (pico) de cada tramo. Elemento `{figura, dir, pivotes, cuello, conocido_en, eventos: [(t, "completa")], idx_fin}`; «completa» = primer cierre más allá del cuello tras confirmarse el último pivote.

#### 35f. EMAs (7, 50 y 200)
- EMA 7 **amarilla**, EMA 50 **azul**, EMA 200 **roja**, sobre cierres de M15.
- **Marca 1 (círculo)**, con el color de la EMA: la vela se acerca o toca una EMA. "Se acerca" = distancia del cierre a la EMA ≤ 0.3 ATR, solo la primera vez tras haber estado lejos (> 0.5 ATR).
- **Marca 2 (rombo):** cruce o por cruzarse entre cualquier par (7×50, 7×200, 50×200). "Por cruzarse" = distancia entre las dos ≤ 0.2 ATR y acercándose en las últimas 3 velas. Rombo **hueco** = por cruzarse; **lleno** = cruzó.
- **Implementación:** `smc_nucleo.capa_emas`, en M15, H1 y H4 con su propia temporalidad (EMA exponencial causal; la EMA de periodo p empieza a dar valor en la vela p). Elementos: `{"clase": "serie", "periodo", "serie": [precio|None]}`, `{"clase": "toque", "ema", "idx", "precio"}` y `{"clase": "cruce", "par", "idx", "precio", "lleno"}`. Umbrales en `CONFIG` (`EMAS`, `EMA_CERCA_ATR`, `EMA_LEJOS_ATR`, `EMA_CRUCE_ATR`, `EMA_ACERCA_VELAS`). «Acercándose» = la distancia es menor que hace 3 velas; una sola marca «por cruzarse» por episodio.
- **[calibrar todos los umbrales]**: los picos de Boom desplazan las EMAs. Las 200 velas de calentamiento caben en la ventana de 52 días.

---

## 5. Visor del laboratorio (vista de 52 días)

Una vista de reporte, interactiva, con **todos los indicadores** listos para encender o apagar. Es el equivalente de la imagen del código antiguo (52 días, todas las zonas), pero con las capas de esta especificación.

### 6.1 Uso y archivos
- Archivo nuevo: `laboratorio/lab_visor.py`. No modifica `reporte_smc.py`, `datos_smc.py` ni reglas del núcleo (solo puede exponer datos que falten, sin cambiar la lógica).
- Uso: `python laboratorio/lab_visor.py --simbolo BOOM500 [--hasta "2026-11-09 12:00"] [--png] [--sin-descarga] [--actualizar] [--max-capa N]`.
- Por defecto el visor descarga las velas que falten hasta la última cerrada y las guarda en su propia caché (no modifica la del laboratorio). Si la descarga falla, avisa y usa lo guardado. `--sin-descarga` usa solo lo guardado; con `--hasta` dentro de los datos guardados no descarga.
- `--actualizar` corre `lab_datos` antes (actualiza la caché del laboratorio, 12 meses).
- `--hasta` (UTC): ve el gráfico tal como estaba en esa fecha. Por defecto, la última vela cerrada. El núcleo solo recibe velas ≤ `--hasta` (sin mirar al futuro).
- `--max-capa N`: máximo de elementos por capa opcional (FVG, EQH/EQL, etc.), los más cercanos al precio. Por defecto 4; `0` = sin tope. Las zonas OB no tienen tope.

### 6.2 Datos
- M15: últimas **5000** velas cerradas de la caché (`lab_datos.cargar`). H1, H4 y D1 derivadas con `derivar` y recortadas a 1250 / 312 / 52.
- El visor pasa estas ventanas al núcleo. **No cambia `CONFIG` compartido.**

### 6.3 Salida
- `laboratorio/visor/visor_{simbolo}.html`: Plotly interactivo con las 5000 velas. Clic en la leyenda apaga o enciende una capa; doble clic aísla una.
- Con `--png`: un PNG de las últimas 800 velas, con las capas en su estado por defecto.
- Título: `BOOM 500 M15 · 52 días · hasta {fecha UTC} · H1 alcista · H4 bajista`.

### 6.4 Capas (cada una es un `legendgroup`)
Diseño por **registro**: cada capa declara su nombre, su función de dibujo y su estado por defecto. Una capa cuyo indicador aún no está implementado se omite sin error y aparece sola cuando se implemente.

| Capa | Filas | Por defecto |
|---|---|---|
| Zonas vivas M15 (fresca = relleno fuerte, tocada = tenue), etiqueta `N · EXT/DEC X/4 · estado · marcas` | 11–13, 23, 25 | **ON** |
| TR de trabajo + 50 % | 9 | **ON** |
| CDC | 8 | **ON** |
| Pastillas R1–R4 + leyenda de R1–R4 | 16–19 | **ON** |
| Zonas mitigadas (solo borde punteado, hasta la vela de mitigación) | 23 | OFF |
| TR en formación | 9 | OFF |
| Strong / Weak | 5 | OFF |
| Zonas H1 (azul) | 27 | OFF |
| Zonas H4 (morado) | 27 | OFF |
| FVG | 14 | OFF |
| EQH / EQL | 28 | OFF |
| IRL / ERL | 29 | OFF |
| Albercas (PDH/PDL azul, PWH/PWL naranja) | 30 | OFF |
| Inducement | 31 | OFF |
| SMT | 32 | OFF |
| EMAs 7 / 50 / 200 + marcas (círculo y rombo) | 35f | OFF |
| Trendline de liquidez | 35 | OFF |
| Wick POI | 35b | OFF |
| FVG invertido | 35c | OFF |
| Ruptura falsa | 35d | OFF |
| Figuras (paso 1) | 35e | OFF |

- Las marcas RSI, divergencia y confluencia FVG van en el **texto de la etiqueta** de la zona, no son capa.
- Colores y estilos de línea: sección 1.7. Sin TP ni IFC.
- Extensión del dibujo: zona viva hasta el borde derecho; mitigada hasta su vela de mitigación; TR cerrado hasta su vela de cierre.
- El eje Y no se estira: una zona fuera del rango se indica con una flecha en el borde (rango y distancia %).

### 6.5 Panel de datos (debajo del gráfico)
Tabla HTML ordenable con una fila por zona (viva o mitigada): N, tipo (Extremo/Decisional), dirección, rango, estado, edad en velas, X/4, R1–R4 (✓/✗), **posición % en el TR** (fila 10), **profundidad %** (fila 13, solo Decisional), RSI, divergencia, FVG, SMT. **Aquí van los porcentajes**, no sobre el gráfico. Rotular siempre "pos. X %" o "prof. X %".

### 6.6 Pruebas
- Un test de que el visor con `--hasta t` solo usa velas ≤ t.
- Un test de que cada capa del registro tiene estado por defecto declarado.
- Que `python -m pytest tests` siga pasando.

---

## 6. Pendientes (no son reglas)

1. **Leyenda de los %:** forma de mostrar fuera del gráfico la posición (fila 10) y la profundidad (fila 13). Rotular siempre: "pos. 7 %" o "prof. 93 %". En una compra la misma zona da 7 % y 93 %, así que nunca mostrar los dos sin rótulo.
2. **Descarga del Lite:** pasa de 2000 a 5000 velas M15 (unas 9 peticiones por corrida entre las 4 temporalidades). Con 3 corridas al día, la idea de "la primera más larga y las otras más cortas" haría que las zonas cambien entre corridas. Alternativa a evaluar: caché de velas entre corridas (descarga incremental, como el laboratorio).
3. **Penetración mínima del LG** (fila 7): hoy basta cualquier mecha.
4. **Calibraciones en el laboratorio:** RSI 30/70, tolerancia de la trendline, umbrales de Wick POI, figuras y EMAs, y la edad de las zonas como variable.
5. **Velas derivadas:** en el laboratorio H1/H4/D1 se derivan de M15; el Lite las descarga de Deriv. Comprobar que coinciden.
6. **Colores:** verificar en imagen los tres azules (fila 1.7).
7. **Fase 3:** las filas 35b–35f son propuestas aprobadas con umbrales de partida, no calibrados.


## Lite (Bloque 5, hecho)

El Lite es un **visualizador**: una imagen del visor, sin análisis ni estadística.

- **Arquitectura**: `datos_smc.py` (M15 = 5000, 5 peticiones de 1000 con reintentos; H1/H4/D1 derivados con la misma función que el laboratorio, ventana de 52 días 1250/312/52; vela en formación descartada) → `smc_nucleo.py` → `smc_visor.py` (módulo compartido con el laboratorio: JSON de capas y página HTML) → `reporte_smc.py` (página en modo imagen, captura con Playwright/Chromium sin ventana, 1600×900 a doble densidad) → Telegram.
- **Imagen**: BOOM500 (también BOOM1000 y V75 bajo demanda), M15, últimas 400 velas, solo #12 OB Extremo, #13 OB Decisional, #14b OB + FVG, #21 RSI + divergencia (con su panel) y #35e Figuras. Resto de capas apagadas. Sin barra ni panel; leyenda pequeña de capas.
- **Telegram**: solo la foto, sin pie de foto. Un fallo (descarga, timeout, PNG, Telegram rechaza) envía un mensaje corto de texto con el motivo y termina con código 1. Ya no hay R1–R4, X/4, TP ni IFC en el Lite.
- **Ejecución**: `bot_smc.yml` (job 10 min, paso por activo 5 min) corre por defecto solo BOOM500; BOOM1000 y V75 solo si se eligen a mano. `bot_diario.yml` corre solo `reporte_boom500.py`.

