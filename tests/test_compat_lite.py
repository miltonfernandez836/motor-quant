"""El Lite (reporte_smc.py) no se toca hasta el Bloque 5: debe seguir dibujando con el núcleo actual."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reporte_smc as rep  # noqa: E402
import smc_nucleo as smc  # noqa: E402
from test_smc_nucleo import CAPAS_FASE2, CON_CDC, CFG, _dfs_completos, serie_aleatoria, velas  # noqa: E402


def _dibujar(dfs, cfg=None):
    df = dfs["M15"]
    res = smc.analizar(dfs, cfg)
    precio = float(df["close"].iloc[-1])
    extra = {k: smc.seleccionar_capa(v, precio, -1e9, 1e9)
             for k, v in smc.calcular_capas(res, dfs, CAPAS_FASE2, cfg).items()}
    cands = smc.candidatas(res["M15"], precio)
    return res, extra, rep.construir_figura(df, res, cands, 400, CAPAS_FASE2, extra=extra)


def test_el_lite_dibuja_con_todas_las_capas():
    res, extra, fig = _dibujar(_dfs_completos(serie_aleatoria(2000, 3)))
    assert extra["fvg"] and res["M15"]["tr"] is not None and fig.data


def test_el_lite_dibuja_el_tr_de_trabajo_y_el_tr_en_formacion():
    for lista in (CON_CDC, CON_CDC[:9]):          # con TR establecido y solo en formación
        df = velas(lista)
        res, _, fig = _dibujar({"M15": df, "H1": df, "H4": df, "D1": df}, CFG)
        assert (res["M15"]["tr_trabajo"] or res["M15"]["tr_formacion"]) and fig.data
