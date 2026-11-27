# -*- coding: utf-8 -*-
"""Misión 2 (TG14): explicar la REGRESIÓN de volatilidad futura (y mostrar el caso sin señal: retorno a 22 sesiones).
Uso: python m2_explicar_regresion.py QQQ,BVN     Salida: m2_regresion.json"""
from comun_t14 import *

tickers = argumentos("QQQ,BVN")
tablas = cargar(tickers)
fichas, explicaciones, filas = [], [], []
for t in tickers:
    X, cierre, r = variables_activo(*tablas, t)
    datos, ent, pru, _ = particion(X, cierre, r)
    VARS = list(X.columns)
    params = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, min_child_weight=20, random_state=SEMILLA, n_jobs=1)
    m = XGBRegressor(**params).fit(ent[VARS], ent["vol_fut"])
    lin = LinearRegression().fit(ent[["vol_5", "vol_22", "vol_66"]], ent["vol_fut"])
    y, p, pers = pru["vol_fut"].values, m.predict(pru[VARS]), pru["vol_22"].values
    mae_m, mae_p, mae_l = mean_absolute_error(y, p), mean_absolute_error(y, pers), mean_absolute_error(y, lin.predict(pru[["vol_5", "vol_22", "vol_66"]]))
    mejora = 100 * (1 - mae_m / mae_p)
    lo, hi = ic_bloques(lambda i: 100 * (1 - np.abs(y[i] - p[i]).mean() / np.abs(y[i] - pers[i]).mean()), len(y))
    verdict = "con señal frente a la persistencia (IC sobre 0)" if lo > 0 else "sin señal demostrada (el IC incluye 0)"
    y_ret = ((cierre.shift(-22) / cierre - 1) * 100).reindex(datos.index)
    m_ret = XGBRegressor(**params).fit(ent[VARS], y_ret.reindex(ent.index))
    r2_ret = r2_score(y_ret.reindex(pru.index), m_ret.predict(pru[VARS]))
    phi_pru, base = shap_arboles(m, pru[VARS])
    err = np.abs(base + phi_pru.sum(axis=1).values - p).max()
    hoy = X.dropna().iloc[[-1]]
    phi_hoy, base = shap_arboles(m, hoy)
    pred = float(m.predict(hoy)[0])
    id_ = f"volreg_{t}"
    fichas.append(ficha(id_, f"{t} · volatilidad de las próximas 22 sesiones (XGBoost)", "regresion", "mejora del MAE % sobre persistencia", mejora,
                        "persistencia", 0.0, verdict, ic=(lo, hi), version=huella(id_ + str(params) + huella(pd.util.hash_pandas_object(X).values.tobytes()))[:12]))
    explicaciones.append({"id": id_, "familia": "regresion", "nombre": f"{t} · volatilidad de las próximas 22 sesiones", "unidades": "% diario",
                          "global": lista(phi_pru.abs().mean(), 8),
                          "locales": [{"activo": t, "fecha": str(hoy.index[0].date()), "base": round(base, 6), "salida": round(pred, 6), "contribuciones": lista(phi_hoy.iloc[0])}],
                          "nota": f"Referencia: persistencia. Retorno a 22 sesiones: R² {r2_ret:.2f} (no usar sus explicaciones). Aditividad: {err:.1e}."})
    filas.append([t, mae_p, mae_l, mae_m, mejora, lo, hi, r2_score(y, p), pred * np.sqrt(252), ", ".join(phi_hoy.iloc[0].abs().nlargest(3).index), r2_ret])
tabla = pd.DataFrame(filas, columns=["activo", "MAE persist.", "MAE lineal", "MAE XGB", "mejora %", "IC inf", "IC sup", "R2 XGB", "vol. hoy % anual", "top-3 SHAP", "R2 retorno 22"])
print(tabla.round(3).to_string(index=False))
guardar("m2_regresion.json", {"contrato": CONTRATO, "origen": "TG14 Misión 2", "corte": str(hoy.index[0].date()), "aviso": AVISO,
                              "fichas": fichas, "explicaciones": explicaciones})
