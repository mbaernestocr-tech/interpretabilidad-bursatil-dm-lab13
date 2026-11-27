# -*- coding: utf-8 -*-
"""Misión 3 (TG14): explicar la OPTIMIZACIÓN del portafolio (Euler, Shapley exacto, fragilidad) con su prueba fuera de muestra.
Uso: python m3_explicar_optimizacion.py BVN,FSM,SCCO,BHP,B,AAPL,JPM,XOM,KO,PFE     (de 4 a 12 activos)  Salida: m3_optimizacion.json"""
from comun_t14 import *
from sklearn.covariance import LedoitWolf

port = argumentos("BVN,FSM,SCCO,BHP,B,AAPL,JPM,XOM,KO,PFE")
if not 4 <= len(port) <= 12:
    raise SystemExit("Use de 4 a 12 activos (Shapley exacto crece como 2^n).")
cierres = cargar(port + ["SPY"])[0]
RET = cierres[port].pct_change().dropna()
X, c_spy, r_spy = variables_activo(*cargar(["SPY"]), "SPY")
corte = particion(X, c_spy, r_spy)[2].index.min()          # inicio de la prueba del Tema 13


def estimar(v):
    return v.mean().values * 252, LedoitWolf().fit(v.values).covariance_ * 252


mu_p, cov_p = estimar(RET.loc[:corte].iloc[-756:])
w_ms = optimizar(mu_p, cov_p)
fuera = RET.loc[corte:]
oos = []
for nombre, w in [("Máximo Sharpe", w_ms), ("1/N", np.full(len(port), 1 / len(port)))]:
    rr = fuera.values @ w
    oos.append({"cartera": nombre, "Sharpe en la estimación": round(float((w @ mu_p) / np.sqrt(w @ cov_p @ w)), 4),
                "Sharpe fuera": round(float(rr.mean() / rr.std() * np.sqrt(252)), 4)})
mu, cov = estimar(RET.iloc[-756:])
w = optimizar(mu, cov)
vol = float(np.sqrt(w @ cov @ w)); ret = float(w @ mu)
rc = w * (cov @ w) / vol
phi, v_total = shapley_sharpe(mu, cov)
rs = np.random.default_rng(SEMILLA)
ee = np.sqrt(np.diag(cov) / 3)
sim = np.array([optimizar(mu + rs.normal(0, ee), cov) for _ in range(300)])
tabla = pd.DataFrame({"peso %": w * 100, "retorno pp": w * mu * 100, "riesgo pp": rc * 100, "Shapley": phi,
                      "p5 %": np.percentile(sim, 5, axis=0) * 100, "p95 %": np.percentile(sim, 95, axis=0) * 100}, index=port)
print(tabla.sort_values("peso %", ascending=False).round(3).to_string())
print(f"Sharpe {ret/vol:.4f} | Σ Shapley {phi.sum():.4f} = v(todos) {v_total:.4f} | Σ riesgo {rc.sum()*100:.4f} = volatilidad {vol*100:.4f}")
print(pd.DataFrame(oos).to_string(index=False))
mejor = oos[0]["Sharpe fuera"] > oos[1]["Sharpe fuera"]
id_ = "maxsharpe_grupo"
activos = [{"activo": a, "peso_pct": round(float(w[i] * 100), 4), "contrib_riesgo_pp": round(float(rc[i] * 100), 5), "contrib_retorno_pp": round(float(w[i] * mu[i] * 100), 5),
            "shapley_sharpe": round(float(phi[i]), 6), "p5_peso_pct": round(float(tabla["p5 %"].iloc[i]), 2), "p95_peso_pct": round(float(tabla["p95 %"].iloc[i]), 2)}
           for i, a in enumerate(port)]
guardar("m3_optimizacion.json", {"contrato": CONTRATO, "origen": "TG14 Misión 3", "corte": str(RET.index[-1].date()), "aviso": AVISO,
    "fichas": [ficha(id_, f"Portafolio del grupo ({len(port)} activos) · máximo Sharpe", "optimizacion", "Sharpe fuera de muestra", oos[0]["Sharpe fuera"], "1/N",
                     oos[1]["Sharpe fuera"], "con señal: supera a 1/N fuera de muestra" if mejor else "sin señal demostrada: no supera a 1/N fuera de muestra",
                     version=huella(id_ + str(w.round(6).tolist()))[:12])],
    "optimizacion": [{"id": id_, "nombre": "Portafolio del grupo · máximo Sharpe (tope 30 %)", "ventana": "756 sesiones", "sharpe": round(ret / vol, 4),
                      "valor_juego": round(v_total, 4), "retorno_pct": round(ret * 100, 4), "volatilidad_pct": round(vol * 100, 4), "activos": activos,
                      "definicion_shapley": "v(S) = Sharpe máximo al optimizar solo los activos de S.", "fuera_de_muestra": oos}]})
