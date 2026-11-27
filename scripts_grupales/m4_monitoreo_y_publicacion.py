# -*- coding: utf-8 -*-
"""Misión 4 (TG14): monitoreo calibrado, auditoría y publicación. Une m1, m2 y m3 en un solo contrato, lo valida y arma el tablero.
Uso: python m4_monitoreo_y_publicacion.py QQQ     (activo principal del monitoreo)
Salidas: investing_ai_transparencia.json, predicciones_log.jsonl y, si están la plantilla y el panel, tablero_grupo.html"""
import re
import joblib
from comun_t14 import *
from validar_contrato_transparencia import validar

t = argumentos("QQQ")[0]
tablas = cargar([t])
X, cierre, r = variables_activo(*tablas, t)
datos, ent, pru, _ = particion(X, cierre, r)
VARS = list(X.columns)
m = modelo_vol().fit(ent[VARS], ent["alta_vol"])
# 1) umbrales calibrados: PSI de cada trimestre del entrenamiento (percentil 95)
q_ent = ent.index.to_period("Q")
psi_ent = pd.DataFrame({v: {str(q): psi(ent[v], ent[v][q_ent == q]) for q in sorted(set(q_ent)) if (q_ent == q).sum() >= 40} for v in VARS})
umbral = psi_ent.quantile(0.95)
ult = X.dropna().iloc[-63:]
estado_v = [{"variable": v, "psi_63": round(psi(ent[v], ult[v]), 4), "umbral": round(float(umbral[v]), 4)} for v in VARS]
for e in estado_v:
    e["alarma"] = e["psi_63"] > e["umbral"]
# 2) desempeño trimestral con referencia = tasa base del entrenamiento
p = pd.Series(m.predict_proba(pru[VARS])[:, 1], index=pru.index)
tasa = float(ent["alta_vol"].mean()); trimestres = []
for q in sorted(set(pru.index.to_period("Q"))):
    s = pru.index.to_period("Q") == q
    if s.sum() < 20:
        continue
    y_, p_ = pru.loc[s, "alta_vol"], p[s]
    hab = 1 - brier_score_loss(y_, p_) / brier_score_loss(y_, np.full(len(y_), tasa))
    alarmas = sum(psi(ent[v], X.loc[X.index.to_period("Q") == q, v].dropna()) > umbral[v] for v in VARS)
    trimestres.append({"trimestre": str(q), "sesiones": int(s.sum()), "variables_en_alarma": int(alarmas), "habilidad_brier": round(float(hab), 4),
                       "auc": round(float(roc_auc_score(y_, p_)), 4) if y_.nunique() == 2 else None})
n_al = sum(e["alarma"] for e in estado_v)
ultimo = [x for x in trimestres if x["sesiones"] >= 40][-1]
estado = "ROJO" if (n_al >= 3 or ultimo["habilidad_brier"] <= 0) else ("ÁMBAR" if n_al else "VERDE")
print(f"Monitoreo {t}: {n_al} variables en alarma | último trimestre etiquetado {ultimo['trimestre']} (habilidad {ultimo['habilidad_brier']:.3f}) | ESTADO {estado}")
silenciosas = [x["trimestre"] for x in trimestres if x["variables_en_alarma"] == 0 and x["habilidad_brier"] <= 0]
print("Degradaciones sin ninguna alarma:", silenciosas or "ninguna")
# 3) registro y auditoría reproducible
os.makedirs("modelos", exist_ok=True)
ruta = f"modelos/vol_{t}.joblib"; joblib.dump(m, ruta); h_modelo = huella(open(ruta, "rb").read())
phi, _ = shap_arboles(m, X.dropna().iloc[-10:])
with open("predicciones_log.jsonl", "w", encoding="utf-8") as f:
    for fecha, fila in X.dropna().iloc[-10:].iterrows():
        f.write(json.dumps({"fecha": str(fecha.date()), "activo": t, "sha256_modelo": h_modelo, "variables": {k: float(v) for k, v in fila.items()},
                            "probabilidad": float(m.predict_proba(fila.to_frame().T)[0, 1]),
                            "razones": phi.loc[fecha].abs().nlargest(3).index.tolist()}, ensure_ascii=False) + "\n")
m2_ = joblib.load(ruta)
regs = [json.loads(l) for l in open("predicciones_log.jsonl", encoding="utf-8")]
fallos = [g["fecha"] for g in regs if abs(m2_.predict_proba(pd.DataFrame([g["variables"]])[VARS])[0, 1] - g["probabilidad"]) > 1e-12]
reprod = huella(open(ruta, "rb").read()) == h_modelo and not fallos
print(f"Auditoría: {len(regs)} predicciones reproducidas: {'SÍ' if reprod else 'NO ' + str(fallos)}")
# 4) unir las misiones, validar y publicar
union = {"contrato": CONTRATO, "origen": f"TG14 del grupo (activo de monitoreo {t})", "corte": str(X.dropna().index[-1].date()), "aviso": AVISO,
         "fichas": [], "explicaciones": [], "optimizacion": []}
for archivo in ("m1_clasificacion.json", "m2_regresion.json", "m3_optimizacion.json"):
    if os.path.exists(archivo):
        d = json.load(open(archivo, encoding="utf-8"))
        for k in ("fichas", "explicaciones", "optimizacion"):
            union[k] += d.get(k, [])
    else:
        print("AVISO: falta", archivo, "(ejecute la misión correspondiente)")
if not any(f["id"] == f"vol_{t}" for f in union["fichas"]):
    auc = roc_auc_score(pru["alta_vol"], p); lo, hi = ic_auc(pru["alta_vol"], p)
    union["fichas"].append(ficha(f"vol_{t}", f"{t} · alta volatilidad (XGBoost)", "clasificacion", "AUC prueba", auc, "azar", 0.5,
                                 "con señal en la prueba" if lo > 0.5 else "sin señal demostrada", ic=(lo, hi)))
union["monitoreo"] = {"estado": estado, "regla": "ROJO: >=3 variables sobre su p95 calibrado o habilidad Brier <= 0 en el último trimestre etiquetado; ÁMBAR: 1-2; VERDE: 0",
                      "variables": estado_v, "trimestres": trimestres, "lectura": "VERDE no significa mercado en calma; hubo trimestres peores que la tasa base sin alarmas." if silenciosas else "VERDE no significa mercado en calma."}
union["auditoria"] = {"reproduccion": {"ok": reprod, "registros": len(regs)}, "huellas": [{"nombre": ruta, "sha256": h_modelo[:16]}]}
errores = validar(union)
if errores:
    print("El contrato NO pasa la validación:", errores[:10]); sys.exit(1)
guardar("investing_ai_transparencia.json", union)
for carpeta in (".", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")):
    pj, pt = os.path.join(carpeta, "panel_transparencia.js"), os.path.join(carpeta, "plantilla_tablero.html")
    if os.path.exists(pj) and os.path.exists(pt):
        js = open(pj, encoding="utf-8").read(); css = re.search(r"const ESTILOS = `(.*?)`;", js, re.S).group(1)
        html = open(pt, encoding="utf-8").read().replace("__ESTILOS__", css).replace("__JS__", js).replace(
            "__DATA__", json.dumps(union, ensure_ascii=False).replace("</", "<\\/"))
        open("tablero_grupo.html", "w", encoding="utf-8").write(html); print("Tablero: tablero_grupo.html")
        break
