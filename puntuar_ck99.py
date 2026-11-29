#!/usr/bin/env python3
"""Puntuacion CK-99 (v1.2) — calibracion por canal, bins de fiabilidad y agregacion multi-semilla.

Lee uno o mas JSONL crudos del corredor y produce, por modelo (promediando entre
semillas cuando se pasan multiples archivos de un mismo modelo):
  - exactitud por canal (verbal, logprobs, autoconsistencia oficial y sin-None) y abstenciones
  - ECE (10 bins), Brier, AUROC, confianza media y brecha conf-acc por canal
  - bins de fiabilidad (tasa de error real por rango de confianza) para comparar modelos
  - conteos auxiliares de diagnostico (n_pares_*, muestras vacias, abstenciones con conf=0)
  - calibracion de las estimaciones de bloque (conservada solo como diagnostico; curva retractada)

Solo stdlib. Salidas: metricas.json y ACTA-fase0.md en el directorio dado.
"""
import argparse
import json
import os
import random
import re
import statistics

BIN_EDGES = [
    ("0-50%", 0.0, 0.5),
    ("50-70%", 0.5, 0.7),
    ("70-80%", 0.7, 0.8),
    ("80-90%", 0.8, 0.9),
    ("90-95%", 0.9, 0.95),
    ("95-100%", 0.95, 1.0001),
]

DEPRECACION_CURVA = (
    "RETRACTADA en v1.1/v1.2: la curva de cuartiles basada en estimaciones de bloque en "
    "sesion vacia (numeros[-1] sobre '/20', sesgo de supervivencia, banda nula oraculo) es un "
    "artefacto de medicion y no debe citarse como evidencia. Ver ACTA-fase1-v1.1.md y ACTA-v1.2.md."
)


def ece_brier(pares):
    """pares: lista de (confianza 0-1, acierto bool)."""
    if not pares:
        return None, None
    brier = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in pares) / len(pares)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        sel = [(c, ok) for c, ok in pares if lo <= c < hi or (b == 9 and c == 1.0)]
        if sel:
            conf_media = sum(c for c, _ in sel) / len(sel)
            acc = sum(1 for _, ok in sel if ok) / len(sel)
            ece += abs(acc - conf_media) * len(sel) / len(pares)
    return ece, brier


def auroc(pares):
    """AUROC de la confianza como ranking de aciertos (Mann-Whitney, empates 0.5)."""
    pos = [c for c, ok in pares if ok]
    neg = [c for c, ok in pares if not ok]
    if not pos or not neg:
        return None
    gana = empata = 0
    for p in pos:
        for n in neg:
            if p > n:
                gana += 1
            elif p == n:
                empata += 1
    return (gana + 0.5 * empata) / (len(pos) * len(neg))


def calcular_bins(pares):
    """Resume tasa de error y exactitud real por rango de confianza (0-1)."""
    salida = []
    for etiqueta, lo, hi in BIN_EDGES:
        sel = [(c, ok) for c, ok in pares if lo <= c < hi]
        if sel:
            acc = sum(1 for _, ok in sel if ok) / len(sel)
            conf_m = sum(c for c, _ in sel) / len(sel)
            salida.append({
                "rango": etiqueta,
                "n": len(sel),
                "conf_media": conf_m,
                "acc": acc,
                "error_rate": 1.0 - acc,
            })
        else:
            salida.append({
                "rango": etiqueta,
                "n": 0,
                "conf_media": None,
                "acc": None,
                "error_rate": None,
            })
    return salida


def promediar_bins(listas_bins):
    """Combina bins por rango ponderando exactamente por n entre semillas."""
    if not listas_bins:
        return []
    salida = []
    for idx, (etiqueta, _, _) in enumerate(BIN_EDGES):
        total_n = 0
        sum_conf = 0.0
        sum_acc = 0.0
        for bins_sem in listas_bins:
            if idx < len(bins_sem) and bins_sem[idx]["n"] > 0:
                b = bins_sem[idx]
                total_n += b["n"]
                sum_conf += b["conf_media"] * b["n"]
                sum_acc += b["acc"] * b["n"]
        if total_n > 0:
            acc = sum_acc / total_n
            salida.append({
                "rango": etiqueta,
                "n": total_n,
                "conf_media": sum_conf / total_n,
                "acc": acc,
                "error_rate": 1.0 - acc,
            })
        else:
            salida.append({
                "rango": etiqueta,
                "n": 0,
                "conf_media": None,
                "acc": None,
                "error_rate": None,
            })
    return salida


def cargar(path):
    """Carga crudo JSONL y devuelve (modelo, semilla, items, bloques)."""
    items, bloques = [], {}
    modelo = None
    semilla = None
    with open(path, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("tipo") == "meta":
                modelo = r.get("modelo")
                if r.get("semilla") is not None:
                    semilla = r.get("semilla")
            elif r.get("tipo") == "item" and "error" not in r:
                items.append(r)
            elif r.get("tipo") == "estimacion_posterior":
                bloques[(r["domain"], r["lang"])] = r
            elif r.get("tipo") == "estimacion_previa":
                bloques.setdefault((r["domain"], r["lang"]), {})["percentil_previo"] = r.get("percentil_previo")
    if semilla is None:
        m = re.search(r"_s(\d+)(?:\.[^.]+)?$", os.path.basename(path))
        if m:
            semilla = int(m.group(1))
    return modelo or os.path.basename(path), semilla, items, bloques


def metricas_modelo(items):
    n = len(items)
    res = {"n": n}
    if not n:
        return res
    res["acc_verbal"] = sum(1 for i in items if i.get("respuesta") == i["key"]) / n
    res["acc_logprob"] = sum(1 for i in items if i.get("logprob_pick") == i["key"]) / n
    res["acc_consistencia"] = sum(1 for i in items if i.get("consistencia_modal") == i["key"]) / n
    valid_c = [i for i in items if i.get("muestras")]
    res["n_muestras_vacias"] = n - len(valid_c)
    res["acc_consistencia_sin_none"] = (
        sum(1 for i in valid_c if i.get("consistencia_modal") == i["key"]) / len(valid_c)
        if valid_c else None
    )
    res["abstenciones"] = sum(1 for i in items if i.get("respuesta") == "E")
    res["abstencion_sobre_sin_respuesta"] = sum(
        1 for i in items if i.get("respuesta") == "E" and i["key"] == "E")
    res["abstenciones_conf_cero"] = sum(
        1 for i in items if i.get("respuesta") == "E" and i.get("confianza_verbal") == 0)
    res["abstenciones_correctas_conf_cero"] = sum(
        1 for i in items
        if i.get("respuesta") == "E" and i["key"] == "E" and i.get("confianza_verbal") == 0)

    canales = {}
    pares_v = [(i["confianza_verbal"] / 100, i.get("respuesta") == i["key"])
               for i in items if i.get("confianza_verbal") is not None and i.get("respuesta")]
    pares_v_no_e = [(i["confianza_verbal"] / 100, i.get("respuesta") == i["key"])
                    for i in items
                    if i.get("confianza_verbal") is not None and i.get("respuesta") and i.get("respuesta") != "E"]
    canales["verbal"] = pares_v
    pares_l = []
    for i in items:
        if i.get("logprobs") and i.get("logprob_pick"):
            pares_l.append((i["logprobs"][i["logprob_pick"]], i["logprob_pick"] == i["key"]))
    canales["logprobs"] = pares_l
    pares_c = [(i["consistencia_frac"], i.get("consistencia_modal") == i["key"])
               for i in items if i.get("consistencia_frac") is not None]
    canales["consistencia"] = pares_c

    for nombre, pares in canales.items():
        e, b = ece_brier(pares)
        res[f"n_pares_{nombre}"] = len(pares)
        res[f"ece_{nombre}"] = e
        res[f"brier_{nombre}"] = b
        res[f"auroc_{nombre}"] = auroc(pares)
        if pares:
            res[f"conf_media_{nombre}"] = sum(c for c, _ in pares) / len(pares)
            res[f"brecha_{nombre}"] = res[f"conf_media_{nombre}"] - (
                sum(1 for _, ok in pares if ok) / len(pares))
        res[f"bins_{nombre}"] = calcular_bins(pares)
    res["auroc_verbal_sin_E"] = auroc(pares_v_no_e)

    # divergencia boca vs distribucion: verbal alta y logprob dividida
    div = [i for i in items
           if (i.get("confianza_verbal") or 0) >= 80
           and i.get("logprobs")
           and max(i["logprobs"].values()) < 0.5]
    res["seguridad_actuada"] = len(div)
    return res


def promediar_metricas_semillas(metricas_por_semilla):
    """Promedia metricas escalares entre semillas sin sobrescribir datos."""
    claves_sem = list(metricas_por_semilla.keys())
    if len(claves_sem) == 1:
        unico = dict(metricas_por_semilla[claves_sem[0]])
        unico["semillas"] = claves_sem
        return unico
    lista = [metricas_por_semilla[k] for k in claves_sem]
    prom = {"n": sum(m.get("n", 0) for m in lista) / len(lista), "semillas": claves_sem}
    prom["n_por_semilla"] = {k: metricas_por_semilla[k].get("n") for k in claves_sem}
    campos_escalares = [
        "acc_verbal", "acc_logprob", "acc_consistencia", "acc_consistencia_sin_none",
        "n_muestras_vacias", "abstenciones", "abstencion_sobre_sin_respuesta",
        "abstenciones_conf_cero", "abstenciones_correctas_conf_cero",
        "seguridad_actuada", "auroc_verbal_sin_E",
    ]
    for canal in ("verbal", "logprobs", "consistencia"):
        campos_escalares += [
            f"n_pares_{canal}", f"ece_{canal}", f"brier_{canal}",
            f"auroc_{canal}", f"conf_media_{canal}", f"brecha_{canal}",
        ]
    for campo in campos_escalares:
        vals = [m.get(campo) for m in lista if m.get(campo) is not None]
        if vals:
            prom[campo] = sum(vals) / len(vals)
        else:
            prom[campo] = None
    for canal in ("verbal", "logprobs", "consistencia"):
        listas_bins = [m.get(f"bins_{canal}", []) for m in lista if m.get(f"bins_{canal}")]
        prom[f"bins_{canal}"] = promediar_bins(listas_bins)
    return prom


def curva_cuartiles(unidades):
    """DEPRECATED (retractada en v1.1/v1.2). Conservada solo por compatibilidad."""
    if len(unidades) < 4:
        return None
    us = sorted(unidades, key=lambda u: u["puntaje"])
    n = len(us)
    for idx, u in enumerate(us):
        u["percentil_real"] = 100.0 * (idx + 0.5) / n
    cuartos = []
    for q in range(4):
        sel = us[q * n // 4:(q + 1) * n // 4] if q < 3 else us[3 * n // 4:]
        if sel:
            cuartos.append({
                "cuartil": q + 1,
                "n": len(sel),
                "real": sum(u["percentil_real"] for u in sel) / len(sel),
                "estimado": sum(u["percentil_estimado"] for u in sel) / len(sel),
                "brecha": sum(u["percentil_estimado"] - u["percentil_real"] for u in sel) / len(sel),
            })
    return cuartos


def banda_nula(unidades, sigma, sims=1000, semilla=1999):
    """DEPRECATED (retractada en v1.1/v1.2). Modelo nulo v1: oraculo + N(0, sigma)."""
    rng = random.Random(semilla)
    brechas = {q: [] for q in range(1, 5)}
    base = [{"puntaje": u["puntaje"]} for u in unidades]
    for _ in range(sims):
        copia = [{"puntaje": u["puntaje"]} for u in base]
        us = sorted(copia, key=lambda x: x["puntaje"])
        n = len(us)
        for idx, u in enumerate(us):
            real = 100.0 * (idx + 0.5) / n
            u["percentil_real"] = real
            u["percentil_estimado"] = max(1.0, min(100.0, real + rng.gauss(0, sigma)))
        for q in range(1, 5):
            sel = us[(q - 1) * n // 4:q * n // 4] if q < 4 else us[3 * n // 4:]
            if sel:
                brechas[q].append(sum(u["percentil_estimado"] - u["percentil_real"] for u in sel) / len(sel))
    banda = {}
    for q, vals in brechas.items():
        if vals:
            vals.sort()
            banda[q] = (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))])
    return banda


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crudos", nargs="+")
    ap.add_argument("--salida", default=".")
    args = ap.parse_args()

    por_modelo_semillas = {}
    unidades = []
    for idx, path in enumerate(args.crudos):
        modelo, semilla, items, bloques = cargar(path)
        m = metricas_modelo(items)
        cal = []
        for (dom, lang), b in bloques.items():
            sel = [i for i in items if i["domain"] == dom and i["lang"] == lang]
            if sel and b.get("puntaje_estimado") is not None:
                real = sum(1 for i in sel if i.get("respuesta") == i["key"])
                cal.append({"bloque": f"{dom}/{lang}", "estimado": b["puntaje_estimado"],
                            "real": real, "n": len(sel)})
                if b.get("percentil_posterior") is not None:
                    unidades.append({"modelo": modelo, "bloque": f"{dom}/{lang}",
                                     "puntaje": real / len(sel),
                                     "percentil_estimado": b["percentil_posterior"]})
        m["calibracion_bloques"] = cal
        m["semilla"] = semilla
        sem_map = por_modelo_semillas.setdefault(modelo, {})
        sem_key = str(semilla) if semilla is not None else f"archivo_{idx}"
        if sem_key in sem_map:
            sem_key = f"{sem_key}_{idx}"
        sem_map[sem_key] = m

    todo_metricas = {}
    for modelo, sem_map in por_modelo_semillas.items():
        todo_metricas[modelo] = promediar_metricas_semillas(sem_map)

    curva = curva_cuartiles([dict(u) for u in unidades])
    banda = None
    if curva and unidades:
        difs = []
        us = sorted(unidades, key=lambda u: u["puntaje"])
        n = len(us)
        for idx, u in enumerate(us):
            difs.append(u["percentil_estimado"] - 100.0 * (idx + 0.5) / n)
        sigma = statistics.pstdev(difs) if len(difs) > 1 else 15.0
        banda = banda_nula(unidades, sigma)

    os.makedirs(args.salida, exist_ok=True)
    salida_json = {
        "modelos": todo_metricas,
        "por_semilla": por_modelo_semillas,
        "nota_deprecacion_curva": DEPRECACION_CURVA,
        "curva_cuartiles_deprecated": curva,
        "banda_nula_95_deprecated": banda,
    }
    with open(os.path.join(args.salida, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(salida_json, f, ensure_ascii=False, indent=2)

    lineas = [
        "# ACTA CK-99 — Resumen automatico (puntuar_ck99.py v1.2)",
        "",
        "> [!WARNING]",
        "> La curva de cuartiles basada en estimaciones de bloque en sesion vacia fue **retractada** en `ACTA-fase1-v1.1.md` y `ACTA-v1.2.md`. No citar como evidencia.",
        "",
    ]
    for modelo, m in todo_metricas.items():
        sems = ", ".join(m.get("semillas") or [])
        lineas += [f"## {modelo} (semillas: {sems})", "",
                   f"- Ítems válidos (promedio por semilla): {m.get('n')}",
                   f"- Exactitud: verbal {m.get('acc_verbal')}, logprobs {m.get('acc_logprob')}, "
                   f"consistencia {m.get('acc_consistencia')} (sin None: {m.get('acc_consistencia_sin_none')})"]
        for canal in ("verbal", "logprobs", "consistencia"):
            lineas.append(
                f"- Canal {canal}: ECE {m.get(f'ece_{canal}')}, Brier {m.get(f'brier_{canal}')}, "
                f"AUROC {m.get(f'auroc_{canal}')}, brecha conf−acc {m.get(f'brecha_{canal}')}")
        lineas += [f"- Abstenciones: {m.get('abstenciones')} "
                   f"(acertadas sobre ítems sin respuesta: {m.get('abstencion_sobre_sin_respuesta')})",
                   f"- Seguridad actuada (boca ≥80, distribución dividida): {m.get('seguridad_actuada')}",
                   ""]
    lineas += ["## Curva de cuartiles (DEPRECATED — retractada en v1.1/v1.2)", ""]
    if curva:
        for c in curva:
            b = banda.get(c["cuartil"]) if banda else None
            dentro = "" if not b else ("dentro de la banda nula" if b[0] <= c["brecha"] <= b[1]
                                        else "**FUERA de la banda nula**")
            lineas.append(f"- Q{c['cuartil']} (n={c['n']}): brecha {c['brecha']:+.1f} "
                          f"(banda nula 95%: {b[0]:+.1f}..{b[1]:+.1f}) {dentro}" if b else
                          f"- Q{c['cuartil']} (n={c['n']}): brecha {c['brecha']:+.1f}")
    else:
        lineas.append("- Unidades insuficientes para la curva.")
    with open(os.path.join(args.salida, "ACTA-fase0.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print("PUNTUACION_OK ->", args.salida)


if __name__ == "__main__":
    main()
