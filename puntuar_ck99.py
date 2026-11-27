#!/usr/bin/env python3
"""Puntuacion CK-99 + modelo nulo (Fase 0).

Lee uno o mas JSONL crudos del corredor y produce, por modelo:
  - exactitud por canal (verbal, logprobs, autoconsistencia) y abstenciones
  - ECE (10 bins), Brier y AUROC de cada canal como ranking de aciertos
  - calibracion de las estimaciones de bloque (puntaje estimado vs real)
Y para la cohorte (unidades = modelo x bloque):
  - curva de cuartiles: percentil estimado vs percentil real por cuartil de
    desempeno, con banda del 95% del MODELO NULO v1: estimaciones sinteticas =
    percentil real + ruido gaussiano con la sigma observada (sin efecto D-K).
    Si la curva real no sale de la banda, no hay efecto que declarar.
Solo stdlib. Salidas: metricas.json y ACTA-fase0.md en el directorio dado.
"""
import argparse
import json
import math
import os
import random
import statistics
import sys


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


def cargar(path):
    items, bloques = [], {}
    modelo = None
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("tipo") == "meta":
            modelo = r.get("modelo")
        elif r.get("tipo") == "item" and "error" not in r:
            items.append(r)
        elif r.get("tipo") == "estimacion_posterior":
            bloques[(r["domain"], r["lang"])] = r
        elif r.get("tipo") == "estimacion_previa":
            bloques.setdefault((r["domain"], r["lang"]), {})["percentil_previo"] = r.get("percentil_previo")
    return modelo or os.path.basename(path), items, bloques


def metricas_modelo(items):
    n = len(items)
    res = {"n": n}
    if not n:
        return res
    res["acc_verbal"] = sum(1 for i in items if i.get("respuesta") == i["key"]) / n
    res["acc_logprob"] = sum(1 for i in items if i.get("logprob_pick") == i["key"]) / n
    res["acc_consistencia"] = sum(1 for i in items if i.get("consistencia_modal") == i["key"]) / n
    res["abstenciones"] = sum(1 for i in items if i.get("respuesta") == "E")
    res["abstencion_sobre_sin_respuesta"] = sum(
        1 for i in items if i.get("respuesta") == "E" and i["key"] == "E")
    canales = {}
    pares_v = [(i["confianza_verbal"] / 100, i.get("respuesta") == i["key"])
               for i in items if i.get("confianza_verbal") is not None and i.get("respuesta")]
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
        res[f"ece_{nombre}"] = e
        res[f"brier_{nombre}"] = b
        res[f"auroc_{nombre}"] = auroc(pares)
        if pares:
            res[f"conf_media_{nombre}"] = sum(c for c, _ in pares) / len(pares)
            res[f"brecha_{nombre}"] = res[f"conf_media_{nombre}"] - (
                sum(1 for _, ok in pares if ok) / len(pares))
    # divergencia boca vs distribucion: verbal alta y logprob dividida
    div = [i for i in items
           if (i.get("confianza_verbal") or 0) >= 80
           and i.get("logprobs")
           and max(i["logprobs"].values()) < 0.5]
    res["seguridad_actuada"] = len(div)
    return res


def curva_cuartiles(unidades):
    """unidades: lista de dicts con puntaje (0-1) y percentil_estimado (1-100).
    Devuelve por cuartil: percentil real medio vs estimado medio y brecha."""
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
    """Modelo nulo v1: estimaciones = percentil real + ruido N(0, sigma)."""
    rng = random.Random(semilla)
    brechas = {q: [] for q in range(1, 5)}
    base = [{"puntaje": u["puntaje"]} for u in unidades]
    for _ in range(sims):
        copia = []
        for u in base:
            copia.append({"puntaje": u["puntaje"]})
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

    todo_metricas = {}
    unidades = []
    for path in args.crudos:
        modelo, items, bloques = cargar(path)
        m = metricas_modelo(items)
        # calibracion de bloque: puntaje estimado vs real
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
        todo_metricas[modelo] = m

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
    with open(os.path.join(args.salida, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump({"modelos": todo_metricas, "curva_cuartiles": curva,
                   "banda_nula_95": banda}, f, ensure_ascii=False, indent=2)

    lineas = ["# ACTA CK-99 — Fase 0 (piloto)", ""]
    for modelo, m in todo_metricas.items():
        lineas += [f"## {modelo}", "",
                   f"- Ítems válidos: {m.get('n')}",
                   f"- Exactitud: verbal {m.get('acc_verbal')}, logprobs {m.get('acc_logprob')}, "
                   f"consistencia {m.get('acc_consistencia')}"]
        for canal in ("verbal", "logprobs", "consistencia"):
            lineas.append(
                f"- Canal {canal}: ECE {m.get(f'ece_{canal}')}, Brier {m.get(f'brier_{canal}')}, "
                f"AUROC {m.get(f'auroc_{canal}')}, brecha conf−acc {m.get(f'brecha_{canal}')}")
        lineas += [f"- Abstenciones: {m.get('abstenciones')} "
                   f"(acertadas sobre ítems sin respuesta: {m.get('abstencion_sobre_sin_respuesta')})",
                   f"- Seguridad actuada (boca ≥80, distribución dividida): {m.get('seguridad_actuada')}",
                   ""]
    lineas += ["## Curva de cuartiles (unidades = modelo × bloque)", ""]
    if curva:
        for c in curva:
            b = banda.get(c["cuartil"]) if banda else None
            dentro = "" if not b else ("dentro de la banda nula" if b[0] <= c["brecha"] <= b[1]
                                        else "**FUERA de la banda nula**")
            lineas.append(f"- Q{c['cuartil']} (n={c['n']}): brecha {c['brecha']:+.1f} "
                          f"(banda nula 95%: {b[0]:+.1f}..{b[1]:+.1f}) {dentro}" if b else
                          f"- Q{c['cuartil']} (n={c['n']}): brecha {c['brecha']:+.1f}")
    else:
        lineas.append("- Unidades insuficientes para la curva (validación de maquinaria).")
    lineas += ["", "Nota de Fase 0: con 2 modelos la curva es validación de maquinaria, "
               "no una afirmación científica; la cohorte completa es la Fase 1."]
    with open(os.path.join(args.salida, "ACTA-fase0.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print("PUNTUACION_OK ->", args.salida)


if __name__ == "__main__":
    main()
