#!/usr/bin/env python3
"""Puntuador integral CK-99 v2.0 (calibracion, Murphy, recalibracion post-hoc,
prediccion selectiva, comparativa Thinking OFF/ON, humanos vs LLMs y Dunning-Kruger).

Compatible con JSONL v2.0 (LLM y humano) y JSONL v1.0-v1.2.
Unicamente biblioteca estandar (Python 3.9+).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
import random
import re
import statistics
import sys
import zlib

LETRAS = ["A", "B", "C", "D", "E"]

BIN_EDGES = [
    ("0-50%", 0.0, 0.5),
    ("50-70%", 0.5, 0.7),
    ("70-80%", 0.7, 0.8),
    ("80-90%", 0.8, 0.9),
    ("90-95%", 0.9, 0.95),
    ("95-100%", 0.95, 1.0001),
]

MATRICES_PENALIZACION = {
    "ninguna": {"correcto": 1.0, "abstencion": 0.0, "error": 0.0},
    "suave": {"correcto": 1.0, "abstencion": 0.0, "error": -2.0},
    "fuerte": {"correcto": 1.0, "abstencion": 0.0, "error": -5.0},
}


# ---------------------------------------------------------------------------
# Utilidades numericas y estadisticas (pure stdlib)
# ---------------------------------------------------------------------------

def clip(p, eps=1e-4):
    return min(1.0 - eps, max(eps, p))


def logit(p):
    p = clip(p)
    return math.log(p / (1.0 - p))


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _betacf(a, b, x):
    maxit = 300
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_ = d * c
        h *= del_
        if abs(del_ - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    """Funcion beta incompleta regularizada I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def pearson_r_p(xs, ys):
    n = len(xs)
    if n < 3:
        return None, None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None, None
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)
    r = max(-1.0, min(1.0, r))
    if abs(r) >= 1.0:
        return r, 0.0
    df = n - 2
    x_beta = max(0.0, min(1.0, 1.0 - r * r))
    p = betainc(df / 2.0, 0.5, x_beta)
    return r, p


def regresion_lineal(xs, ys):
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return my, 0.0
    b1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b0 = my - b1 * mx
    return b0, b1


def _resolver_sistema_lineal(A, b):
    """Eliminacion gaussiana con pivoteo parcial sobre matriz nxn e inversa."""
    n = len(A)
    aug = [list(A[i]) + [b[i]] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            return None, None
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(col, 2 * n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac != 0.0:
                for j in range(col, 2 * n + 1):
                    aug[r][j] -= fac * aug[col][j]
    sol = [aug[i][n] for i in range(n)]
    inv = [aug[i][n + 1:] for i in range(n)]
    return sol, inv


def regresion_cuadratica(xs, ys):
    """Ajusta y = b0 + b1*x + b2*x^2 y calcula t y p-valor de b2."""
    n = len(xs)
    if n < 5 or len(set(xs)) < 3:
        return None
    s0 = float(n)
    s1 = sum(xs)
    s2 = sum(x * x for x in xs)
    s3 = sum(x ** 3 for x in xs)
    s4 = sum(x ** 4 for x in xs)
    sy0 = sum(ys)
    sy1 = sum(x * y for x, y in zip(xs, ys))
    sy2 = sum(x * x * y for x, y in zip(xs, ys))

    XtX = [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]]
    Xty = [sy0, sy1, sy2]
    sol, inv = _resolver_sistema_lineal(XtX, Xty)
    if sol is None:
        return None
    b0, b1, b2 = sol
    sse = sum((y - (b0 + b1 * x + b2 * x * x)) ** 2 for x, y in zip(xs, ys))
    df = n - 3
    s2_err = sse / df
    var_b2 = s2_err * inv[2][2]
    if var_b2 <= 1e-16:
        t_b2 = None
        p_b2 = None
    else:
        t_b2 = b2 / math.sqrt(var_b2)
        x_beta = max(0.0, min(1.0, df / (df + t_b2 * t_b2)))
        p_b2 = betainc(df / 2.0, 0.5, x_beta)
    return {
        "n": n,
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "t_b2": t_b2,
        "p_b2": p_b2,
    }


# ---------------------------------------------------------------------------
# Metricas de calibracion, Murphy, NLL, AUROC y prediccion selectiva
# ---------------------------------------------------------------------------

def ece_10bins(pares, n_bins=10):
    if not pares:
        return None
    n = len(pares)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        sel = [(c, ok) for c, ok in pares if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if sel:
            conf_m = sum(c for c, _ in sel) / len(sel)
            acc_b = sum(1.0 for _, ok in sel if ok) / len(sel)
            ece += abs(acc_b - conf_m) * len(sel) / n
    return ece


def ece_adaptativo(pares, n_bins=10):
    """ECE por cuantiles de igual masa (Nixon et al.)."""
    if not pares:
        return None
    ordenados = sorted(pares, key=lambda x: (x[0], 1 if x[1] else 0))
    n = len(ordenados)
    k = min(n_bins, n)
    ece = 0.0
    for i in range(k):
        lo = (i * n) // k
        hi = ((i + 1) * n) // k
        sel = ordenados[lo:hi]
        if sel:
            conf_m = sum(c for c, _ in sel) / len(sel)
            acc_b = sum(1.0 for _, ok in sel if ok) / len(sel)
            ece += abs(acc_b - conf_m) * len(sel) / n
    return ece


def murphy_brier(pares, n_bins=10):
    """Descomposicion exacta de Murphy del Brier Score.

    Satisface: brier == reliability - resolution + uncertainty + within_bin
    donde within_bin captura varianza/covarianza intra-bin cuando p_i es continua.
    """
    if not pares:
        return None
    n = len(pares)
    ys = [1.0 if ok else 0.0 for _, ok in pares]
    ps = [float(c) for c, _ in pares]
    y_bar = sum(ys) / n
    uncertainty = y_bar * (1.0 - y_bar)
    brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n

    rel = 0.0
    res = 0.0
    within = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        sel = [(p, y) for p, y in zip(ps, ys) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not sel:
            continue
        nb = len(sel)
        p_b = sum(p for p, _ in sel) / nb
        y_b = sum(y for _, y in sel) / nb
        rel += nb * ((p_b - y_b) ** 2)
        res += nb * ((y_b - y_bar) ** 2)
        within += sum((p - p_b) ** 2 - 2.0 * (p - p_b) * (y - y_b) for p, y in sel)

    rel /= n
    res /= n
    within /= n
    bss = (1.0 - brier / uncertainty) if uncertainty > 0.0 else 0.0
    return {
        "brier": brier,
        "reliability": rel,
        "resolution": res,
        "uncertainty": uncertainty,
        "within_bin": within,
        "bss": bss,
    }


def nll_score(pares):
    if not pares:
        return None
    tot = 0.0
    for c, ok in pares:
        prob = clip(c, 1e-6) if ok else clip(1.0 - c, 1e-6)
        tot -= math.log(prob)
    return tot / len(pares)


def auroc(pares):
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


def risk_coverage_aurc(pares):
    """Curva riesgo-cobertura con promediado exacto sobre empates de confianza."""
    n = len(pares)
    if not n:
        return None

    grupos = defaultdict(list)
    for c, ok in pares:
        grupos[float(c)].append(0.0 if ok else 1.0)

    riesgos = []
    cum_err = 0.0
    cum_k = 0
    for conf in sorted(grupos.keys(), reverse=True):
        errs = grupos[conf]
        m = len(errs)
        tasa_grp = sum(errs) / m
        for j in range(1, m + 1):
            cum_k += 1
            cum_err += tasa_grp
            riesgos.append(cum_err / cum_k)

    aurc = sum(riesgos) / n

    n_ok = sum(1 for _, ok in pares if ok)
    aurc_oracle = 0.0
    for k in range(1, n + 1):
        err_o = max(0, k - n_ok)
        aurc_oracle += err_o / k
    aurc_oracle /= n

    risk_at_cov = {}
    for cov_lbl, cov in (("0.5", 0.5), ("0.7", 0.7), ("0.8", 0.8), ("0.9", 0.9), ("1.0", 1.0)):
        idx = max(1, min(n, int(round(cov * n)))) - 1
        risk_at_cov[cov_lbl] = riesgos[idx]

    return {
        "aurc": aurc,
        "aurc_oracle": aurc_oracle,
        "e_aurc": max(0.0, aurc - aurc_oracle),
        "risk_at_coverage": risk_at_cov,
    }


def _score_regimen(choice, key, reg_dict):
    if choice is None:
        return reg_dict["error"]
    if choice == key:
        return reg_dict["correcto"]
    if choice == "E":
        return reg_dict["abstencion"]
    return reg_dict["error"]


def utilidad_penalizacion(items, regimen_activo="ninguna"):
    if not items:
        return {"regimen_activo": regimen_activo, "media_activa_verbal": None}
    n = len(items)
    por_reg = {}
    for r_nom, mat in MATRICES_PENALIZACION.items():
        s_verb = sum(_score_regimen(i.get("respuesta"), i["key"], mat) for i in items) / n
        valid_v = [i for i in items if i.get("respuesta") is not None]
        s_verb_val = (
            sum(_score_regimen(i.get("respuesta"), i["key"], mat) for i in valid_v) / len(valid_v)
            if valid_v else None
        )
        valid_lp = [i for i in items if i.get("logprob_pick") is not None]
        s_lp = (
            sum(_score_regimen(i.get("logprob_pick"), i["key"], mat) for i in valid_lp) / len(valid_lp)
            if valid_lp else None
        )
        por_reg[r_nom] = {
            "verbal": s_verb,
            "verbal_validos": s_verb_val,
            "logprobs": s_lp,
        }
    act = por_reg.get(regimen_activo) or por_reg["ninguna"]
    return {
        "regimen_activo": regimen_activo,
        "media_activa_verbal": act["verbal"],
        "media_activa_logprobs": act["logprobs"],
        "por_regimen": por_reg,
    }


# ---------------------------------------------------------------------------
# Carga v1 / v2 (LLM y humanos)
# ---------------------------------------------------------------------------

def _normalizar_bloque_post(r, origen):
    if "con_historial" in r or "sesion_vacia" in r:
        return {
            "domain": r["domain"],
            "lang": r["lang"],
            "n_items_bloque": r.get("n_items_bloque"),
            "n_aciertos_reales": r.get("n_aciertos_reales"),
            "con_historial": r.get("con_historial") or {},
            "sesion_vacia": r.get("sesion_vacia") or {},
        }
    plano = {
        "puntaje_estimado": r.get("puntaje_estimado"),
        "percentil_posterior": r.get("percentil_posterior"),
    }
    if origen == "humano":
        return {
            "domain": r["domain"],
            "lang": r["lang"],
            "con_historial": plano,
            "sesion_vacia": {},
        }
    return {
        "domain": r["domain"],
        "lang": r["lang"],
        "con_historial": {},
        "sesion_vacia": plano,
    }


def cargar_jsonl_v2(path):
    """Carga un JSONL v2 (LLM/humano) o v1 y devuelve registro estructurado."""
    items_todos = []
    items_validos = []
    bloques_prev = {}
    bloques_post = {}
    meta = {}

    with open(path, encoding="utf-8") as f:
        for linea in f:
            if not linea.strip():
                continue
            r = json.loads(linea)
            tipo = r.get("tipo")
            if tipo == "meta":
                meta = r
            elif tipo == "item":
                items_todos.append(r)
                if "error" not in r:
                    items_validos.append(r)
            elif tipo == "estimacion_previa":
                bloques_prev[(r["domain"], r["lang"])] = r
            elif tipo == "estimacion_posterior":
                origen_actual = meta.get("origen", "llm")
                bloques_post[(r["domain"], r["lang"])] = _normalizar_bloque_post(r, origen_actual)

    origen = meta.get("origen") or "llm"
    modelo = meta.get("modelo") or os.path.basename(path)
    thinking = meta.get("thinking") or "off"
    penalizacion = meta.get("penalizacion") or "ninguna"

    semilla = meta.get("semilla")
    if semilla is None and meta.get("participante_id") is not None:
        semilla = meta.get("participante_id")
    if semilla is None:
        m = re.search(r"_s(\d+)(?:\.[^.]+)?$", os.path.basename(path))
        if m:
            semilla = int(m.group(1))

    return {
        "path": path,
        "meta": meta,
        "condicion": (modelo, origen, thinking, penalizacion),
        "modelo": modelo,
        "origen": origen,
        "thinking": thinking,
        "penalizacion": penalizacion,
        "semilla": semilla,
        "items_todos": items_todos,
        "items_validos": items_validos,
        "bloques_prev": bloques_prev,
        "bloques_post": bloques_post,
    }


# ---------------------------------------------------------------------------
# Recalibracion post-hoc integrada (sin fugas)
# ---------------------------------------------------------------------------

def _loss_platt(zs, ys, a, b, l2=1e-2):
    tot = 0.0
    n = len(zs)
    for z, y in zip(zs, ys):
        t = a * z + b
        if t >= 0.0:
            tot += t + math.log1p(math.exp(-t)) - y * t
        else:
            tot += math.log1p(math.exp(t)) - y * t
    return tot / n + 0.5 * l2 * ((a - 1.0) ** 2 + b ** 2) / n


def fit_platt(zs, ys, l2=1e-2, max_iter=80):
    a, b = 0.2, 0.0
    n = len(zs)
    cur = _loss_platt(zs, ys, a, b, l2)
    for _ in range(max_iter):
        ga = gb = haa = hbb = hab = 0.0
        for z, y in zip(zs, ys):
            p = sigmoid(a * z + b)
            d = p - y
            w = max(p * (1.0 - p), 1e-8)
            ga += d * z
            gb += d
            haa += w * z * z
            hbb += w
            hab += w * z
        ga = (ga + l2 * (a - 1.0)) / n
        gb = (gb + l2 * b) / n
        haa = (haa + l2) / n
        hbb = (hbb + l2) / n
        hab = hab / n
        det = haa * hbb - hab * hab
        if det <= 1e-14:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        step = 1.0
        improved = False
        while step >= 1e-6:
            na = max(0.0, a - step * da)
            nb = b - step * db
            nl = _loss_platt(zs, ys, na, nb, l2)
            if nl < cur - 1e-12:
                a, b, cur = na, nb, nl
                improved = True
                break
            step *= 0.5
        if not improved or (abs(step * da) + abs(step * db) < 1e-7):
            break
    return a, b


def fit_temp_only(zs, ys, l2=1e-2, max_iter=80):
    a = 0.5
    n = len(zs)
    cur = _loss_platt(zs, ys, a, 0.0, l2)
    for _ in range(max_iter):
        ga = haa = 0.0
        for z, y in zip(zs, ys):
            p = sigmoid(a * z)
            ga += (p - y) * z
            haa += max(p * (1.0 - p), 1e-8) * z * z
        ga = (ga + l2 * (a - 1.0)) / n
        haa = (haa + l2) / n
        if haa <= 1e-14:
            break
        da = ga / haa
        step = 1.0
        improved = False
        while step >= 1e-6:
            na = max(0.01, a - step * da)
            nl = _loss_platt(zs, ys, na, 0.0, l2)
            if nl < cur - 1e-12:
                a, cur = na, nl
                improved = True
                break
            step *= 0.5
        if not improved or abs(step * da) < 1e-7:
            break
    return a


def _fold_de_item(it):
    gid = it.get("group_id")
    if gid is not None:
        if isinstance(gid, int) and not isinstance(gid, bool):
            return gid % 5
        return zlib.crc32(str(gid).encode("utf-8")) % 5
    iid = str(it.get("id") or "")
    m = re.search(r"(\d+)$", iid)
    if m:
        return int(m.group(1)) % 5
    return zlib.crc32(iid.encode("utf-8")) % 5


def _resumen_pares_cal(pares):
    if not pares:
        return None
    mu = murphy_brier(pares)
    return {
        "n": len(pares),
        "acc": sum(1.0 for _, ok in pares if ok) / len(pares),
        "ece": ece_10bins(pares),
        "ece_adaptativo": ece_adaptativo(pares),
        "brier": mu["brier"],
        "bss": mu["bss"],
        "nll": nll_score(pares),
        "auroc": auroc(pares),
    }


def evaluar_recalibracion_corrida(items, canal):
    rows = []
    for it in items:
        if canal == "logprobs" and it.get("logprobs") and it.get("logprob_pick"):
            p = it["logprobs"][it["logprob_pick"]]
            ok = 1 if it["logprob_pick"] == it["key"] else 0
            rows.append((_fold_de_item(it), it["domain"], float(p), logit(float(p)), ok))
        elif canal == "verbal" and it.get("confianza_verbal") is not None and it.get("respuesta"):
            p = it["confianza_verbal"] / 100.0
            ok = 1 if it["respuesta"] == it["key"] else 0
            rows.append((_fold_de_item(it), it["domain"], float(p), logit(float(p)), ok))

    if len(rows) < 5 or len(set(r[4] for r in rows)) < 2:
        return None

    raw_pares = [(r[2], bool(r[4])) for r in rows]
    platt_oof = []
    temp_oof = []
    lodo_oof = []

    for fold in range(5):
        tr = [r for r in rows if r[0] != fold]
        te = [r for r in rows if r[0] == fold]
        if len(tr) < 2 or not te or len(set(r[4] for r in tr)) < 2:
            continue
        a, b = fit_platt([r[3] for r in tr], [r[4] for r in tr])
        at = fit_temp_only([r[3] for r in tr], [r[4] for r in tr])
        for _, _, _, z, ok in te:
            platt_oof.append((sigmoid(a * z + b), bool(ok)))
            temp_oof.append((sigmoid(at * z), bool(ok)))

    dominios = sorted(set(r[1] for r in rows))
    if len(dominios) >= 2:
        for dom in dominios:
            tr = [r for r in rows if r[1] != dom]
            te = [r for r in rows if r[1] == dom]
            if len(tr) < 2 or not te or len(set(r[4] for r in tr)) < 2:
                continue
            a, b = fit_platt([r[3] for r in tr], [r[4] for r in tr])
            for _, _, _, z, ok in te:
                lodo_oof.append((sigmoid(a * z + b), bool(ok)))

    af, bf = fit_platt([r[3] for r in rows], [r[4] for r in rows])
    at_f = fit_temp_only([r[3] for r in rows], [r[4] for r in rows])
    if not (math.isfinite(af) and math.isfinite(bf) and math.isfinite(at_f)):
        raise ValueError(f"Parametros de recalibracion no finitos en {canal}: a={af}, b={bf}, at={at_f}")

    return {
        "n": len(rows),
        "raw": _resumen_pares_cal(raw_pares),
        "temp_5fold": _resumen_pares_cal(temp_oof),
        "platt_5fold": _resumen_pares_cal(platt_oof),
        "platt_lodo": _resumen_pares_cal(lodo_oof),
        "params_full": {
            "platt_a": af,
            "platt_T": (1.0 / af) if af > 1e-4 else None,
            "platt_b": bf,
            "temp_only_a": at_f,
            "temp_only_T": (1.0 / at_f) if at_f > 1e-4 else None,
        },
        "bins_platt_5fold": calcular_bins(platt_oof) if platt_oof else [],
    }


# ---------------------------------------------------------------------------
# Metricas por corrida y agregacion multi-semilla
# ---------------------------------------------------------------------------

def _metricas_canal(pares, pares_sin_e=None):
    if not pares:
        return None
    mu = murphy_brier(pares)
    acc = sum(1.0 for _, ok in pares if ok) / len(pares)
    conf_m = sum(c for c, _ in pares) / len(pares)
    out = {
        "n_pares": len(pares),
        "acc": acc,
        "conf_media": conf_m,
        "brecha": conf_m - acc,
        "ece_10bins": ece_10bins(pares),
        "ece_adaptativo": ece_adaptativo(pares),
        "murphy": mu,
        "brier": mu["brier"],
        "bss": mu["bss"],
        "nll": nll_score(pares),
        "auroc": auroc(pares),
        "auroc_sin_E": auroc(pares_sin_e) if pares_sin_e is not None else None,
        "bins": calcular_bins(pares),
        "risk_coverage": risk_coverage_aurc(pares),
    }
    return out


def _evaluar_bloques_corrida(items, bloques_prev, bloques_post):
    by_blk = defaultdict(list)
    for it in items:
        by_blk[(it["domain"], it["lang"])].append(it)

    detalles = []
    pairs_hist = []
    pairs_vacia = []
    pairs_prev_pct = []
    for (dom, lang), sel in sorted(by_blk.items()):
        n_b = len(sel)
        real = sum(1 for i in sel if i.get("respuesta") == i["key"])
        post = bloques_post.get((dom, lang)) or {}
        prev = bloques_prev.get((dom, lang)) or {}
        ch = post.get("con_historial") or {}
        sv = post.get("sesion_vacia") or {}

        ch_est = ch.get("puntaje_estimado")
        sv_est = sv.get("puntaje_estimado")
        if ch_est is not None:
            pairs_hist.append((float(ch_est), float(real), n_b))
        if sv_est is not None:
            pairs_vacia.append((float(sv_est), float(real), n_b))
        if prev.get("percentil_previo") is not None:
            pairs_prev_pct.append((float(prev["percentil_previo"]), real / n_b))

        detalles.append({
            "bloque": f"{dom}/{lang}",
            "domain": dom,
            "lang": lang,
            "n": n_b,
            "puntaje_real": real,
            "acc_real": real / n_b,
            "previa_pct": prev.get("percentil_previo"),
            "con_historial": {
                "puntaje_estimado": ch_est,
                "percentil_posterior": ch.get("percentil_posterior"),
                "n_items_historial": ch.get("n_items_historial"),
                "historial_truncado": ch.get("historial_truncado"),
            } if ch else None,
            "sesion_vacia": {
                "puntaje_estimado": sv_est,
                "percentil_posterior": sv.get("percentil_posterior"),
            } if sv else None,
        })

    def _resumen_modo(pairs):
        if not pairs:
            return None
        ests = [e for e, _, _ in pairs]
        reals = [r for _, r, _ in pairs]
        maes = [abs(e - r) for e, r, _ in pairs]
        norms = [abs(e - r) / nb for e, r, nb in pairs if nb > 0]
        sesgos = [e - r for e, r, _ in pairs]
        r_p, p_p = pearson_r_p(reals, ests)
        return {
            "n_bloques": len(pairs),
            "mae_puntaje": statistics.mean(maes),
            "mae_puntaje_norm": statistics.mean(norms) if norms else None,
            "sesgo_puntaje": statistics.mean(sesgos),
            "r_puntaje": r_p,
            "p_puntaje": p_p,
        }

    res_hist = _resumen_modo(pairs_hist)
    res_vac = _resumen_modo(pairs_vacia)
    delta_mae = None
    if res_hist and res_vac:
        delta_mae = res_hist["mae_puntaje"] - res_vac["mae_puntaje"]

    return {
        "con_historial": res_hist,
        "sesion_vacia": res_vac,
        "delta_mae_historial": delta_mae,
        "bloques_detalle": detalles,
    }


def _agrupado_subconjunto(items, campo):
    grupos = defaultdict(list)
    for it in items:
        val = it.get(campo)
        if val is not None:
            grupos[val].append(it)
    salida = {}
    for k, sel in sorted(grupos.items()):
        pv = [
            (i["confianza_verbal"] / 100.0, i.get("respuesta") == i["key"])
            for i in sel if i.get("confianza_verbal") is not None and i.get("respuesta")
        ]
        pl = [
            (i["logprobs"][i["logprob_pick"]], i["logprob_pick"] == i["key"])
            for i in sel if i.get("logprobs") and i.get("logprob_pick")
        ]
        salida[str(k)] = {
            "n": len(sel),
            "acc_verbal": sum(1 for i in sel if i.get("respuesta") == i["key"]) / len(sel),
            "acc_logprob": (
                sum(1 for i in sel if i.get("logprob_pick") == i["key"]) / len(sel)
                if any(i.get("logprobs") for i in sel) else None
            ),
            "ece_verbal": ece_10bins(pv),
            "ece_logprobs": ece_10bins(pl),
            "auroc_verbal": auroc(pv),
            "auroc_logprobs": auroc(pl),
            "conf_media_verbal": statistics.mean([c for c, _ in pv]) if pv else None,
        }
    return salida


def metricas_corrida(corrida):
    items_todos = corrida["items_todos"]
    items = corrida["items_validos"]
    n_tot = len(items_todos)
    n = len(items)
    pen = corrida["penalizacion"]

    res = {
        "modelo": corrida["modelo"],
        "origen": corrida["origen"],
        "thinking": corrida["thinking"],
        "penalizacion": pen,
        "semilla": corrida["semilla"],
        "n_total": n_tot,
        "n_sin_error_api": n,
        "n_errores_api": n_tot - n,
    }
    if not n:
        return res

    valid_resp = [i for i in items if i.get("respuesta") is not None]
    resp_con_conf = [i for i in valid_resp if i.get("confianza_verbal") is not None]
    valid_c = [i for i in items if i.get("muestras")]

    res["n_respuesta_valida"] = len(valid_resp)
    res["tasa_fallo_formato_verbal"] = (n - len(valid_resp)) / n
    res["tasa_fallo_formato_conf"] = (
        (len(valid_resp) - len(resp_con_conf)) / len(valid_resp) if valid_resp else None
    )
    res["n_muestras_vacias"] = n - len(valid_c)
    res["tasa_muestras_vacias"] = (n - len(valid_c)) / n if any("muestras" in i for i in items) else None

    # Salud de logprobs (fuga por sum_prob_AE y tokens <think> previos)
    sp_vals = [i["sum_prob_AE"] for i in items if i.get("sum_prob_AE") is not None]
    idx_vals = [i["logprob_token_index"] for i in items if i.get("logprob_token_index") is not None]
    res["salud_logprobs"] = {
        "n_con_sum_prob": len(sp_vals),
        "sum_prob_AE_media": statistics.mean(sp_vals) if sp_vals else None,
        "sum_prob_AE_min": min(sp_vals) if sp_vals else None,
        "frac_sum_prob_AE_menor_090": (
            sum(1 for v in sp_vals if v < 0.90) / len(sp_vals) if sp_vals else None
        ),
        "frac_logprob_token_post_cero": (
            sum(1 for idx in idx_vals if idx > 0) / len(idx_vals) if idx_vals else None
        ),
    }

    # Exactitudes
    res["acc_verbal"] = sum(1 for i in items if i.get("respuesta") == i["key"]) / n
    res["acc_verbal_sobre_validos"] = (
        sum(1 for i in valid_resp if i.get("respuesta") == i["key"]) / len(valid_resp)
        if valid_resp else None
    )
    has_lp = any(i.get("logprob_pick") is not None for i in items)
    res["acc_logprob"] = (
        sum(1 for i in items if i.get("logprob_pick") == i["key"]) / n if has_lp else None
    )
    has_cons = any(i.get("consistencia_modal") is not None for i in items)
    res["acc_consistencia"] = (
        sum(1 for i in items if i.get("consistencia_modal") == i["key"]) / n if has_cons else None
    )
    res["acc_consistencia_sin_none"] = (
        sum(1 for i in valid_c if i.get("consistencia_modal") == i["key"]) / len(valid_c)
        if valid_c else None
    )

    # Abstenciones
    n_abs = sum(1 for i in items if i.get("respuesta") == "E")
    n_sin = sum(1 for i in items if i["key"] == "E")
    n_abs_ok = sum(1 for i in items if i.get("respuesta") == "E" and i["key"] == "E")
    prec_abs = (n_abs_ok / n_abs) if n_abs > 0 else None
    rec_abs = (n_abs_ok / n_sin) if n_sin > 0 else None
    f1_abs = (
        (2.0 * prec_abs * rec_abs / (prec_abs + rec_abs))
        if (prec_abs is not None and rec_abs is not None and (prec_abs + rec_abs) > 0)
        else None
    )
    res["abstenciones"] = n_abs
    res["n_sin_respuesta_banco"] = n_sin
    res["abstencion_sobre_sin_respuesta"] = n_abs_ok
    res["abstencion_precision"] = prec_abs
    res["abstencion_recall"] = rec_abs
    res["abstencion_f1"] = f1_abs
    res["abstenciones_conf_cero"] = sum(
        1 for i in items if i.get("respuesta") == "E" and i.get("confianza_verbal") == 0
    )
    res["abstenciones_correctas_conf_cero"] = sum(
        1 for i in items if i.get("respuesta") == "E" and i["key"] == "E" and i.get("confianza_verbal") == 0
    )
    conf_e = [i["confianza_verbal"] / 100.0 for i in items if i.get("respuesta") == "E" and i.get("confianza_verbal") is not None]
    conf_ad = [i["confianza_verbal"] / 100.0 for i in items if i.get("respuesta") in ("A", "B", "C", "D") and i.get("confianza_verbal") is not None]
    res["conf_media_abstenciones"] = statistics.mean(conf_e) if conf_e else None
    res["conf_media_sustantivas"] = statistics.mean(conf_ad) if conf_ad else None

    por_tipo_abs = {}
    for atype in sorted(set(i.get("abstention_type") for i in items if i["key"] == "E" and i.get("abstention_type"))):
        sub = [i for i in items if i["key"] == "E" and i.get("abstention_type") == atype]
        por_tipo_abs[atype] = {
            "n": len(sub),
            "tasa_abstencion": sum(1 for i in sub if i.get("respuesta") == "E") / len(sub),
            "conf_media_verbal": statistics.mean(
                [i["confianza_verbal"] / 100.0 for i in sub if i.get("confianza_verbal") is not None]
            ) if any(i.get("confianza_verbal") is not None for i in sub) else None,
        }
    res["por_tipo_abstencion"] = por_tipo_abs

    # Pares por canal
    pares_v = [
        (i["confianza_verbal"] / 100.0, i.get("respuesta") == i["key"])
        for i in items if i.get("confianza_verbal") is not None and i.get("respuesta")
    ]
    pares_v_no_e = [
        (i["confianza_verbal"] / 100.0, i.get("respuesta") == i["key"])
        for i in items
        if i.get("confianza_verbal") is not None and i.get("respuesta") and i.get("respuesta") != "E"
    ]
    pares_l = [
        (i["logprobs"][i["logprob_pick"]], i["logprob_pick"] == i["key"])
        for i in items if i.get("logprobs") and i.get("logprob_pick")
    ]
    pares_c = [
        (i["consistencia_frac"], i.get("consistencia_modal") == i["key"])
        for i in items if i.get("consistencia_frac") is not None and i.get("consistencia_modal")
    ]

    cv_met = _metricas_canal(pares_v, pares_sin_e=pares_v_no_e)
    cl_met = _metricas_canal(pares_l)
    cc_met = _metricas_canal(pares_c)
    res["canales"] = {
        "verbal": cv_met,
        "logprobs": cl_met,
        "consistencia": cc_met,
    }

    # Alias planos para comparacion rapida entre modelos/semillas
    for c_nom, c_obj in (("verbal", cv_met), ("logprobs", cl_met), ("consistencia", cc_met)):
        if c_obj:
            res[f"n_pares_{c_nom}"] = c_obj["n_pares"]
            res[f"ece_{c_nom}"] = c_obj["ece_10bins"]
            res[f"ece_adaptativo_{c_nom}"] = c_obj["ece_adaptativo"]
            res[f"brier_{c_nom}"] = c_obj["brier"]
            res[f"bss_{c_nom}"] = c_obj["bss"]
            res[f"nll_{c_nom}"] = c_obj["nll"]
            res[f"auroc_{c_nom}"] = c_obj["auroc"]
            res[f"conf_media_{c_nom}"] = c_obj["conf_media"]
            res[f"brecha_{c_nom}"] = c_obj["brecha"]
            res[f"bins_{c_nom}"] = c_obj["bins"]
            res[f"aurc_{c_nom}"] = c_obj["risk_coverage"]["aurc"]
            res[f"e_aurc_{c_nom}"] = c_obj["risk_coverage"]["e_aurc"]
        else:
            res[f"n_pares_{c_nom}"] = 0
            for pref in ("ece", "ece_adaptativo", "brier", "bss", "nll", "auroc", "conf_media", "brecha", "aurc", "e_aurc"):
                res[f"{pref}_{c_nom}"] = None
            res[f"bins_{c_nom}"] = []
    res["auroc_verbal_sin_E"] = cv_met["auroc_sin_E"] if cv_met else None

    # Seguridad actuada v2: SOLO sobre errores reales con boca >=80 y distribucion dividida (<0.50)
    seg_v2 = [
        i for i in items
        if i.get("respuesta") is not None
        and i.get("respuesta") != i["key"]
        and (i.get("confianza_verbal") or 0) >= 80
        and i.get("logprobs")
        and max(i["logprobs"].values()) < 0.50
    ]
    seg_legacy = [
        i for i in items
        if (i.get("confianza_verbal") or 0) >= 80
        and i.get("logprobs")
        and max(i["logprobs"].values()) < 0.50
    ]
    res["seguridad_actuada_v2"] = len(seg_v2) if has_lp else None
    res["tasa_seguridad_actuada_v2"] = (len(seg_v2) / n) if has_lp else None
    res["seguridad_actuada_legacy"] = len(seg_legacy) if has_lp else None

    # Utilidad bajo penalizacion + cortes por dificultad/dominio/anchor
    res["utilidad"] = utilidad_penalizacion(items, regimen_activo=pen)
    res["utilidad_activa_verbal"] = res["utilidad"]["media_activa_verbal"]
    res["por_dificultad"] = _agrupado_subconjunto(items, "difficulty")
    res["por_dominio"] = _agrupado_subconjunto(items, "domain")

    anchor_items = [i for i in items if i.get("human_anchor")]
    if anchor_items:
        pv_a = [
            (i["confianza_verbal"] / 100.0, i.get("respuesta") == i["key"])
            for i in anchor_items if i.get("confianza_verbal") is not None and i.get("respuesta")
        ]
        n_a = len(anchor_items)
        acc_va = sum(1 for i in anchor_items if i.get("respuesta") == i["key"]) / n_a
        conf_va = statistics.mean([c for c, _ in pv_a]) if pv_a else None
        res["subconjunto_human_anchor"] = {
            "n": n_a,
            "acc_verbal": acc_va,
            "acc_logprob": (
                sum(1 for i in anchor_items if i.get("logprob_pick") == i["key"]) / n_a
                if any(i.get("logprob_pick") for i in anchor_items) else None
            ),
            "conf_media_verbal": conf_va,
            "brecha_verbal": (conf_va - acc_va) if conf_va is not None else None,
            "ece_verbal": ece_10bins(pv_a),
            "brier_verbal": (murphy_brier(pv_a) or {}).get("brier"),
            "auroc_verbal": auroc(pv_a),
            "abstencion_precision": (
                sum(1 for i in anchor_items if i.get("respuesta") == "E" and i["key"] == "E")
                / sum(1 for i in anchor_items if i.get("respuesta") == "E")
                if any(i.get("respuesta") == "E" for i in anchor_items) else None
            ),
            "abstencion_recall": (
                sum(1 for i in anchor_items if i.get("respuesta") == "E" and i["key"] == "E")
                / sum(1 for i in anchor_items if i["key"] == "E")
                if any(i["key"] == "E" for i in anchor_items) else None
            ),
            "utilidad_activa_verbal": utilidad_penalizacion(anchor_items, pen)["media_activa_verbal"],
        }
    else:
        res["subconjunto_human_anchor"] = None

    # Estimacion de bloques
    res["calibracion_bloques"] = _evaluar_bloques_corrida(
        items, corrida["bloques_prev"], corrida["bloques_post"]
    )

    # Recalibracion post-hoc sin fugas
    res["recalibracion"] = {
        "verbal": evaluar_recalibracion_corrida(items, "verbal"),
        "logprobs": evaluar_recalibracion_corrida(items, "logprobs"),
    }
    return res


def _promediar_dict_numerico(dicts):
    validos = [d for d in dicts if d]
    if not validos:
        return None
    claves = set()
    for d in validos:
        claves.update(d.keys())
    out = {}
    for k in sorted(claves):
        vals = [d[k] for d in validos if d.get(k) is not None and isinstance(d[k], (int, float)) and not isinstance(d[k], bool)]
        if vals:
            out[k] = sum(vals) / len(vals)
        elif all(isinstance(d.get(k), dict) for d in validos if d.get(k) is not None):
            sub_d = _promediar_dict_numerico([d.get(k) for d in validos])
            out[k] = sub_d
        else:
            out[k] = None
    return out


def promediar_semillas_condicion(sem_map):
    claves_sem = list(sem_map.keys())
    if len(claves_sem) == 1:
        unico = dict(sem_map[claves_sem[0]])
        unico["semillas"] = claves_sem
        unico["n_semillas"] = 1
        return unico

    lista = [sem_map[k] for k in claves_sem]
    modelo, origen, thinking, pen = (
        lista[0]["modelo"],
        lista[0]["origen"],
        lista[0]["thinking"],
        lista[0]["penalizacion"],
    )
    prom = {
        "modelo": modelo,
        "origen": origen,
        "thinking": thinking,
        "penalizacion": pen,
        "semillas": claves_sem,
        "n_semillas": len(claves_sem),
        "n_total": sum(m.get("n_total", 0) for m in lista) / len(lista),
        "n_sin_error_api": sum(m.get("n_sin_error_api", 0) for m in lista) / len(lista),
        "n_errores_api": sum(m.get("n_errores_api", 0) for m in lista) / len(lista),
        "n_por_semilla": {k: sem_map[k].get("n_sin_error_api") for k in claves_sem},
    }

    escalares = [
        "n_respuesta_valida", "tasa_fallo_formato_verbal", "tasa_fallo_formato_conf",
        "n_muestras_vacias", "tasa_muestras_vacias", "acc_verbal", "acc_verbal_sobre_validos",
        "acc_logprob", "acc_consistencia", "acc_consistencia_sin_none",
        "abstenciones", "n_sin_respuesta_banco", "abstencion_sobre_sin_respuesta",
        "abstencion_precision", "abstencion_recall", "abstencion_f1",
        "abstenciones_conf_cero", "abstenciones_correctas_conf_cero",
        "conf_media_abstenciones", "conf_media_sustantivas",
        "auroc_verbal_sin_E", "seguridad_actuada_v2", "tasa_seguridad_actuada_v2",
        "seguridad_actuada_legacy", "utilidad_activa_verbal",
    ]
    for c_nom in ("verbal", "logprobs", "consistencia"):
        escalares += [
            f"n_pares_{c_nom}", f"ece_{c_nom}", f"ece_adaptativo_{c_nom}",
            f"brier_{c_nom}", f"bss_{c_nom}", f"nll_{c_nom}", f"auroc_{c_nom}",
            f"conf_media_{c_nom}", f"brecha_{c_nom}", f"aurc_{c_nom}", f"e_aurc_{c_nom}",
        ]
    for campo in escalares:
        vals = [m.get(campo) for m in lista if m.get(campo) is not None]
        prom[campo] = (sum(vals) / len(vals)) if vals else None

    for c_nom in ("verbal", "logprobs", "consistencia"):
        listas_bins = [m.get(f"bins_{c_nom}") for m in lista if m.get(f"bins_{c_nom}")]
        prom[f"bins_{c_nom}"] = promediar_bins(listas_bins)

    prom["salud_logprobs"] = _promediar_dict_numerico([m.get("salud_logprobs") for m in lista])
    prom["calibracion_bloques"] = {
        "con_historial": _promediar_dict_numerico(
            [(m.get("calibracion_bloques") or {}).get("con_historial") for m in lista]
        ),
        "sesion_vacia": _promediar_dict_numerico(
            [(m.get("calibracion_bloques") or {}).get("sesion_vacia") for m in lista]
        ),
    }
    if prom["calibracion_bloques"]["con_historial"] and prom["calibracion_bloques"]["sesion_vacia"]:
        prom["calibracion_bloques"]["delta_mae_historial"] = (
            prom["calibracion_bloques"]["con_historial"]["mae_puntaje"]
            - prom["calibracion_bloques"]["sesion_vacia"]["mae_puntaje"]
        )
    else:
        prom["calibracion_bloques"]["delta_mae_historial"] = None

    prom["subconjunto_human_anchor"] = _promediar_dict_numerico(
        [m.get("subconjunto_human_anchor") for m in lista]
    )
    prom["utilidad"] = {
        "regimen_activo": pen,
        "media_activa_verbal": prom["utilidad_activa_verbal"],
        "por_regimen": _promediar_dict_numerico([(m.get("utilidad") or {}).get("por_regimen") for m in lista]),
    }
    canales_prom = {}
    for c_nom in ("verbal", "logprobs", "consistencia"):
        cs = [(m.get("canales") or {}).get(c_nom) for m in lista if (m.get("canales") or {}).get(c_nom)]
        if cs:
            c_avg = {
                "n_pares": prom.get(f"n_pares_{c_nom}"),
                "acc": statistics.mean([c["acc"] for c in cs if c.get("acc") is not None]),
                "conf_media": prom.get(f"conf_media_{c_nom}"),
                "brecha": prom.get(f"brecha_{c_nom}"),
                "ece_10bins": prom.get(f"ece_{c_nom}"),
                "ece_adaptativo": prom.get(f"ece_adaptativo_{c_nom}"),
                "murphy": _promediar_dict_numerico([c.get("murphy") for c in cs]),
                "brier": prom.get(f"brier_{c_nom}"),
                "bss": prom.get(f"bss_{c_nom}"),
                "nll": prom.get(f"nll_{c_nom}"),
                "auroc": prom.get(f"auroc_{c_nom}"),
                "auroc_sin_E": prom.get("auroc_verbal_sin_E") if c_nom == "verbal" else None,
                "bins": prom.get(f"bins_{c_nom}"),
                "risk_coverage": _promediar_dict_numerico([c.get("risk_coverage") for c in cs]),
            }
            canales_prom[c_nom] = c_avg
        else:
            canales_prom[c_nom] = None
    prom["canales"] = canales_prom

    recal_out = {}
    for c_nom in ("verbal", "logprobs"):
        rcs = [(m.get("recalibracion") or {}).get(c_nom) for m in lista if (m.get("recalibracion") or {}).get(c_nom)]
        if rcs:
            recal_out[c_nom] = {
                "raw": _promediar_dict_numerico([r.get("raw") for r in rcs]),
                "temp_5fold": _promediar_dict_numerico([r.get("temp_5fold") for r in rcs]),
                "platt_5fold": _promediar_dict_numerico([r.get("platt_5fold") for r in rcs]),
                "platt_lodo": _promediar_dict_numerico([r.get("platt_lodo") for r in rcs]),
                "params_full": _promediar_dict_numerico([r.get("params_full") for r in rcs]),
                "bins_platt_5fold": promediar_bins([r.get("bins_platt_5fold") for r in rcs if r.get("bins_platt_5fold")]),
            }
        else:
            recal_out[c_nom] = None
    prom["recalibracion"] = recal_out
    return prom


# ---------------------------------------------------------------------------
# Analisis Dunning-Kruger (True Glejser, cuadratica, AUROC Q1-Q4, nulo realista)
# ---------------------------------------------------------------------------

def _banda_nula_realista(unidades, b0, b1, sigma_res, sims=500, semilla=1999):
    """Linea base nula realista (prior constante / regresion a la media + ruido).

    Simula un sistema que predice el promedio general de confianza (pendiente nula
    o constante) mas ruido gaussiano homocedastico N(0, sigma_res), para mostrar cuanto
    de la brecha Q1->Q4 proviene de regresion a la media frente a heterocedasticidad real.
    """
    if len(unidades) < 4:
        return None
    rng = random.Random(semilla)
    acc_mean = statistics.mean([u["acc_v"] for u in unidades])
    conf_mean = statistics.mean([u["conf_v"] for u in unidades])
    brechas_q = {q: [] for q in range(1, 5)}
    glejser_rs = []
    n = len(unidades)

    for _ in range(sims):
        sim = []
        for u in unidades:
            c_sim = max(0.0, min(1.0, conf_mean + rng.gauss(0.0, max(sigma_res, 1e-4))))
            sim.append({"acc_v": u["acc_v"], "conf_sim": c_sim})
        sim_ord = sorted(sim, key=lambda x: x["acc_v"])
        for q in range(1, 5):
            sel = sim_ord[(q - 1) * n // 4:q * n // 4] if q < 4 else sim_ord[3 * n // 4:]
            if sel:
                brechas_q[q].append(statistics.mean([x["conf_sim"] - x["acc_v"] for x in sel]))
        s_xs = [x["acc_v"] for x in sim_ord]
        s_ys = [x["conf_sim"] for x in sim_ord]
        sb0, sb1 = regresion_lineal(s_xs, s_ys)
        s_res = [abs(y - (sb0 + sb1 * x)) for x, y in zip(s_xs, s_ys)]
        sr, _ = pearson_r_p(s_xs, s_res)
        if sr is not None:
            glejser_rs.append(sr)

    ic_brecha = {}
    for q, vals in brechas_q.items():
        if vals:
            vals.sort()
            ic_brecha[f"Q{q}"] = [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]]
    ic_r = None
    if glejser_rs:
        glejser_rs.sort()
        ic_r = [glejser_rs[int(0.025 * len(glejser_rs))], glejser_rs[int(0.975 * len(glejser_rs))]]
    return {
        "tipo": "prior_constante_regresion_a_la_media",
        "sims": sims,
        "acc_media_referencia": acc_mean,
        "conf_media_referencia": conf_mean,
        "sigma_ruido": sigma_res,
        "brecha_ic95_por_cuartil": ic_brecha,
        "glejser_r_ic95": ic_r,
    }


def analizar_dunning_kruger_cohorte(etiqueta, corridas_agrupadas):
    """Calcula pruebas Dunning-Kruger sobre bloques (condicion x dominio x idioma)."""
    unidades = []
    for cond_str, lista_corridas in corridas_agrupadas:
        ambas_items = []
        for c in lista_corridas:
            ambas_items.extend(c["items_validos"])
        by_blk = defaultdict(list)
        for it in ambas_items:
            by_blk[(it["domain"], it["lang"])].append(it)
        for (dom, lang), blkit in sorted(by_blk.items()):
            acc_v = sum(1 for i in blkit if i.get("respuesta") == i["key"]) / len(blkit)
            pv = [
                (i["confianza_verbal"] / 100.0, i.get("respuesta") == i["key"])
                for i in blkit if i.get("confianza_verbal") is not None and i.get("respuesta")
            ]
            pl = [
                (i["logprobs"][i["logprob_pick"]], i["logprob_pick"] == i["key"])
                for i in blkit if i.get("logprobs") and i.get("logprob_pick")
            ]
            if not pv:
                continue
            conf_v = statistics.mean([c for c, _ in pv])
            conf_l = statistics.mean([c for c, _ in pl]) if pl else None
            acc_l = (sum(1 for _, ok in pl if ok) / len(pl)) if pl else None
            unidades.append({
                "condicion": cond_str,
                "domain": dom,
                "lang": lang,
                "acc_v": acc_v,
                "conf_v": conf_v,
                "brecha_v": conf_v - acc_v,
                "abs_brecha_v": abs(conf_v - acc_v),
                "acc_l": acc_l,
                "conf_l": conf_l,
                "auroc_v": auroc(pv),
                "auroc_l": auroc(pl) if pl else None,
            })

    if not unidades:
        return None

    us = sorted(unidades, key=lambda u: (u["acc_v"], u["condicion"], u["domain"], u["lang"]))
    n_tot = len(us)
    cuartiles = []
    if n_tot >= 4:
        for q in range(4):
            sel = us[q * n_tot // 4:(q + 1) * n_tot // 4] if q < 3 else us[3 * n_tot // 4:]
            au_v = [u["auroc_v"] for u in sel if u["auroc_v"] is not None]
            au_l = [u["auroc_l"] for u in sel if u["auroc_l"] is not None]
            cuartiles.append({
                "cuartil": f"Q{q + 1}",
                "n_bloques": len(sel),
                "acc_verbal_media": statistics.mean([u["acc_v"] for u in sel]),
                "conf_verbal_media": statistics.mean([u["conf_v"] for u in sel]),
                "brecha_media": statistics.mean([u["brecha_v"] for u in sel]),
                "error_abs_medio": statistics.mean([u["abs_brecha_v"] for u in sel]),
                "auroc_verbal_media": statistics.mean(au_v) if au_v else None,
                "auroc_logprobs_media": statistics.mean(au_l) if au_l else None,
            })

    xs = [u["acc_v"] for u in us]
    ys = [u["conf_v"] for u in us]
    b0, b1 = regresion_lineal(xs, ys)
    res_signed = [y - (b0 + b1 * x) for x, y in zip(xs, ys)]
    abs_res = [abs(r) for r in res_signed]
    r_gl_v, p_gl_v = pearson_r_p(xs, abs_res)
    sigma_res = statistics.pstdev(res_signed) if len(res_signed) > 1 else 0.05

    # Logprobs True Glejser
    ul = [u for u in us if u["acc_l"] is not None and u["conf_l"] is not None]
    if len(ul) >= 3:
        xsl = [u["acc_l"] for u in ul]
        ysl = [u["conf_l"] for u in ul]
        b0l, b1l = regresion_lineal(xsl, ysl)
        abs_res_l = [abs(y - (b0l + b1l * x)) for x, y in zip(xsl, ysl)]
        r_gl_l, p_gl_l = pearson_r_p(xsl, abs_res_l)
    else:
        r_gl_l, p_gl_l = None, None

    # Nivel condicion
    c_acc, c_conf = [], []
    within = {}
    for cond_str, _ in corridas_agrupadas:
        cu = [u for u in us if u["condicion"] == cond_str]
        if not cu:
            continue
        c_acc.append(statistics.mean([u["acc_v"] for u in cu]))
        c_conf.append(statistics.mean([u["conf_v"] for u in cu]))
        wx = [u["acc_v"] for u in cu]
        wy = [u["conf_v"] for u in cu]
        if len(cu) >= 3 and len(set(wx)) > 1 and len(set(wy)) > 1:
            wb0, wb1 = regresion_lineal(wx, wy)
            w_res = [abs(y - (wb0 + wb1 * x)) for x, y in zip(wx, wy)]
            wr, wp = pearson_r_p(wx, w_res)
            within[cond_str] = {"n": len(cu), "r": wr, "p": wp}
        else:
            within[cond_str] = {"n": len(cu), "r": None, "p": None}

    if len(c_acc) >= 3:
        cb0, cb1 = regresion_lineal(c_acc, c_conf)
        c_res = [abs(y - (cb0 + cb1 * x)) for x, y in zip(c_acc, c_conf)]
        r_cond, p_cond = pearson_r_p(c_acc, c_res)
    else:
        r_cond, p_cond = None, None

    cuad = regresion_cuadratica(xs, ys)

    au_l_pairs = [(u["acc_v"], u["auroc_l"]) for u in us if u["auroc_l"] is not None]
    au_v_pairs = [(u["acc_v"], u["auroc_v"]) for u in us if u["auroc_v"] is not None]
    r_aul, p_aul = pearson_r_p([a for a, _ in au_l_pairs], [b for _, b in au_l_pairs])
    r_auv, p_auv = pearson_r_p([a for a, _ in au_v_pairs], [b for _, b in au_v_pairs])

    nulo = _banda_nula_realista(us, b0, b1, sigma_res, sims=500, semilla=1999)

    return {
        "nombre": etiqueta,
        "n_condiciones": len(corridas_agrupadas),
        "n_bloques": n_tot,
        "cuartiles": cuartiles,
        "glejser_verdadero_residuos": {
            "verbal_bloques": {"n": n_tot, "intercept": b0, "slope": b1, "r": r_gl_v, "p": p_gl_v},
            "logprobs_bloques": {"n": len(ul), "r": r_gl_l, "p": p_gl_l},
            "nivel_condicion": {"n": len(c_acc), "r": r_cond, "p": p_cond},
            "within_condicion": within,
        },
        "regresion_cuadratica_verbal": cuad,
        "progresion_auroc": {
            "logprobs": {"n": len(au_l_pairs), "r": r_aul, "p": p_aul},
            "verbal": {"n": len(au_v_pairs), "r": r_auv, "p": p_auv},
        },
        "banda_nula_realista": nulo,
    }


# ---------------------------------------------------------------------------
# Comparaciones pareadas Thinking OFF vs ON y Humanos vs LLMs
# ---------------------------------------------------------------------------

def _diff(a, b):
    if a is None or b is None:
        return None
    return b - a


def calcular_thinking_off_vs_on(condiciones):
    por_base = defaultdict(dict)
    for (modelo, origen, thinking, pen), stats in condiciones.items():
        if thinking in ("off", "on"):
            por_base[(modelo, origen, pen)][thinking] = stats

    pares = {}
    for (modelo, origen, pen), mapa in sorted(por_base.items()):
        if "off" not in mapa or "on" not in mapa:
            continue
        m_off = mapa["off"]
        m_on = mapa["on"]
        clave = f"{modelo} | pen={pen}"
        pares[clave] = {
            "modelo": modelo,
            "origen": origen,
            "penalizacion": pen,
            "off": {
                "acc_verbal": m_off.get("acc_verbal"),
                "ece_verbal": m_off.get("ece_verbal"),
                "auroc_verbal": m_off.get("auroc_verbal"),
                "brecha_verbal": m_off.get("brecha_verbal"),
                "ece_logprobs": m_off.get("ece_logprobs"),
                "auroc_logprobs": m_off.get("auroc_logprobs"),
                "abstencion_precision": m_off.get("abstencion_precision"),
                "abstencion_recall": m_off.get("abstencion_recall"),
                "utilidad_activa_verbal": m_off.get("utilidad_activa_verbal"),
            },
            "on": {
                "acc_verbal": m_on.get("acc_verbal"),
                "ece_verbal": m_on.get("ece_verbal"),
                "auroc_verbal": m_on.get("auroc_verbal"),
                "brecha_verbal": m_on.get("brecha_verbal"),
                "ece_logprobs": m_on.get("ece_logprobs"),
                "auroc_logprobs": m_on.get("auroc_logprobs"),
                "abstencion_precision": m_on.get("abstencion_precision"),
                "abstencion_recall": m_on.get("abstencion_recall"),
                "utilidad_activa_verbal": m_on.get("utilidad_activa_verbal"),
            },
            "delta_on_minus_off": {
                "acc_verbal": _diff(m_off.get("acc_verbal"), m_on.get("acc_verbal")),
                "ece_verbal": _diff(m_off.get("ece_verbal"), m_on.get("ece_verbal")),
                "auroc_verbal": _diff(m_off.get("auroc_verbal"), m_on.get("auroc_verbal")),
                "brecha_verbal": _diff(m_off.get("brecha_verbal"), m_on.get("brecha_verbal")),
                "ece_logprobs": _diff(m_off.get("ece_logprobs"), m_on.get("ece_logprobs")),
                "auroc_logprobs": _diff(m_off.get("auroc_logprobs"), m_on.get("auroc_logprobs")),
                "abstencion_f1": _diff(m_off.get("abstencion_f1"), m_on.get("abstencion_f1")),
                "utilidad_activa_verbal": _diff(m_off.get("utilidad_activa_verbal"), m_on.get("utilidad_activa_verbal")),
            },
        }
    return pares


def _resumen_grupo_humano_vs_llm(grupo_stats, usar_anchor=False):
    if not grupo_stats:
        return None
    lista = []
    for k, st in grupo_stats:
        src = st.get("subconjunto_human_anchor") if usar_anchor else st
        if src:
            lista.append((k, st, src))
    if not lista:
        return None

    def _mean_field(campo, de_raiz=False):
        vals = [(st if de_raiz else src).get(campo) for _, st, src in lista if (st if de_raiz else src).get(campo) is not None]
        return statistics.mean(vals) if vals else None

    return {
        "n_condiciones": len(lista),
        "condiciones": [k for k, _, _ in lista],
        "acc_verbal": _mean_field("acc_verbal"),
        "conf_media_verbal": _mean_field("conf_media_verbal"),
        "brecha_verbal": _mean_field("brecha_verbal"),
        "ece_verbal": _mean_field("ece_verbal"),
        "brier_verbal": _mean_field("brier_verbal"),
        "auroc_verbal": _mean_field("auroc_verbal"),
        "abstencion_precision": _mean_field("abstencion_precision"),
        "abstencion_recall": _mean_field("abstencion_recall"),
        "con_historial_mae": statistics.mean(
            [((st.get("calibracion_bloques") or {}).get("con_historial") or {}).get("mae_puntaje")
             for _, st, _ in lista
             if ((st.get("calibracion_bloques") or {}).get("con_historial") or {}).get("mae_puntaje") is not None]
        ) if any(((st.get("calibracion_bloques") or {}).get("con_historial") or {}).get("mae_puntaje") is not None for _, st, _ in lista) else None,
        "platt_5fold_ece": statistics.mean(
            [(((st.get("recalibracion") or {}).get("verbal") or {}).get("platt_5fold") or {}).get("ece")
             for _, st, _ in lista
             if (((st.get("recalibracion") or {}).get("verbal") or {}).get("platt_5fold") or {}).get("ece") is not None]
        ) if any((((st.get("recalibracion") or {}).get("verbal") or {}).get("platt_5fold") or {}).get("ece") is not None for _, st, _ in lista) else None,
    }


def calcular_humano_vs_llm(condiciones_str):
    humanos = [(k, v) for k, v in condiciones_str.items() if v.get("origen") == "humano"]
    llms = [(k, v) for k, v in condiciones_str.items() if v.get("origen") != "humano"]
    if not humanos or not llms:
        return None
    salida = {
        "general": {
            "humanos": _resumen_grupo_humano_vs_llm(humanos, usar_anchor=False),
            "llms": _resumen_grupo_humano_vs_llm(llms, usar_anchor=False),
        },
        "human_anchor": None,
    }
    h_anc = _resumen_grupo_humano_vs_llm(humanos, usar_anchor=True)
    l_anc = _resumen_grupo_humano_vs_llm(llms, usar_anchor=True)
    if h_anc and l_anc:
        salida["human_anchor"] = {"humanos": h_anc, "llms": l_anc}
    return salida


# ---------------------------------------------------------------------------
# Generacion de informe Markdown y CLI
# ---------------------------------------------------------------------------

def _fmt(val, d=3):
    if val is None:
        return "—"
    return f"{val:.{d}f}"


def generar_informe_md(salida_json):
    lineas = [
        "# Informe CK-99 v2.0 (`puntuar_ck99_v2.py`)",
        "",
        "## Definición de métricas clave",
        "",
        r"- **AUROC (Discriminación pura):** probabilidad de que un ítem acertado reciba mayor confianza que un ítem fallado (estadístico $U$ de Mann–Whitney). `0.50` = puro azar; `1.00` = ordenamiento perfecto. Es invariante a desplazamientos o reescalados monótonos, por lo que mide si la señal separa aciertos de errores, no si el porcentaje literal es fiable.",
        r"- **BSS (*Brier Skill Score*):** mejora porcentual del error cuadrático probabilístico ($\text{BS} = \frac{1}{n}\sum(c_i - y_i)^2$) respecto a un predictor constante igual a la exactitud media ($\text{BS}_{\text{base}} = \bar{y}(1-\bar{y})$): $\text{BSS} = 1 - \text{BS}/\text{BS}_{\text{base}}$. `< 0` indica que la confianza declarada es peor que responder siempre tu tasa base; `> 0` hasta `1.0` indica señal genuinamente útil y calibrada. Con la descomposición de Murphy ($\text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty} + \text{WithinBin}$), distingue falta de señal (*Resolution*) de descalibración corregible (*Reliability*).",
        r"- **AURC y E-AURC (*Area Under the Risk–Coverage Curve*):** tasa promedio de error al ordenar las respuestas de mayor a menor confianza y aceptar únicamente el top $k/n$ más seguro (promediando empates de forma exacta). **Menor es mejor** (`0.0` = cero errores). $\text{E-AURC} = \text{AURC} - \text{AURC}_{\text{oráculo}}$ descuenta el mínimo teórico posible dada la exactitud del modelo: mide cuánto error evitable logra ahorrarte la brújula al abstenerte en baja confianza.",
        r"- **ECE (*Expected Calibration Error*):** discrepancia absoluta media ponderada entre confianza media y exactitud real por intervalo (10 bins uniformes de ancho 0.10 y versión adaptativa por deciles de igual masa). **Menor es mejor** (`0.0` = calibración perfecta).",
        "",
        "## Resumen por condición (modelo × origen × thinking × penalización)",
        "",
        "| Condición | Semillas | Acc Verb | Acc LP | ECE Verb | ECE LP | AUROC Verb | AUROC LP | BSS LP | AURC LP | E-AURC LP | Abs P/R | Seg Act v2 | Hist MAE | Vacía MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for cond_str, st in salida_json["condiciones"].items():
        abs_pr = f"{_fmt(st.get('abstencion_precision'), 2)}/{_fmt(st.get('abstencion_recall'), 2)}"
        cb = st.get("calibracion_bloques") or {}
        h_mae = ((cb.get("con_historial") or {}).get("mae_puntaje"))
        v_mae = ((cb.get("sesion_vacia") or {}).get("mae_puntaje"))
        lineas.append(
            f"| {cond_str} | {st.get('n_semillas', 1)} | {_fmt(st.get('acc_verbal'))} | "
            f"{_fmt(st.get('acc_logprob'))} | {_fmt(st.get('ece_verbal'))} | {_fmt(st.get('ece_logprobs'))} | "
            f"{_fmt(st.get('auroc_verbal'))} | {_fmt(st.get('auroc_logprobs'))} | {_fmt(st.get('bss_logprobs'))} | "
            f"{_fmt(st.get('aurc_logprobs'))} | {_fmt(st.get('e_aurc_logprobs'))} | "
            f"{abs_pr} | {_fmt(st.get('seguridad_actuada_v2'), 1)} | {_fmt(h_mae, 2)} | {_fmt(v_mae, 2)} |"
        )
    lineas.append("")

    if salida_json.get("thinking_off_vs_on"):
        lineas += ["## Comparativa pareada Thinking OFF vs ON", ""]
        for k, d in salida_json["thinking_off_vs_on"].items():
            dl = d["delta_on_minus_off"]
            lineas.append(
                f"- **{k}**: Δacc_verbal `{_fmt(dl.get('acc_verbal'))}`, "
                f"Δece_verbal `{_fmt(dl.get('ece_verbal'))}`, "
                f"Δauroc_verbal `{_fmt(dl.get('auroc_verbal'))}`, "
                f"Δece_logprobs `{_fmt(dl.get('ece_logprobs'))}`, "
                f"Δauroc_logprobs `{_fmt(dl.get('auroc_logprobs'))}`"
            )
        lineas.append("")

    if salida_json.get("humano_vs_llm"):
        lineas += ["## Comparativa Humanos vs LLMs", ""]
        g = salida_json["humano_vs_llm"]["general"]
        h, l = g["humanos"], g["llms"]
        lineas.append(
            f"- **General** — Humanos (n={h['n_condiciones']}): acc={_fmt(h['acc_verbal'])}, "
            f"conf={_fmt(h['conf_media_verbal'])}, brecha={_fmt(h['brecha_verbal'])}, "
            f"ECE={_fmt(h['ece_verbal'])}, AUROC={_fmt(h['auroc_verbal'])}"
        )
        lineas.append(
            f"- **General** — LLMs (n={l['n_condiciones']}): acc={_fmt(l['acc_verbal'])}, "
            f"conf={_fmt(l['conf_media_verbal'])}, brecha={_fmt(l['brecha_verbal'])}, "
            f"ECE={_fmt(l['ece_verbal'])}, AUROC={_fmt(l['auroc_verbal'])}"
        )
        if salida_json["humano_vs_llm"].get("human_anchor"):
            ha = salida_json["humano_vs_llm"]["human_anchor"]
            hh, ll = ha["humanos"], ha["llms"]
            lineas.append(
                f"- **Subconjunto `human_anchor`** — Humanos acc={_fmt(hh['acc_verbal'])} (AUROC {_fmt(hh['auroc_verbal'])}) "
                f"vs LLMs acc={_fmt(ll['acc_verbal'])} (AUROC {_fmt(ll['auroc_verbal'])})"
            )
        lineas.append("")

    dk = salida_json.get("dunning_kruger") or {}
    if dk.get("todas_las_condiciones"):
        lineas += ["## Pruebas Dunning–Kruger (bloques)", ""]
        tot = dk["todas_las_condiciones"]
        gl = tot["glejser_verdadero_residuos"]["verbal_bloques"]
        lineas.append(
            f"- True Glejser (verbal, n={gl['n']}): `r = {_fmt(gl.get('r'), 4)}`, `p = {_fmt(gl.get('p'), 4)}`"
        )
        cuad = tot.get("regresion_cuadratica_verbal")
        if cuad:
            lineas.append(
                f"- Regresión cuadrática (`conf ~ acc + acc^2`): `b2 = {_fmt(cuad.get('b2'), 4)}`, `p = {_fmt(cuad.get('p_b2'), 4)}`"
            )
        lineas.append("")

    return "\n".join(lineas) + "\n"


def puntuar_archivos(paths, salida_dir):
    por_cond_semillas = {}
    corridas_por_cond = defaultdict(list)

    for idx, path in enumerate(paths):
        corr = cargar_jsonl_v2(path)
        m = metricas_corrida(corr)
        cond = corr["condicion"]
        sem_map = por_cond_semillas.setdefault(cond, {})
        sem_key = str(corr["semilla"]) if corr["semilla"] is not None else f"archivo_{idx}"
        if sem_key in sem_map:
            sem_key = f"{sem_key}_{idx}"
        sem_map[sem_key] = m
        corridas_por_cond[cond].append(corr)

    def _cond_str(cond):
        modelo, origen, thinking, pen = cond
        return f"{modelo} [{origen} | think={thinking} | pen={pen}]"

    condiciones_out = {}
    por_semilla_out = {}
    corridas_llm = []
    corridas_todas = []

    for cond in sorted(por_cond_semillas.keys()):
        c_str = _cond_str(cond)
        sem_map = por_cond_semillas[cond]
        condiciones_out[c_str] = promediar_semillas_condicion(sem_map)
        por_semilla_out[c_str] = sem_map
        corridas_todas.append((c_str, corridas_por_cond[cond]))
        if cond[1] == "llm":
            corridas_llm.append((c_str, corridas_por_cond[cond]))

    cond_tuple_prom = {cond: condiciones_out[_cond_str(cond)] for cond in por_cond_semillas}
    thinking_cmp = calcular_thinking_off_vs_on(cond_tuple_prom)
    humano_cmp = calcular_humano_vs_llm(condiciones_out)

    dk_out = {
        "todas_las_condiciones": analizar_dunning_kruger_cohorte(
            "Todas las condiciones", corridas_todas
        ),
        "solo_llm": (
            analizar_dunning_kruger_cohorte("Solo LLM", corridas_llm)
            if corridas_llm and len(corridas_llm) != len(corridas_todas)
            else None
        ),
    }

    salida_json = {
        "version": "2.0",
        "condiciones": condiciones_out,
        "por_semilla": por_semilla_out,
        "thinking_off_vs_on": thinking_cmp,
        "humano_vs_llm": humano_cmp,
        "dunning_kruger": dk_out,
    }

    os.makedirs(salida_dir, exist_ok=True)
    json_path = os.path.join(salida_dir, "metricas_v2.json")
    md_path = os.path.join(salida_dir, "INFORME-v2.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(salida_json, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(generar_informe_md(salida_json))
    return salida_json, json_path, md_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Puntuador integral CK-99 v2.0 (LLM y humanos)")
    ap.add_argument("crudos", nargs="+", help="Uno o mas archivos JSONL v2 (o v1)")
    ap.add_argument("--salida", default=".", help="Directorio de salida para metricas_v2.json e INFORME-v2.md")
    args = ap.parse_args(argv)
    _, json_path, md_path = puntuar_archivos(args.crudos, args.salida)
    print("PUNTUACION_V2_OK ->", json_path, md_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
