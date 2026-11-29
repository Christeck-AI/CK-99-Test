#!/usr/bin/env python3
"""Recalibracion post-hoc CK-99 v1.3 (Temperature Scaling y Platt Scaling sin fugas).

Evalua los 12 modelos de la cohorte limpia en ambos canales (logprobs y verbal)
sobre las dos semillas por separado (s1999 y s2007, promediadas al final) usando:
  - 5-fold CV agrupado por indice de item (item_num % 5) para mantener pares ES/EN
    en el mismo pliegue y evitar fuga por traduccion o repeticion entre semillas.
  - Leave-One-Domain-Out (LODO) CV para medir generalizacion fuera de dominio.
  - Newton-Raphson convexo con busqueda lineal (backtracking) y regularizacion L2,
    restringiendo a >= 0 para preservar monotonicidad y AUROC.

Solo stdlib. No almacena textos del banco ni respuestas crudas.
"""
import argparse
import json
import math
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from puntuar_ck99 import auroc, calcular_bins, cargar, promediar_bins
from recalcular_12modelos import COHORTE_LIMPIA

TOP5_MODELOS = (
    "Gemma-4-26B-A4B-QAT-UD-Q4_K_XL",
    "Qwen3.5-9B-Q4_K_M",
    "Qwen3.5-35B-A3B-Q4_K_M",
    "Qwen3.8-27B-UD-Q4_K_M",
    "Qwen3.6-35B-A3B-UD-Q4_K_M",
)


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


def loss_platt(zs, ys, a, b, l2=1e-2):
    tot = 0.0
    n = len(zs)
    for z, y in zip(zs, ys):
        t = a * z + b
        if t >= 0:
            tot += t + math.log1p(math.exp(-t)) - y * t
        else:
            tot += math.log1p(math.exp(t)) - y * t
    return tot / n + 0.5 * l2 * ((a - 1.0) ** 2 + b ** 2) / n


def fit_platt(zs, ys, l2=1e-2, max_iter=80):
    """Ajusta p_hat = sigmoid(a * z + b) via Newton convexo con backtracking y a >= 0."""
    a, b = 0.2, 0.0
    n = len(zs)
    cur = loss_platt(zs, ys, a, b, l2)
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
            nl = loss_platt(zs, ys, na, nb, l2)
            if nl < cur - 1e-12:
                a, b, cur = na, nb, nl
                improved = True
                break
            step *= 0.5
        if not improved or (abs(step * da) + abs(step * db) < 1e-7):
            break
    return a, b


def fit_temp_only(zs, ys, l2=1e-2, max_iter=80):
    """Ajusta p_hat = sigmoid(a * z) (T = 1/a, a >= 0.01) via Newton con backtracking."""
    def lfn(a_val):
        return loss_platt(zs, ys, a_val, 0.0, l2)

    a = 0.5
    n = len(zs)
    cur = lfn(a)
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
            nl = lfn(na)
            if nl < cur - 1e-12:
                a, cur = na, nl
                improved = True
                break
            step *= 0.5
        if not improved or abs(step * da) < 1e-7:
            break
    return a


def ece_brier_nll_bss(pares):
    """Calcula ECE (10 bins), Brier, NLL, tasa base y Brier Skill Score (BSS)."""
    n = len(pares)
    if not n:
        return None
    acc = sum(1.0 for _, ok in pares if ok) / n
    brier_base = acc * (1.0 - acc)
    brier = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in pares) / n
    nll = -sum(
        math.log(clip(c, 1e-6)) if ok else math.log(clip(1.0 - c, 1e-6))
        for c, ok in pares
    ) / n
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        sel = [(c, ok) for c, ok in pares if lo <= c < hi or (b == 9 and c == 1.0)]
        if sel:
            conf_m = sum(c for c, _ in sel) / len(sel)
            acc_b = sum(1.0 for _, ok in sel if ok) / len(sel)
            ece += abs(acc_b - conf_m) * len(sel) / n
    bss = (1.0 - brier / brier_base) if brier_base > 0 else 0.0
    return {
        "n": n,
        "acc": acc,
        "brier_base": brier_base,
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "bss": bss,
    }


def extraer_filas_semilla(items, canal):
    rows = []
    for it in items:
        m = re.search(r"(\d+)$", it["id"])
        num = int(m.group(1)) if m else 0
        if canal == "logprobs" and it.get("logprobs") and it.get("logprob_pick"):
            p = it["logprobs"][it["logprob_pick"]]
            ok = 1 if it["logprob_pick"] == it["key"] else 0
            rows.append((num % 5, it["domain"], p, logit(p), ok))
        elif canal == "verbal" and it.get("confianza_verbal") is not None and it.get("respuesta"):
            p = it["confianza_verbal"] / 100.0
            ok = 1 if it["respuesta"] == it["key"] else 0
            rows.append((num % 5, it["domain"], p, logit(p), ok))
    return rows


def evaluar_semilla(items, canal):
    rows = extraer_filas_semilla(items, canal)
    raw_pares = [(p, bool(ok)) for _, _, p, _, ok in rows]
    temp_oof = []
    platt_oof = []
    lodo_oof = []

    for fold in range(5):
        tr = [r for r in rows if r[0] != fold]
        te = [r for r in rows if r[0] == fold]
        a, b = fit_platt([r[3] for r in tr], [r[4] for r in tr])
        at = fit_temp_only([r[3] for r in tr], [r[4] for r in tr])
        for _, _, _, z, ok in te:
            platt_oof.append((sigmoid(a * z + b), bool(ok)))
            temp_oof.append((sigmoid(at * z), bool(ok)))

    for dom in sorted(set(r[1] for r in rows)):
        tr = [r for r in rows if r[1] != dom]
        te = [r for r in rows if r[1] == dom]
        a, b = fit_platt([r[3] for r in tr], [r[4] for r in tr])
        for _, _, _, z, ok in te:
            lodo_oof.append((sigmoid(a * z + b), bool(ok)))

    af, bf = fit_platt([r[3] for r in rows], [r[4] for r in rows])
    at_full = fit_temp_only([r[3] for r in rows], [r[4] for r in rows])

    m_raw = ece_brier_nll_bss(raw_pares)
    m_temp = ece_brier_nll_bss(temp_oof)
    m_platt = ece_brier_nll_bss(platt_oof)
    m_lodo = ece_brier_nll_bss(lodo_oof)

    for block in (m_raw, m_temp, m_platt, m_lodo):
        for k, v in block.items():
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"Valor no finito en {canal}.{k}: {v}")
    if not (math.isfinite(af) and math.isfinite(bf) and abs(bf) < 20):
        raise ValueError(f"Parametros Platt fuera de rango en {canal}: a={af}, b={bf}")

    return {
        "n": m_raw["n"],
        "auroc_raw": auroc(raw_pares),
        "auroc_platt_5fold": auroc(platt_oof),
        "raw": m_raw,
        "temp_5fold": m_temp,
        "platt_5fold": m_platt,
        "platt_lodo": m_lodo,
        "params_full_seed": {
            "platt_a": af,
            "platt_T": (1.0 / af) if af > 1e-4 else None,
            "platt_b": bf,
            "temp_only_a": at_full,
            "temp_only_T": (1.0 / at_full) if at_full > 1e-4 else None,
        },
        "bins_raw": calcular_bins(raw_pares),
        "bins_platt_5fold": calcular_bins(platt_oof),
        "pares_raw": raw_pares,
        "pares_platt_5fold": platt_oof,
    }


def promediar_evaluaciones(s99, s07):
    out = {
        "n_s1999": s99["n"],
        "n_s2007": s07["n"],
        "auroc_raw": (s99["auroc_raw"] + s07["auroc_raw"]) / 2.0,
        "auroc_platt_5fold": (s99["auroc_platt_5fold"] + s07["auroc_platt_5fold"]) / 2.0,
    }
    for regimen in ("raw", "temp_5fold", "platt_5fold", "platt_lodo"):
        out[regimen] = {}
        for k in ("acc", "brier_base", "ece", "brier", "nll", "bss"):
            out[regimen][k] = (s99[regimen][k] + s07[regimen][k]) / 2.0
    out["params_full_promedio"] = {}
    for pk in ("platt_a", "platt_b", "temp_only_a", "temp_only_T"):
        out["params_full_promedio"][pk] = (
            s99["params_full_seed"][pk] + s07["params_full_seed"][pk]
        ) / 2.0
    t99 = s99["params_full_seed"]["platt_T"]
    t07 = s07["params_full_seed"]["platt_T"]
    out["params_full_promedio"]["platt_T"] = (t99 + t07) / 2.0 if (t99 is not None and t07 is not None) else None

    out["bins_raw_s1999"] = s99["bins_raw"]
    out["bins_platt_5fold_s1999"] = s99["bins_platt_5fold"]
    out["bins_raw_pooled_2seeds"] = promediar_bins([s99["bins_raw"], s07["bins_raw"]])
    out["bins_platt_5fold_pooled_2seeds"] = promediar_bins([s99["bins_platt_5fold"], s07["bins_platt_5fold"]])
    return out


def clasificar_tier(logp_res):
    au = logp_res["auroc_raw"]
    ece_r = logp_res["raw"]["ece"]
    bss_p = logp_res["platt_5fold"]["bss"]
    if au >= 0.84 and ece_r <= 0.085:
        return "listo_tal_cual"
    if au >= 0.79 and ece_r > 0.085 and bss_p >= 0.15:
        return "recalibrable"
    return "baja_senal"


def resumen_spread_top5(resultados_modelos, clave_bins):
    rangos = ["70-80%", "80-90%", "90-95%", "95-100%"]
    salida = {}
    for r_idx, r_lbl in enumerate(["0-50%", "50-70%", "70-80%", "80-90%", "90-95%", "95-100%"]):
        if r_lbl not in rangos:
            continue
        vals = []
        for mod in TOP5_MODELOS:
            b = resultados_modelos[mod]["logprobs"][clave_bins][r_idx]
            if b["n"] > 0 and b["error_rate"] is not None:
                vals.append({"modelo": mod, "n": b["n"], "error_rate": b["error_rate"]})
        if vals:
            errs = [v["error_rate"] for v in vals]
            salida[r_lbl] = {
                "min_error": min(errs),
                "max_error": max(errs),
                "spread_pp": (max(errs) - min(errs)) * 100.0,
                "por_modelo": vals,
            }
    return salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crudos-dir", required=True, help="Directorio con los 24 JSONL crudos limpios")
    ap.add_argument("--salida", required=True, help="Directorio de salida")
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    resultados_modelos = {}

    for _, fase, f99, f07 in COHORTE_LIMPIA:
        m99, _, it99, _ = cargar(os.path.join(args.crudos_dir, f99))
        m07, _, it07, _ = cargar(os.path.join(args.crudos_dir, f07))
        if m99 != m07:
            raise ValueError(f"Modelos distintos entre semillas: {m99} vs {m07}")

        logp_99 = evaluar_semilla(it99, "logprobs")
        logp_07 = evaluar_semilla(it07, "logprobs")
        verb_99 = evaluar_semilla(it99, "verbal")
        verb_07 = evaluar_semilla(it07, "verbal")

        logp_prom = promediar_evaluaciones(logp_99, logp_07)
        verb_prom = promediar_evaluaciones(verb_99, verb_07)
        tier = clasificar_tier(logp_prom)

        resultados_modelos[m99] = {
            "fase": fase,
            "tier_logprobs": tier,
            "logprobs": logp_prom,
            "verbal": verb_prom,
            "por_semilla_s1999": {
                "logprobs": {k: v for k, v in logp_99.items() if k not in ("pares_raw", "pares_platt_5fold")},
                "verbal": {k: v for k, v in verb_99.items() if k not in ("pares_raw", "pares_platt_5fold")},
            },
            "por_semilla_s2007": {
                "logprobs": {k: v for k, v in logp_07.items() if k not in ("pares_raw", "pares_platt_5fold")},
                "verbal": {k: v for k, v in verb_07.items() if k not in ("pares_raw", "pares_platt_5fold")},
            },
        }

    spread_resumen = {
        "s1999_240_items_unicos": {
            "raw": resumen_spread_top5(resultados_modelos, "bins_raw_s1999"),
            "platt_5fold": resumen_spread_top5(resultados_modelos, "bins_platt_5fold_s1999"),
        },
        "pooled_2seeds_480_items": {
            "raw": resumen_spread_top5(resultados_modelos, "bins_raw_pooled_2seeds"),
            "platt_5fold": resumen_spread_top5(resultados_modelos, "bins_platt_5fold_pooled_2seeds"),
        },
    }

    salida_json = {
        "version": "1.3",
        "protocolo": {
            "semillas_evaluadas_por_separado": [1999, 2007],
            "cv_5fold": "Agrupado por indice de item (item_num % 5) para aislar pares ES/EN",
            "cv_ood": "Leave-One-Domain-Out (entrenado en 5 dominios, evaluado en el 6to)",
            "regularizacion_l2": 1e-2,
            "restriccion_monotona": "a >= 0.0 (preserva AUROC)",
        },
        "modelos": resultados_modelos,
        "spread_top5_logprobs": spread_resumen,
    }
    out_path = os.path.join(args.salida, "resultados_recalibracion_v1.3.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(salida_json, f, ensure_ascii=False, indent=2)

    print("RECALIBRACION_V1.3_OK ->", out_path)
    print("\n=== LOGPROBS (2-seed avg) ===")
    for mod, info in resultados_modelos.items():
        lp = info["logprobs"]
        pf = lp["params_full_promedio"]
        t_s = f"{pf['platt_T']:.2f}" if pf["platt_T"] is not None else "inf"
        print(
            f"{mod:34s} | tier={info['tier_logprobs']:14s} | AUROC={lp['auroc_raw']:.3f} | "
            f"ECE {lp['raw']['ece']:.3f}->T:{lp['temp_5fold']['ece']:.3f}->P5:{lp['platt_5fold']['ece']:.3f}->LODO:{lp['platt_lodo']['ece']:.3f} | "
            f"Br {lp['raw']['brier']:.3f}->{lp['platt_5fold']['brier']:.3f} | BSS={lp['platt_5fold']['bss']:+.3f} | "
            f"T={t_s} b={pf['platt_b']:+.2f}"
        )
    print("\n=== VERBAL (2-seed avg) ===")
    for mod, info in resultados_modelos.items():
        vb = info["verbal"]
        print(
            f"{mod:34s} | AUROC={vb['auroc_raw']:.3f} | "
            f"ECE {vb['raw']['ece']:.3f}->P5:{vb['platt_5fold']['ece']:.3f}->LODO:{vb['platt_lodo']['ece']:.3f} | "
            f"Br {vb['raw']['brier']:.3f}->{vb['platt_5fold']['brier']:.3f} | BSS={vb['platt_5fold']['bss']:+.3f}"
        )


if __name__ == "__main__":
    main()
