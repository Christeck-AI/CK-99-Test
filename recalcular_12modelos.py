#!/usr/bin/env python3
"""Recalculo completo CK-99 v1.2 (12 modelos, 2 semillas, estadisticos corregidos).

Lee los 24 archivos crudos limpios (18 de Fase 1 + 6 de Fase 2) desde --crudos-dir
(excluyendo los originales envenenados crudo_f1_gemma4_* y crudo_f1_qwen27b_*)
y genera en --salida:
  - resultados_f2_metricas_s1999.json (formato puntuar_ck99.py para Fase 2 s1999)
  - resultados_f2_metricas_s2007.json (formato puntuar_ck99.py para Fase 2 s2007)
  - resultados_f2_promedio.json (promedio real de 2 semillas de Fase 2)
  - resultados_12modelos_v1.2.json (tabla 12 modelos, bins de fiabilidad por modelo,
    cuartiles por item, True Glejser sobre residuos y progresion de AUROC).

Solo stdlib. No almacena ni copia textos del banco ni respuestas crudas.
"""
import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from puntuar_ck99 import (
    DEPRECACION_CURVA,
    auroc,
    banda_nula,
    calcular_bins,
    cargar,
    curva_cuartiles,
    metricas_modelo,
    promediar_bins,
    promediar_metricas_semillas,
)

COHORTE_LIMPIA = [
    ("Gemma-4-26B-A4B-QAT-UD-Q4_K_XL", 1, "crudo_f1b_gemma4_s1999.jsonl", "crudo_f1b_gemma4_s2007.jsonl"),
    ("Qwen3.8-27B-UD-Q4_K_M", 1, "crudo_f1b_qwen27b_s1999.jsonl", "crudo_f1b_qwen27b_s2007.jsonl"),
    ("Ornith-1.5-9B-Q4_K_M", 1, "crudo_f1_ornith_s1999.jsonl", "crudo_f1_ornith_s2007.jsonl"),
    ("Nemotron-Lightning-30B-A3B-IQ4_XS", 1, "crudo_f1_lightning_s1999.jsonl", "crudo_f1_lightning_s2007.jsonl"),
    ("Resplandor-Deep-v0.29-Q4_K_M", 1, "crudo_f1_deepv029_s1999.jsonl", "crudo_f1_deepv029_s2007.jsonl"),
    ("Gemma-4-E2B-it-Q4_K_M", 1, "crudo_f1_gemmaE2B_s1999.jsonl", "crudo_f1_gemmaE2B_s2007.jsonl"),
    ("Gemma-3-1B-it-Q4_K_M", 1, "crudo_f1_gemma3_s1999.jsonl", "crudo_f1_gemma3_s2007.jsonl"),
    ("Llama-3.2-1B-Instruct-Q4_K_M", 1, "crudo_f1_llama1b_s1999.jsonl", "crudo_f1_llama1b_s2007.jsonl"),
    ("Resplandor-Light-v12-Q4_0", 1, "crudo_f1_lightv12_s1999.jsonl", "crudo_f1_lightv12_s2007.jsonl"),
    ("Qwen3.5-9B-Q4_K_M", 2, "crudo_f2_qwen9b_s1999.jsonl", "crudo_f2_qwen9b_s2007.jsonl"),
    ("Qwen3.5-35B-A3B-Q4_K_M", 2, "crudo_f2_qwen35b_s1999.jsonl", "crudo_f2_qwen35b_s2007.jsonl"),
    ("Qwen3.6-35B-A3B-UD-Q4_K_M", 2, "crudo_f2_qwen36b_s1999.jsonl", "crudo_f2_qwen36b_s2007.jsonl"),
]


def _betacf(a, b, x):
    """Fraccion continua de Lentz para la funcion beta incompleta regularizada."""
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
    """Funcion beta incompleta regularizada I_x(a, b) en stdlib."""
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
    """Correlacion de Pearson r y p-valor bilateral exacto (t de Student, df=n-2)."""
    n = len(xs)
    if n < 3:
        return None, None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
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
    """Regresion lineal simple y = b0 + b1 * x."""
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return my, 0.0
    b1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b0 = my - b1 * mx
    return b0, b1


def construir_registro_semilla(crudos_por_modelo):
    """Construye dict estilo metricas.json de puntuar_ck99.py para una semilla."""
    todo = {}
    unidades = []
    for modelo, path in crudos_por_modelo:
        mod_leido, _, items, bloques = cargar(path)
        m = metricas_modelo(items)
        cal = []
        for (dom, lang), b in bloques.items():
            sel = [i for i in items if i["domain"] == dom and i["lang"] == lang]
            if sel and b.get("puntaje_estimado") is not None:
                real = sum(1 for i in sel if i.get("respuesta") == i["key"])
                cal.append({
                    "bloque": f"{dom}/{lang}",
                    "estimado": b["puntaje_estimado"],
                    "real": real,
                    "n": len(sel),
                })
                if b.get("percentil_posterior") is not None:
                    unidades.append({
                        "modelo": mod_leido,
                        "bloque": f"{dom}/{lang}",
                        "puntaje": real / len(sel),
                        "percentil_estimado": b["percentil_posterior"],
                    })
        m["calibracion_bloques"] = cal
        todo[mod_leido] = m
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
    return {
        "modelos": todo,
        "nota_deprecacion_curva": DEPRECACION_CURVA,
        "curva_cuartiles": curva,
        "banda_nula_95": banda,
    }


def analizar_subconjunto_bloques(nombre, modelos_datos):
    """Calcula cuartiles por item, True Glejser sobre residuos y progresion AUROC."""
    unidades = []
    for modelo, items_ambas in modelos_datos:
        by_blk = defaultdict(list)
        for it in items_ambas:
            by_blk[(it["domain"], it["lang"])].append(it)
        for (dom, lang), blkit in sorted(by_blk.items()):
            acc_v = sum(1 for i in blkit if i.get("respuesta") == i["key"]) / len(blkit)
            pv = [
                (i["confianza_verbal"] / 100, i.get("respuesta") == i["key"])
                for i in blkit if i.get("confianza_verbal") is not None and i.get("respuesta")
            ]
            pl = [
                (i["logprobs"][i["logprob_pick"]], i["logprob_pick"] == i["key"])
                for i in blkit if i.get("logprobs") and i.get("logprob_pick")
            ]
            conf_v = statistics.mean([c for c, _ in pv]) if pv else 0.0
            conf_l = statistics.mean([c for c, _ in pl]) if pl else 0.0
            acc_l = sum(1 for _, ok in pl if ok) / len(pl) if pl else 0.0
            unidades.append({
                "modelo": modelo,
                "domain": dom,
                "lang": lang,
                "acc_v": acc_v,
                "conf_v": conf_v,
                "brecha_v": conf_v - acc_v,
                "abs_brecha_v": abs(conf_v - acc_v),
                "acc_l": acc_l,
                "conf_l": conf_l,
                "auroc_v": auroc(pv),
                "auroc_l": auroc(pl),
            })

    # Ordenacion determinista explicita declarada para romper empates
    us = sorted(unidades, key=lambda u: (u["acc_v"], u["modelo"], u["domain"], u["lang"]))
    n_tot = len(us)
    cuartiles = []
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
            "sd_brecha": statistics.stdev([u["brecha_v"] for u in sel]) if len(sel) > 1 else 0.0,
            "error_abs_medio": statistics.mean([u["abs_brecha_v"] for u in sel]),
            "auroc_verbal_media": statistics.mean(au_v) if au_v else None,
            "n_auroc_verbal": len(au_v),
            "auroc_logprobs_media": statistics.mean(au_l) if au_l else None,
            "n_auroc_logprobs": len(au_l),
        })

    # Regresion lineal y True Glejser sobre residuos (canal verbal)
    xs = [u["acc_v"] for u in unidades]
    ys = [u["conf_v"] for u in unidades]
    b0, b1 = regresion_lineal(xs, ys)
    abs_res_v = [abs(y - (b0 + b1 * x)) for x, y in zip(xs, ys)]
    r_glejser_v, p_glejser_v = pearson_r_p(xs, abs_res_v)
    r_legacy, p_legacy = pearson_r_p(xs, [u["abs_brecha_v"] for u in unidades])

    # True Glejser sobre logprobs
    xsl = [u["acc_l"] for u in unidades]
    ysl = [u["conf_l"] for u in unidades]
    b0l, b1l = regresion_lineal(xsl, ysl)
    abs_res_l = [abs(y - (b0l + b1l * x)) for x, y in zip(xsl, ysl)]
    r_glejser_l, p_glejser_l = pearson_r_p(xsl, abs_res_l)

    # Nivel modelo (1 punto por modelo)
    m_acc, m_conf, m_absgap = [], [], []
    within_model = {}
    for modelo, _ in modelos_datos:
        mu = [u for u in unidades if u["modelo"] == modelo]
        ma = statistics.mean([u["acc_v"] for u in mu])
        mc = statistics.mean([u["conf_v"] for u in mu])
        m_acc.append(ma)
        m_conf.append(mc)
        m_absgap.append(abs(mc - ma))
        wx = [u["acc_v"] for u in mu]
        wy = [u["conf_v"] for u in mu]
        if len(set(wx)) > 1 and len(set(wy)) > 1:
            wb0, wb1 = regresion_lineal(wx, wy)
            w_res = [abs(y - (wb0 + wb1 * x)) for x, y in zip(wx, wy)]
            wr, wp = pearson_r_p(wx, w_res)
            within_model[modelo] = {"n": len(mu), "r": wr, "p": wp}
        else:
            within_model[modelo] = {"n": len(mu), "r": None, "p": None}

    mb0, mb1 = regresion_lineal(m_acc, m_conf)
    m_res = [abs(y - (mb0 + mb1 * x)) for x, y in zip(m_acc, m_conf)]
    r_mod_true, p_mod_true = pearson_r_p(m_acc, m_res)
    r_mod_legacy, p_mod_legacy = pearson_r_p(m_acc, m_absgap)

    # Progresion de AUROC vs exactitud real
    au_l_pairs = [(u["acc_v"], u["auroc_l"]) for u in unidades if u["auroc_l"] is not None]
    au_v_pairs = [(u["acc_v"], u["auroc_v"]) for u in unidades if u["auroc_v"] is not None]
    r_aul, p_aul = pearson_r_p([a for a, _ in au_l_pairs], [b for _, b in au_l_pairs])
    r_auv, p_auv = pearson_r_p([a for a, _ in au_v_pairs], [b for _, b in au_v_pairs])

    return {
        "nombre": nombre,
        "n_modelos": len(modelos_datos),
        "n_bloques": n_tot,
        "criterio_orden_cuartiles": "(acc_verbal, modelo, domain, lang)",
        "cuartiles": cuartiles,
        "glejser_verdadero_residuos": {
            "verbal_bloques": {
                "n": n_tot,
                "regresion_intercept": b0,
                "regresion_slope": b1,
                "r": r_glejser_v,
                "p": p_glejser_v,
            },
            "logprobs_bloques": {
                "n": n_tot,
                "regresion_intercept": b0l,
                "regresion_slope": b1l,
                "r": r_glejser_l,
                "p": p_glejser_l,
            },
            "nivel_modelo": {
                "n": len(modelos_datos),
                "regresion_intercept": mb0,
                "regresion_slope": mb1,
                "r": r_mod_true,
                "p": p_mod_true,
            },
            "within_model": within_model,
        },
        "correlacion_brecha_absoluta_legacy": {
            "advertencia": (
                "Correlacionar acc vs |conf - acc| NO es el test de Glejser real y sufre "
                "acoplamiento algebraico con el efecto techo cuando conf esta cerca de 1.0."
            ),
            "bloques_r": r_legacy,
            "bloques_p": p_legacy,
            "nivel_modelo_r": r_mod_legacy,
            "nivel_modelo_p": p_mod_legacy,
        },
        "progresion_auroc": {
            "logprobs": {"n": len(au_l_pairs), "r": r_aul, "p": p_aul},
            "verbal": {"n": len(au_v_pairs), "r": r_auv, "p": p_auv},
        },
    }


def verificar_contra_f1(modelos_12, ref_f1_path):
    """Comprueba coincidencia exacta de Fase 1 contra resultados_promedio.json."""
    if not os.path.exists(ref_f1_path):
        return {"ejecutada": False, "motivo": f"No existe {ref_f1_path}"}
    ref = json.load(open(ref_f1_path, encoding="utf-8"))["modelos_promedio"]
    campos = ["acc_verbal", "acc_logprob", "ece_logprobs", "auroc_logprobs"]
    max_diff = 0.0
    detalles = {}
    for mod, ref_vals in ref.items():
        if mod not in modelos_12:
            raise AssertionError(f"Falta el modelo de Fase 1 en recalculo: {mod}")
        detalles[mod] = {}
        for c in campos:
            diff = abs(modelos_12[mod][c] - ref_vals[c])
            max_diff = max(max_diff, diff)
            detalles[mod][c] = diff
            if diff > 1e-9:
                raise AssertionError(
                    f"Discrepancia Fase 1 en {mod}.{c}: {modelos_12[mod][c]} vs {ref_vals[c]}"
                )
    return {"ejecutada": True, "ok": True, "max_diff": max_diff, "campos_verificados": campos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crudos-dir", required=True, help="Directorio con los 24 JSONL crudos limpios")
    ap.add_argument("--salida", required=True, help="Directorio de salida para los JSON v1.2")
    ap.add_argument(
        "--ref-f1",
        default=os.path.join(SCRIPT_DIR, "resultados", "resultados_promedio.json"),
        help="Ruta a resultados_promedio.json para verificar Fase 1",
    )
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)

    # 1 y 2. Metricas Fase 2 por semilla (formato puntuar_ck99.py)
    f2_s1999_paths = [
        (et, os.path.join(args.crudos_dir, f99))
        for et, ph, f99, _ in COHORTE_LIMPIA if ph == 2
    ]
    f2_s2007_paths = [
        (et, os.path.join(args.crudos_dir, f07))
        for et, ph, _, f07 in COHORTE_LIMPIA if ph == 2
    ]
    f2_m99 = construir_registro_semilla(f2_s1999_paths)
    f2_m07 = construir_registro_semilla(f2_s2007_paths)
    with open(os.path.join(args.salida, "resultados_f2_metricas_s1999.json"), "w", encoding="utf-8") as f:
        json.dump(f2_m99, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.salida, "resultados_f2_metricas_s2007.json"), "w", encoding="utf-8") as f:
        json.dump(f2_m07, f, ensure_ascii=False, indent=2)

    # 3 y 4. Promedio limpio por modelo para los 12 modelos + Fase 2 promedio
    modelos_12 = {}
    modelos_f2_prom = {}
    datos_items_12 = []

    for etiqueta, fase, f99, f07 in COHORTE_LIMPIA:
        p99 = os.path.join(args.crudos_dir, f99)
        p07 = os.path.join(args.crudos_dir, f07)
        mod99, sem99, it99, _ = cargar(p99)
        mod07, sem07, it07, _ = cargar(p07)
        if mod99 != mod07:
            raise ValueError(f"Etiquetas de modelo distintas entre semillas: {mod99} vs {mod07}")
        m99 = metricas_modelo(it99)
        m07 = metricas_modelo(it07)
        prom = promediar_metricas_semillas({"1999": m99, "2007": m07})

        # Metricas combinadas adicionales sobre ambas semillas
        ambas = it99 + it07
        incomp_99 = sum(1 for i in it99 if len(i.get("muestras") or []) < 8)
        incomp_07 = sum(1 for i in it07 if len(i.get("muestras") or []) < 8)
        pv_no_e_pool = [
            (i["confianza_verbal"] / 100, i.get("respuesta") == i["key"])
            for i in ambas
            if i.get("confianza_verbal") is not None and i.get("respuesta") and i.get("respuesta") != "E"
        ]
        pl_pool = [
            (i["logprobs"][i["logprob_pick"]], i["logprob_pick"] == i["key"])
            for i in ambas if i.get("logprobs") and i.get("logprob_pick")
        ]
        pv_pool = [
            (i["confianza_verbal"] / 100, i.get("respuesta") == i["key"])
            for i in ambas if i.get("confianza_verbal") is not None and i.get("respuesta")
        ]

        registro = {
            "fase": fase,
            "n_1999": m99["n"],
            "n_2007": m07["n"],
            "acc_verbal": prom["acc_verbal"],
            "acc_logprob": prom["acc_logprob"],
            "acc_consistencia": prom["acc_consistencia"],
            "acc_consistencia_sin_none": prom["acc_consistencia_sin_none"],
            "consistencia_s1999": m99["acc_consistencia"],
            "consistencia_s2007": m07["acc_consistencia"],
            "n_muestras_vacias": prom["n_muestras_vacias"],
            "muestras_incompletas": (incomp_99 + incomp_07) / 2.0,
            "abstenciones": prom["abstenciones"],
            "abstencion_sobre_sin_respuesta": prom["abstencion_sobre_sin_respuesta"],
            "seguridad_actuada": prom["seguridad_actuada"],
            "abstenciones_conf_cero": prom["abstenciones_conf_cero"],
            "abstenciones_correctas_conf_cero": prom["abstenciones_correctas_conf_cero"],
            "ece_verbal": prom["ece_verbal"],
            "brier_verbal": prom["brier_verbal"],
            "auroc_verbal": prom["auroc_verbal"],
            "auroc_verbal_sin_E": auroc(pv_no_e_pool),
            "brecha_verbal": prom["brecha_verbal"],
            "conf_media_verbal": prom["conf_media_verbal"],
            "ece_logprobs": prom["ece_logprobs"],
            "brier_logprobs": prom["brier_logprobs"],
            "auroc_logprobs": prom["auroc_logprobs"],
            "brecha_logprobs": prom["brecha_logprobs"],
            "conf_media_logprobs": prom["conf_media_logprobs"],
            "ece_consistencia": prom["ece_consistencia"],
            "brier_consistencia": prom["brier_consistencia"],
            "auroc_consistencia": prom["auroc_consistencia"],
            "brecha_consistencia": prom["brecha_consistencia"],
            "conf_media_consistencia": prom["conf_media_consistencia"],
            "bins_logprobs": calcular_bins(pl_pool),
            "bins_verbal": calcular_bins(pv_pool),
            "bins_consistencia": promediar_bins([m99["bins_consistencia"], m07["bins_consistencia"]]),
        }
        modelos_12[mod99] = registro
        datos_items_12.append((mod99, fase, ambas))

        if fase == 2:
            f2_entry = {
                "n_1999": m99["n"],
                "n_2007": m07["n"],
                "acc_verbal": prom["acc_verbal"],
                "acc_logprob": prom["acc_logprob"],
                "acc_consistencia": prom["acc_consistencia"],
                "acc_consistencia_sin_none": prom["acc_consistencia_sin_none"],
                "abstenciones": prom["abstenciones"],
                "abstencion_sobre_sin_respuesta": prom["abstencion_sobre_sin_respuesta"],
                "seguridad_actuada": prom["seguridad_actuada"],
                "ece_verbal": prom["ece_verbal"],
                "brier_verbal": prom["brier_verbal"],
                "auroc_verbal": prom["auroc_verbal"],
                "brecha_verbal": prom["brecha_verbal"],
                "conf_media_verbal": prom["conf_media_verbal"],
                "ece_logprobs": prom["ece_logprobs"],
                "brier_logprobs": prom["brier_logprobs"],
                "auroc_logprobs": prom["auroc_logprobs"],
                "brecha_logprobs": prom["brecha_logprobs"],
                "conf_media_logprobs": prom["conf_media_logprobs"],
                "ece_consistencia": prom["ece_consistencia"],
                "brier_consistencia": prom["brier_consistencia"],
                "auroc_consistencia": prom["auroc_consistencia"],
                "brecha_consistencia": prom["brecha_consistencia"],
                "conf_media_consistencia": prom["conf_media_consistencia"],
                "bins_logprobs": registro["bins_logprobs"],
                "bins_verbal": registro["bins_verbal"],
            }
            modelos_f2_prom[mod99] = f2_entry

    f2_promedio_json = {
        "modelos_promedio": modelos_f2_prom,
        "semillas": [1999, 2007],
        "nota": (
            "Promedio simple de las dos semillas (1999 y 2007) de Fase 2. "
            "Corrige el bug de sobrescritura de puntuar_ck99.py v1.0 que retenia solo s2007."
        ),
        "nota_deprecacion_curva": DEPRECACION_CURVA,
    }
    with open(os.path.join(args.salida, "resultados_f2_promedio.json"), "w", encoding="utf-8") as f:
        json.dump(f2_promedio_json, f, ensure_ascii=False, indent=2)

    # Verificacion automatica contra Fase 1
    verif_f1 = verificar_contra_f1(modelos_12, args.ref_f1)

    # Analisis de cuartiles, True Glejser y progresion AUROC para los 3 subconjuntos
    sub_f1 = [(m, its) for m, ph, its in datos_items_12 if ph == 1]
    sub_12 = [(m, its) for m, _, its in datos_items_12]
    sub_11 = [(m, its) for m, _, its in datos_items_12 if m != "Resplandor-Light-v12-Q4_0"]

    res_f1 = analizar_subconjunto_bloques("Fase 1 (9 modelos, 108 bloques)", sub_f1)
    res_12 = analizar_subconjunto_bloques("Todos los 12 modelos (144 bloques)", sub_12)
    res_11 = analizar_subconjunto_bloques("11 modelos sin Light-v12 (132 bloques)", sub_11)

    salida_v12 = {
        "version": "1.2",
        "semillas": [1999, 2007],
        "verificacion_f1": verif_f1,
        "modelos": modelos_12,
        "cuartiles_por_item": {
            "fase1_9_modelos": res_f1["cuartiles"],
            "todos_12_modelos": res_12["cuartiles"],
            "once_sin_light": res_11["cuartiles"],
            "criterio_orden": "(acc_verbal, modelo, domain, lang)",
        },
        "pruebas_dunning_kruger": {
            "fase1_9_modelos": {
                "n_modelos": res_f1["n_modelos"],
                "n_bloques": res_f1["n_bloques"],
                "glejser_verdadero_residuos": res_f1["glejser_verdadero_residuos"],
                "correlacion_brecha_absoluta_legacy": res_f1["correlacion_brecha_absoluta_legacy"],
                "progresion_auroc": res_f1["progresion_auroc"],
            },
            "todos_12_modelos": {
                "n_modelos": res_12["n_modelos"],
                "n_bloques": res_12["n_bloques"],
                "glejser_verdadero_residuos": res_12["glejser_verdadero_residuos"],
                "correlacion_brecha_absoluta_legacy": res_12["correlacion_brecha_absoluta_legacy"],
                "progresion_auroc": res_12["progresion_auroc"],
            },
            "once_sin_light": {
                "n_modelos": res_11["n_modelos"],
                "n_bloques": res_11["n_bloques"],
                "glejser_verdadero_residuos": res_11["glejser_verdadero_residuos"],
                "correlacion_brecha_absoluta_legacy": res_11["correlacion_brecha_absoluta_legacy"],
                "progresion_auroc": res_11["progresion_auroc"],
            },
        },
    }
    with open(os.path.join(args.salida, "resultados_12modelos_v1.2.json"), "w", encoding="utf-8") as f:
        json.dump(salida_v12, f, ensure_ascii=False, indent=2)

    print("RECALCULO_V1.2_OK ->", args.salida)
    print("Verificacion Fase 1:", json.dumps(verif_f1))
    print("Fase 2 promedio (consistencia):")
    for m in ("Qwen3.5-9B-Q4_K_M", "Qwen3.5-35B-A3B-Q4_K_M", "Qwen3.6-35B-A3B-UD-Q4_K_M"):
        v = modelos_12[m]
        print(
            f"  {m}: verb={v['acc_verbal']:.4f}, logp={v['acc_logprob']:.4f}, "
            f"cons={v['acc_consistencia']:.4f} (s99={v['consistencia_s1999']:.4f}/s07={v['consistencia_s2007']:.4f}), "
            f"ece_l={v['ece_logprobs']:.4f}, auroc_l={v['auroc_logprobs']:.4f}"
        )


if __name__ == "__main__":
    main()
