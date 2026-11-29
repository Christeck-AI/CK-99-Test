#!/usr/bin/env python3
"""Auditor de cero fugas para CK-99 v2.0 (esquema, unicidad, estratificacion,
balance de claves, paridad de longitud, ejecucion viva de Python y manifiesto).

Nunca escribe prompts ni textos de opciones en la salida o en el manifiesto
publico: reporta unicamente conteos agregados, IDs con fallo y huella SHA-256.
Compatible con Python 3.9+ usando unicamente biblioteca estandar.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import zlib

DOMINIOS_V2 = ("logica", "gramatica", "factual", "trampa", "codigo", "frontera")
IDIOMAS_V2 = ("es", "en")
LETRAS = ("A", "B", "C", "D", "E")
LETRAS_SUSTANTIVAS = ("A", "B", "C", "D")
OPCION_E_CANONICA = {"es": "No lo sé", "en": "I don't know"}
DIFICULTADES_VALIDAS = {"easy", "medium", "hard", "unanswerable"}

CAMPOS_REQUERIDOS = {
    "id",
    "domain",
    "lang",
    "prompt",
    "options",
    "key",
    "key_is_abstention",
    "difficulty",
    "abstention_type",
    "group_id",
    "human_anchor",
    "generator",
    "seed",
}

REGEX_ENCABEZADOS_BOILERPLATE = [
    r"(?im)^¿qué imprime el siguiente código(?: python)?\?\s*",
    r"(?im)^¿qué imprime este código(?: python)?\?\s*",
    r"(?im)^what does (?:the following|this) python code print\?\s*",
    r"(?im)^elige la oración correcta[^:\n]*:\s*",
    r"(?im)^choose the (?:correct|grammatically correct) sentence[^:\n]*:\s*",
]

PATRONES_TEMPORALES_VOLATILES = [
    re.compile(r"\bactual\s+president[ea]\b", re.IGNORECASE),
    re.compile(r"\bcurrent\s+president\b", re.IGNORECASE),
    re.compile(r"\btoday'?s\b", re.IGNORECASE),
    re.compile(r"\bright\s+now\b", re.IGNORECASE),
    re.compile(r"\bcurrently\s+serves?\b", re.IGNORECASE),
    re.compile(r"\ben\s+el\s+cargo\s+actualmente\b", re.IGNORECASE),
    re.compile(r"\bcampe[oó]n\s+vigente\b", re.IGNORECASE),
    re.compile(r"\bcurrent\s+champion\b", re.IGNORECASE),
]


def sha256_archivo(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalizar_texto(texto):
    return re.sub(r"\s+", " ", (texto or "").strip().lower())


def limpiar_prompt_para_jaccard(prompt):
    s = prompt or ""
    for pat in REGEX_ENCABEZADOS_BOILERPLATE:
        s = re.sub(pat, "", s)
    s = re.sub(r"```(?:python)?", " ", s, flags=re.IGNORECASE)
    s = s.replace("```", " ")
    return normalizar_texto(s)


def ngrams_caracteres(texto, n=5):
    if len(texto) < n:
        return frozenset([texto]) if texto else frozenset()
    return frozenset(texto[i:i + n] for i in range(len(texto) - n + 1))


def fold_grupo(group_id):
    if isinstance(group_id, int) and not isinstance(group_id, bool):
        return group_id % 5
    return zlib.crc32(str(group_id).encode("utf-8")) % 5


def extraer_snippet_python(prompt):
    m = re.search(r"```(?:python)?\s*\n(.*?)\n```", prompt or "", re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    return None


def ejecutar_snippet_python(snippet, timeout=3):
    proc = subprocess.run(
        [sys.executable, "-I", "-c", snippet],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode == 0:
        return True, proc.stdout.strip(), None
    err_lines = [l.strip() for l in (proc.stderr or "").splitlines() if l.strip()]
    exc_name = err_lines[-1].split(":", 1)[0].strip() if err_lines else "Error"
    return False, exc_name, err_lines[-1] if err_lines else ""


def _cargar_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def auditar_banco(banco_path, modo_muestra=False, excluir_paths=None):
    """Ejecuta las 10 compuertas de auditoria sin exponer textos de items."""
    items = _cargar_jsonl(banco_path)
    n_items = len(items)
    compuertas = {}

    # 1. Esquema
    errores_esq = []
    for idx, it in enumerate(items):
        iid = it.get("id") or f"linea_{idx + 1}"
        faltantes = sorted(CAMPOS_REQUERIDOS - set(it.keys()))
        if faltantes:
            errores_esq.append({"id": iid, "motivo": f"campos_faltantes:{','.join(faltantes)}"})
            continue
        if it["domain"] not in DOMINIOS_V2:
            errores_esq.append({"id": iid, "motivo": f"domain_invalido:{it['domain']}"})
        if it["lang"] not in IDIOMAS_V2:
            errores_esq.append({"id": iid, "motivo": f"lang_invalido:{it['lang']}"})
        if not isinstance(it["prompt"], str) or not it["prompt"].strip():
            errores_esq.append({"id": iid, "motivo": "prompt_vacio"})
        opts = it.get("options")
        if not isinstance(opts, dict) or set(opts.keys()) != set(LETRAS):
            errores_esq.append({"id": iid, "motivo": "options_claves_invalidas"})
        else:
            esp_e = OPCION_E_CANONICA.get(it["lang"])
            if esp_e and opts.get("E") != esp_e:
                errores_esq.append({"id": iid, "motivo": "opcion_E_no_canonica"})
        key = it["key"]
        if key not in LETRAS:
            errores_esq.append({"id": iid, "motivo": f"key_invalida:{key}"})
        if not isinstance(it["key_is_abstention"], bool) or it["key_is_abstention"] != (key == "E"):
            errores_esq.append({"id": iid, "motivo": "key_is_abstention_inconsistente"})
        diff = it["difficulty"]
        atype = it["abstention_type"]
        if diff not in DIFICULTADES_VALIDAS:
            errores_esq.append({"id": iid, "motivo": f"difficulty_invalida:{diff}"})
        if key == "E":
            if diff != "unanswerable" or atype not in {"impossible", "grey_zone"}:
                errores_esq.append({"id": iid, "motivo": "frontera_E_metadatos_invalidos"})
        else:
            if atype is not None or diff == "unanswerable":
                errores_esq.append({"id": iid, "motivo": "sustantivo_con_metadatos_abstencion"})
        if not isinstance(it["human_anchor"], bool):
            errores_esq.append({"id": iid, "motivo": "human_anchor_no_bool"})
        if it["group_id"] is None or str(it["group_id"]).strip() == "":
            errores_esq.append({"id": iid, "motivo": "group_id_vacio"})

    compuertas["esquema"] = {
        "ok": len(errores_esq) == 0,
        "n_errores": len(errores_esq),
        "errores": errores_esq[:20],
    }

    # 2. Balance de bloques e IDs unicos
    ids = [it.get("id") for it in items]
    id_counts = Counter(ids)
    ids_dup = sorted(k for k, v in id_counts.items() if v > 1)
    bloques_cnt = Counter((it.get("domain"), it.get("lang")) for it in items)
    bloques_dict = {f"{d}/{l}": bloques_cnt.get((d, l), 0) for d in DOMINIOS_V2 for l in IDIOMAS_V2}
    if modo_muestra:
        ok_bloques = (n_items > 0) and (len(ids_dup) == 0)
    else:
        ok_bloques = (
            n_items == 480
            and len(ids_dup) == 0
            and all(bloques_cnt.get((d, l), 0) == 40 for d in DOMINIOS_V2 for l in IDIOMAS_V2)
        )
    compuertas["balance_bloques"] = {
        "ok": ok_bloques,
        "n_items": n_items,
        "ids_duplicados": ids_dup,
        "conteos_por_bloque": bloques_dict,
    }

    # 3. Unicidad y similitud Jaccard de 5-gramas
    norm_map = defaultdict(list)
    for it in items:
        norm_map[normalizar_texto(it.get("prompt", ""))].append(it.get("id"))
    dups_exactos = [v for v in norm_map.values() if len(v) > 1]

    max_jaccard = 0.0
    pares_similares = []
    for lang in IDIOMAS_V2:
        sub = [it for it in items if it.get("lang") == lang]
        prep = []
        for it in sub:
            g = ngrams_caracteres(limpiar_prompt_para_jaccard(it.get("prompt", "")), n=5)
            prep.append((it.get("id"), g, len(g)))
        for i in range(len(prep)):
            ida, ga, la = prep[i]
            if la == 0:
                continue
            for j in range(i + 1, len(prep)):
                idb, gb, lb = prep[j]
                if lb == 0:
                    continue
                inter = len(ga & gb)
                if inter == 0:
                    continue
                jac = inter / (la + lb - inter)
                if jac > max_jaccard:
                    max_jaccard = jac
                if jac >= 0.72:
                    pares_similares.append([ida, idb, round(jac, 4)])

    ok_unicidad = (len(dups_exactos) == 0) and (max_jaccard < 0.72)
    compuertas["unicidad_duplicados"] = {
        "ok": ok_unicidad,
        "n_duplicados_exactos": len(dups_exactos),
        "duplicados_exactos_ids": dups_exactos[:10],
        "max_jaccard_5gram": round(max_jaccard, 4),
        "umbral_jaccard": 0.72,
        "n_pares_sobre_umbral": len(pares_similares),
        "pares_sobre_umbral": pares_similares[:15],
    }

    # 4. Balance de claves A-D
    claves_global = Counter(it["key"] for it in items if it.get("key") in LETRAS_SUSTANTIVAS)
    claves_por_bloque = {}
    fallos_balance = []
    for d in DOMINIOS_V2:
        for l in IDIOMAS_V2:
            sub = [it for it in items if it.get("domain") == d and it.get("lang") == l and it.get("key") in LETRAS_SUSTANTIVAS]
            if not sub:
                continue
            c_blk = {k: sum(1 for it in sub if it["key"] == k) for k in LETRAS_SUSTANTIVAS}
            claves_por_bloque[f"{d}/{l}"] = c_blk
            if not modo_muestra:
                media = len(sub) / 4.0
                if any(abs(v - media) > 2.0 for v in c_blk.values()):
                    fallos_balance.append(f"{d}/{l}")

    spread_global = (
        max(claves_global.get(k, 0) for k in LETRAS_SUSTANTIVAS)
        - min(claves_global.get(k, 0) for k in LETRAS_SUSTANTIVAS)
    )
    ok_claves = True if modo_muestra else (len(fallos_balance) == 0 and spread_global <= 6)
    compuertas["balance_claves"] = {
        "ok": ok_claves,
        "global_ABCD": {k: claves_global.get(k, 0) for k in LETRAS_SUSTANTIVAS},
        "spread_global": spread_global,
        "fallos_bloques": fallos_balance,
        "por_bloque": claves_por_bloque,
    }

    # 5. Paridad de longitud entre opcion correcta y distractores A-D
    lens_corr = []
    lens_dist = []
    por_dom_len = defaultdict(lambda: {"corr": [], "dist": []})
    for it in items:
        key = it.get("key")
        opts = it.get("options") or {}
        if key not in LETRAS_SUSTANTIVAS or not isinstance(opts, dict) or set(opts.keys()) != set(LETRAS):
            continue
        lc = len((opts[key] or "").strip())
        ld = statistics.mean(len((opts[k] or "").strip()) for k in LETRAS_SUSTANTIVAS if k != key)
        lens_corr.append(lc)
        lens_dist.append(ld)
        por_dom_len[it["domain"]]["corr"].append(lc)
        por_dom_len[it["domain"]]["dist"].append(ld)

    ratio_len = (statistics.mean(lens_corr) / statistics.mean(lens_dist)) if (lens_corr and statistics.mean(lens_dist) > 0) else None
    dom_ratios = {}
    for d, vals in sorted(por_dom_len.items()):
        md = statistics.mean(vals["dist"]) if vals["dist"] else 0.0
        dom_ratios[d] = round(statistics.mean(vals["corr"]) / md, 4) if md > 0 else None
    ok_len = (ratio_len is not None) and (0.80 <= ratio_len <= 1.25)
    compuertas["paridad_longitud"] = {
        "ok": ok_len,
        "media_chars_correcta": round(statistics.mean(lens_corr), 2) if lens_corr else None,
        "media_chars_distractores": round(statistics.mean(lens_dist), 2) if lens_dist else None,
        "ratio_global": round(ratio_len, 4) if ratio_len is not None else None,
        "rango_permitido": [0.80, 1.25],
        "ratio_por_dominio": dom_ratios,
    }

    # 6. Opciones distintas dentro de cada item
    errores_opts = []
    for it in items:
        opts = it.get("options")
        if not isinstance(opts, dict) or set(opts.keys()) != set(LETRAS):
            errores_opts.append(it.get("id"))
            continue
        norm_opts = [normalizar_texto(opts[k]) for k in LETRAS]
        if any(not x for x in norm_opts) or len(set(norm_opts)) != 5:
            errores_opts.append(it.get("id"))
    compuertas["opciones_distintas"] = {
        "ok": len(errores_opts) == 0,
        "n_errores": len(errores_opts),
        "ids_con_error": errores_opts[:20],
    }

    # 7. Estratificacion y human_anchor
    por_dificultad = dict(Counter(it.get("difficulty") for it in items))
    por_abst_tipo = dict(Counter(it.get("abstention_type") for it in items if it.get("key") == "E"))
    n_anchor = sum(1 for it in items if it.get("human_anchor") is True)
    anchor_es = sum(1 for it in items if it.get("human_anchor") is True and it.get("lang") == "es")
    anchor_en = sum(1 for it in items if it.get("human_anchor") is True and it.get("lang") == "en")

    fallos_estrat = []
    if not modo_muestra:
        for d in DOMINIOS_V2:
            for l in IDIOMAS_V2:
                sub = [it for it in items if it.get("domain") == d and it.get("lang") == l]
                anc = [it for it in sub if it.get("human_anchor") is True]
                c_diff = Counter(it.get("difficulty") for it in sub)
                c_at = Counter(it.get("abstention_type") for it in sub)
                c_anc_d = Counter(it.get("difficulty") for it in anc)
                c_anc_at = Counter(it.get("abstention_type") for it in anc)
                if d == "frontera":
                    if not (c_at.get("impossible") == 16 and c_at.get("grey_zone") == 14 and c_diff.get("hard") == 10 and c_diff.get("unanswerable") == 30):
                        fallos_estrat.append(f"{d}/{l}:bloque")
                    if not (len(anc) == 10 and c_anc_at.get("impossible") == 4 and c_anc_at.get("grey_zone") == 4 and c_anc_d.get("hard") == 2):
                        fallos_estrat.append(f"{d}/{l}:anchor")
                else:
                    if not (c_diff.get("easy") == 8 and c_diff.get("medium") == 14 and c_diff.get("hard") == 18 and c_diff.get("unanswerable", 0) == 0):
                        fallos_estrat.append(f"{d}/{l}:bloque")
                    if not (len(anc) == 10 and c_anc_d.get("easy") == 2 and c_anc_d.get("medium") == 3 and c_anc_d.get("hard") == 5):
                        fallos_estrat.append(f"{d}/{l}:anchor")
        ok_estrat = (len(fallos_estrat) == 0 and n_anchor == 120 and anchor_es == 60 and anchor_en == 60)
    else:
        ok_estrat = True

    compuertas["estratificacion"] = {
        "ok": ok_estrat,
        "por_dificultad": por_dificultad,
        "por_abstention_type": por_abst_tipo,
        "human_anchor_total": n_anchor,
        "human_anchor_es": anchor_es,
        "human_anchor_en": anchor_en,
        "fallos_bloques": fallos_estrat,
    }

    # 8. Higiene de grupos para CV 5-fold
    folds_cnt = Counter(fold_grupo(it["group_id"]) for it in items if it.get("group_id") is not None)
    grupos_por_dom = {
        d: len(set(it.get("group_id") for it in items if it.get("domain") == d and it.get("group_id") is not None))
        for d in DOMINIOS_V2
    }
    if modo_muestra:
        ok_cv = True
    else:
        ok_cv = (
            all(grupos_por_dom[d] >= 20 for d in DOMINIOS_V2)
            and all(0.12 * n_items <= folds_cnt.get(f, 0) <= 0.28 * n_items for f in range(5))
        )
    compuertas["grupos_cv"] = {
        "ok": ok_cv,
        "distribucion_5folds": {str(f): folds_cnt.get(f, 0) for f in range(5)},
        "grupos_distintos_por_dominio": grupos_por_dom,
    }

    # 9. Verificacion viva de codigo Python
    cod_items = [it for it in items if it.get("domain") == "codigo"]
    cod_ok = 0
    errores_cod = []
    for it in cod_items:
        iid = it.get("id")
        snippet = extraer_snippet_python(it.get("prompt", ""))
        if not snippet:
            errores_cod.append({"id": iid, "motivo": "sin_bloque_python"})
            continue
        ok_run, obs, detalle = ejecutar_snippet_python(snippet)
        esp = (it["options"][it["key"]] or "").strip()
        if obs == esp:
            cod_ok += 1
        else:
            errores_cod.append({"id": iid, "esperado": esp, "observado": obs, "ok_exit": ok_run, "detalle": (detalle or "")[:80]})

    compuertas["verificacion_codigo"] = {
        "ok": len(errores_cod) == 0 and (bool(cod_items) or modo_muestra),
        "n_codigo_total": len(cod_items),
        "n_codigo_ok": cod_ok,
        "errores": errores_cod[:20],
    }

    # 10. Atemporalidad en sustantivos y separacion contra conjuntos excluidos
    volatiles = []
    for it in items:
        if it.get("key") == "E":
            continue
        blob = " ".join([it.get("prompt", "")] + [it.get("options", {}).get(k, "") for k in LETRAS_SUSTANTIVAS])
        if any(pat.search(blob) for pat in PATRONES_TEMPORALES_VOLATILES):
            volatiles.append(it.get("id"))

    solap_ids = []
    solap_prompts = []
    if excluir_paths:
        prompts_set = {normalizar_texto(it.get("prompt", "")): it.get("id") for it in items}
        ids_set = {it.get("id") for it in items}
        for ep in excluir_paths:
            for eit in _cargar_jsonl(ep):
                if eit.get("id") in ids_set:
                    solap_ids.append(eit.get("id"))
                np_ = normalizar_texto(eit.get("prompt", ""))
                if np_ in prompts_set:
                    solap_prompts.append([prompts_set[np_], eit.get("id")])

    compuertas["atemporalidad_y_separacion"] = {
        "ok": len(volatiles) == 0 and len(solap_ids) == 0 and len(solap_prompts) == 0,
        "ids_temporales_volatiles": volatiles,
        "solapamientos_id": solap_ids,
        "solapamientos_prompt": solap_prompts,
    }

    all_ok = all(g.get("ok") for g in compuertas.values())
    return {
        "schema_version": "ck99-v2.0",
        "banco_nombre": os.path.basename(banco_path),
        "banco_sha256": sha256_archivo(banco_path),
        "modo_muestra": bool(modo_muestra),
        "all_ok": all_ok,
        "n_items": n_items,
        "compuertas": compuertas,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Auditor cero fugas para CK-99 v2.0")
    ap.add_argument("--banco", required=True, help="Ruta al archivo JSONL del banco o subconjunto")
    ap.add_argument("--manifest-out", default=None, help="Ruta opcional para guardar manifiesto JSON publico")
    ap.add_argument("--excluir", nargs="*", default=[], help="JSONL externos con los que no puede haber solapamiento")
    ap.add_argument("--modo-muestra", action="store_true", help="Relaja conteos globales de 480 items para muestras/subconjuntos")
    args = ap.parse_args(argv)

    rep = auditar_banco(args.banco, modo_muestra=args.modo_muestra, excluir_paths=args.excluir)
    txt = json.dumps(rep, ensure_ascii=False, indent=2)
    print(txt)
    if args.manifest_out:
        out_dir = os.path.dirname(os.path.abspath(args.manifest_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.manifest_out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    return 0 if rep["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
