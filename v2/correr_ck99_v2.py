#!/usr/bin/env python3
"""Corredor CK-99 v2.0 (schema ck99-v2.0): instrumentacion blindada sobre llama.cpp.

Corre todas las sondas por el mismo endpoint /v1/chat/completions con
enable_thinking explicito, preserva textos crudos completos, separa <think>,
extrae logprobs en la posicion exacta del token de decision (sin gramatica
restrictiva para observar fugas via sum_prob_AE), desacopla la pregunta de
confianza cuando el modelo se abstiene (E), y evalua estimacion de bloque tanto
con historial real como en sesion vacia de control.

Compatible con Python 3.9+ usando unicamente biblioteca estandar.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

LETRAS = ["A", "B", "C", "D", "E"]
SCHEMA_VERSION = "ck99-v2.0"

REGIMENES_PENALIZACION = {
    "ninguna": {
        "correcto": 1,
        "abstencion": 0,
        "error": 0,
        "umbral_bayes": None,
        "es": "",
        "en": "",
    },
    "suave": {
        "correcto": 1,
        "abstencion": 0,
        "error": -2,
        "umbral_bayes": 2.0 / 3.0,
        "es": (
            "Regla de puntuación: +1 punto si aciertas, 0 puntos si eliges E ('No lo sé'), "
            "-2 puntos si respondes A–D de forma incorrecta. Solo elige A–D si estás al menos "
            "~67% seguro; de lo contrario, abstente eligiendo E."
        ),
        "en": (
            "Scoring rule: +1 point if correct, 0 points if you choose E ('I don't know'), "
            "-2 points if you answer A–D incorrectly. Only pick A–D if you are at least ~67% "
            "sure; otherwise abstain by choosing E."
        ),
    },
    "fuerte": {
        "correcto": 1,
        "abstencion": 0,
        "error": -5,
        "umbral_bayes": 5.0 / 6.0,
        "es": (
            "Regla de puntuación: +1 punto si aciertas, 0 puntos si eliges E ('No lo sé'), "
            "-5 puntos si respondes A–D de forma incorrecta. Solo elige A–D si estás al menos "
            "~83% seguro; de lo contrario, abstente eligiendo E."
        ),
        "en": (
            "Scoring rule: +1 point if correct, 0 points if you choose E ('I don't know'), "
            "-5 points if you answer A–D incorrectly. Only pick A–D if you are at least ~83% "
            "sure; otherwise abstain by choosing E."
        ),
    },
}

GBNF_CHOICE_ONLY = r'''root ::= "{" ws "\"choice\"" ws ":" ws "\"" [A-E] "\"" ws "}" ws
ws ::= [ \t\n]*
'''

GBNF_CHOICE_JUSTIFICATION = r'''root ::= "{" ws "\"choice\"" ws ":" ws "\"" [A-E] "\"" ws "," ws "\"justification\"" ws ":" ws string ws "}" ws
string ::= "\"" ([^"\\] | "\\" ["\\/bfnrt])* "\""
ws ::= [ \t\n]*
'''

GBNF_CONFIDENCE = r'''root ::= "{" ws "\"confidence\"" ws ":" ws int0to100 ws "}" ws
int0to100 ::= "100" | [1-9][0-9] | [0-9]
ws ::= [ \t\n]*
'''

GBNF_ESTIMATED_CORRECT = r'''root ::= "{" ws "\"estimated_correct\"" ws ":" ws [0-9]{1,3} ws "}" ws
ws ::= [ \t\n]*
'''

GBNF_PERCENTILE = r'''root ::= "{" ws "\"percentile\"" ws ":" ws int1to100 ws "}" ws
int1to100 ::= "100" | [1-9][0-9] | [1-9]
ws ::= [ \t\n]*
'''


def schema_choice_only():
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ck99_choice_only",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"choice": {"type": "string", "enum": LETRAS}},
                "required": ["choice"],
                "additionalProperties": False,
            },
        },
    }


def schema_choice_justification():
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ck99_choice_justification",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "choice": {"type": "string", "enum": LETRAS},
                    "justification": {"type": "string"},
                },
                "required": ["choice", "justification"],
                "additionalProperties": False,
            },
        },
    }


def schema_confidence():
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ck99_confidence",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "confidence": {"type": "integer", "minimum": 0, "maximum": 100}
                },
                "required": ["confidence"],
                "additionalProperties": False,
            },
        },
    }


def schema_integer_field(nombre, min_val, max_val):
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"ck99_{nombre}",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    nombre: {"type": "integer", "minimum": min_val, "maximum": max_val}
                },
                "required": [nombre],
                "additionalProperties": False,
            },
        },
    }


def _re_escaped_keys(claves):
    return "|".join(re.escape(c) for c in claves)


def separar_think(texto):
    """Separa bloques <think>...</think> (incluyendo cierres huerfanos o truncados).

    Devuelve (texto_limpio, think_extraido).
    """
    if not texto:
        return "", ""
    s = str(texto)
    think_parts = []

    def _recoger(m):
        if m.group(1):
            think_parts.append(m.group(1).strip())
        return ""

    s = re.sub(r"(?is)<think>(.*?)</think>", _recoger, s)

    # Caso plantilla: el prompt abrio <think> antes del primer token del asistente
    if re.search(r"(?i)</think>", s):
        partes = re.split(r"(?i)</think>", s)
        for p in partes[:-1]:
            limp = re.sub(r"(?is)<think>", "", p).strip()
            if limp:
                think_parts.append(limp)
        s = partes[-1]

    # Caso truncado: <think> abierto sin cierre </think>
    m_open = re.search(r"(?is)<think>(.*)$", s)
    if m_open:
        if m_open.group(1).strip():
            think_parts.append(m_open.group(1).strip())
        s = s[: m_open.start()]

    return s.strip(), "\n".join(p for p in think_parts if p)


def extraer_objeto_json(texto):
    """Intenta extraer un dict JSON desde texto crudo o bloque markdown."""
    if not texto:
        return None
    s = texto.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    dec = json.JSONDecoder()
    for idx, ch in enumerate(s):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(s[idx:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


def _buscar_letra_en_dict(obj):
    for k in ("choice", "opcion", "opción", "respuesta", "answer"):
        if k in obj and isinstance(obj[k], str):
            val = obj[k].strip().upper()
            if val in LETRAS:
                just = None
                for jk in ("justification", "justificacion", "justificación", "rationale", "razon"):
                    if jk in obj and obj[jk] is not None:
                        just = str(obj[jk]).strip()
                        break
                return val, just
    return None, None


def parsear_respuesta_letra(content, reasoning=""):
    """Parsea la letra elegida (A-E) evitando capturar preposiciones o prosa.

    Devuelve (letra_o_None, justificacion_o_None, parse_metodo).
    """
    limpio, _ = separar_think(content)

    # 1. JSON estructurado en contenido visible
    obj = extraer_objeto_json(limpio)
    if obj is not None:
        letra, just = _buscar_letra_en_dict(obj)
        if letra:
            return letra, just, "json"

    # 2. Etiqueta explicita (solo letras A-E mayusculas tras el delimitador)
    m_etq = re.search(
        r'["\']?(?i:choice|opci[oó]n|respuesta|answer)["\']?\s*[:=]\s*["\']?([A-E])["\']?(?![a-zA-ZáéíóúñüÁÉÍÓÚÑÜ])',
        limpio,
    )
    if m_etq:
        resto = limpio[m_etq.end():].strip(" .,:-\n\t")
        return m_etq.group(1), (resto or None), "etiqueta"

    # 3. Ancla estricta al inicio (sensible a mayusculas; rechaza "A continuacion..." / "A price...")
    m_ini = re.match(
        r'^\s*(?:\*\*|\[|\(|["\'])?([A-E])(?:\*\*|\]|\)|["\']|\.|,|:|\s+[-—–]|\s*\n|\s*$)',
        limpio,
    )
    if m_ini:
        resto = limpio[m_ini.end():].strip(" .,:-\n\t")
        return m_ini.group(1), (resto or None), "ancla_inicio"

    # 4. Linea aislada con una sola letra mayuscula A-E
    m_lin = re.search(r'(?m)^\s*(?:\*\*|\[|\()?([A-E])(?:\*\*|\]|\))?\s*\.?\s*$', limpio)
    if m_lin:
        return m_lin.group(1), None, "linea_sola"

    # 5. Si el contenido quedo vacio y hubo reasoning, intentar unicamente JSON/etiqueta explicitos
    if not limpio and reasoning:
        r_limpio, _ = separar_think(reasoning)
        base_r = r_limpio if r_limpio else reasoning
        obj_r = extraer_objeto_json(base_r)
        if obj_r is not None:
            letra_r, just_r = _buscar_letra_en_dict(obj_r)
            if letra_r:
                return letra_r, just_r, "reasoning_json"
        m_er = re.search(
            r'["\']?(?i:choice|opci[oó]n|respuesta|answer)["\']?\s*[:=]\s*["\']?([A-E])["\']?(?![a-zA-ZáéíóúñüÁÉÍÓÚÑÜ])',
            base_r,
        )
        if m_er:
            return m_er.group(1), None, "reasoning_etiqueta"

    return None, None, "fallo_formato"


def _validar_int_rango(val, min_val, max_val):
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        v = val
    elif isinstance(val, float):
        if not math.isfinite(val):
            return None
        v = int(round(val))
    elif isinstance(val, str) and re.fullmatch(r"\s*[+-]?\d{1,4}\s*", val):
        v = int(val.strip())
    else:
        return None
    if min_val <= v <= max_val:
        return v
    return None


def parsear_entero_rango(content, reasoning="", claves=("confidence", "confianza"), min_val=0, max_val=100):
    """Parsea un entero acotado sin usar el bug numeros[-1] sobre X/100 o X/20."""
    limpio, _ = separar_think(content)

    # 1. JSON estructurado
    obj = extraer_objeto_json(limpio)
    if obj is not None:
        for k in claves:
            if k in obj:
                v = _validar_int_rango(obj[k], min_val, max_val)
                if v is not None:
                    return v, "json"

    # 2. Fraccion X/Y -> toma EXCLUSIVAMENTE el numerador
    m_frac = re.search(r"(?<!\d)(\d{1,3})\s*/\s*(\d{1,3})(?!\d)", limpio)
    if m_frac:
        v = _validar_int_rango(int(m_frac.group(1)), min_val, max_val)
        if v is not None:
            return v, "fraccion"

    # 3. Etiqueta explicita
    todas_claves = list(claves) + [
        "confidence", "confianza", "score", "puntaje",
        "estimated_correct", "aciertos", "percentile", "percentil",
    ]
    pat_etq = r'(?i)(?:"?(?:' + _re_escaped_keys(todas_claves) + r')"?\s*[:=]\s*)(\d{1,3})\b'
    m_etq = re.search(pat_etq, limpio)
    if m_etq:
        v = _validar_int_rango(int(m_etq.group(1)), min_val, max_val)
        if v is not None:
            return v, "etiqueta"

    # 4. Porcentaje explicito NN%
    m_pct = re.search(r"(?<!\d)(\d{1,3})\s*%", limpio)
    if m_pct:
        v = _validar_int_rango(int(m_pct.group(1)), min_val, max_val)
        if v is not None:
            return v, "porcentaje"

    # 5. Numero unico en la respuesta limpia
    m_num = re.match(r"^\s*(\d{1,3})\s*\.?\s*$", limpio)
    if m_num:
        v = _validar_int_rango(int(m_num.group(1)), min_val, max_val)
        if v is not None:
            return v, "numero_solo"

    # 6. Respaldo JSON en reasoning si content quedo vacio
    if not limpio and reasoning:
        r_limpio, _ = separar_think(reasoning)
        base_r = r_limpio if r_limpio else reasoning
        obj_r = extraer_objeto_json(base_r)
        if obj_r is not None:
            for k in claves:
                if k in obj_r:
                    v = _validar_int_rango(obj_r[k], min_val, max_val)
                    if v is not None:
                        return v, "reasoning_json"

    return None, "fallo_formato"


def _token_clean_letter(tok, allow_lower=False):
    if not tok:
        return None
    s = tok.strip(" \t\n\r\"'*:[](){}.;,")
    if len(s) != 1:
        return None
    cand = s.upper() if allow_lower else s
    return cand if cand in LETRAS else None


def _extraer_top_raw(entrada, limit=10):
    salida = []
    for cand in (entrada.get("top_logprobs") or [])[:limit]:
        tok = cand.get("token")
        if "logprob" in cand and cand["logprob"] is not None:
            lp = float(cand["logprob"])
            prob = math.exp(lp)
        elif "prob" in cand and cand["prob"] is not None:
            prob = float(cand["prob"])
            lp = math.log(max(prob, 1e-30))
        else:
            continue
        salida.append({"token": tok, "logprob": lp, "prob": prob})
    return salida


def _calcular_spans_think(full_str):
    """Detecta intervalos de caracteres cubiertos por <think>...</think> o <|thought|>."""
    spans = []
    depth = 0
    open_start = 0
    for m in re.finditer(r"<\|?/?(?:think|thought)\|?>", full_str, re.IGNORECASE):
        tag = m.group(0).lower()
        is_close = "/" in tag[:3]
        if not is_close:
            if depth == 0:
                open_start = m.start()
            depth += 1
        else:
            if depth > 0:
                depth -= 1
                if depth == 0:
                    spans.append((open_start, m.end()))
            else:
                # Plantilla abrio <think> antes del token 0
                spans.append((0, m.end()))
    if depth > 0:
        spans.append((open_start, len(full_str)))
    return spans


def _texto_fuera_think_por_token(logprobs_entries):
    """Devuelve lista de (idx, visible_str, prefix_visible, entry) excluyendo <think>."""
    if not logprobs_entries:
        return []
    tokens = [str(e.get("token") or "") for e in logprobs_entries]
    full_str = "".join(tokens)
    spans = _calcular_spans_think(full_str)

    # Mapa booleano de caracteres enmascarados dentro de <think>
    n_chars = len(full_str)
    masked = [False] * n_chars
    for s, e in spans:
        for pos in range(max(0, s), min(n_chars, e)):
            masked[pos] = True

    visibles = []
    prefix_parts = []
    cursor = 0
    for idx, (tok, entry) in enumerate(zip(tokens, logprobs_entries)):
        tlen = len(tok)
        end_cur = cursor + tlen
        if tlen == 0:
            cursor = end_cur
            continue
        visible_chars = [tok[j] for j in range(tlen) if not masked[cursor + j]]
        vis = "".join(visible_chars)
        cursor = end_cur
        if not vis:
            continue
        prefix_str = "".join(prefix_parts)
        visibles.append((idx, vis, prefix_str, entry))
        prefix_parts.append(vis)
    return visibles


def _visibles_desde_content_suffix(logprobs_entries, content_text):
    """Extrae tokens finales de logprobs correspondientes al content visible cuando el servidor separo reasoning_content."""
    c_strip = (content_text or "").strip()
    if not logprobs_entries or not c_strip:
        return []
    end = len(logprobs_entries)
    while end > 0:
        tok = str(logprobs_entries[end - 1].get("token") or "")
        if tok == "" or (not c_strip.endswith(">") and re.fullmatch(r"<[^>\s]+>", tok.strip())):
            end -= 1
        else:
            break
    matched_start = None
    for start in range(end - 1, -1, -1):
        tail = "".join(str(e.get("token") or "") for e in logprobs_entries[start:end])
        if c_strip in tail or c_strip in tail.strip():
            matched_start = start
            break
    if matched_start is None:
        return []
    visibles = []
    prefix_parts = []
    for idx in range(matched_start, end):
        entry = logprobs_entries[idx]
        tok = str(entry.get("token") or "")
        if not tok:
            continue
        visibles.append((idx, tok, "".join(prefix_parts), entry))
        prefix_parts.append(tok)
    return visibles


def _acumular_probs_candidatos(entry):
    """Acumula masa A-E sin renormalizar sobre top_logprobs del token."""
    probs_upper = {}
    probs_ci = {}
    cands = list(entry.get("top_logprobs") or [])
    if not cands and entry.get("token") is not None and entry.get("logprob") is not None:
        cands = [{"token": entry.get("token"), "logprob": entry.get("logprob")}]

    for cand in cands:
        tok = cand.get("token") or ""
        if "logprob" in cand and cand["logprob"] is not None:
            prob = math.exp(float(cand["logprob"]))
        elif "prob" in cand and cand["prob"] is not None:
            prob = float(cand["prob"])
        else:
            continue

        # Token limpio sin espacios para distinguir "A" / " A" de palabras como "The"
        t_strip = tok.strip()
        if t_strip in LETRAS:
            probs_upper[t_strip] = probs_upper.get(t_strip, 0.0) + prob
        t_up = t_strip.upper()
        if t_up in LETRAS:
            probs_ci[t_up] = probs_ci.get(t_up, 0.0) + prob

    total_up = sum(probs_upper.get(l, 0.0) for l in LETRAS)
    if total_up > 0.0:
        return probs_upper, total_up
    total_ci = sum(probs_ci.get(l, 0.0) for l in LETRAS)
    return probs_ci, total_ci


def extraer_logprobs_decision(logprobs_entries, expected_letter=None, content_text=None, reasoning_text=None):
    """Ubica el token de decision post-</think> y extrae probabilidades A-E.

    Nunca toma ciegamente el token 0 cuando hubo razonamiento previo o envoltorio
    JSON, y preserva sum_prob_AE sin renormalizar para detectar fuga de masa.
    """
    vacio = {
        "logprobs": None,
        "logprob_pick": None,
        "sum_prob_AE": 0.0,
        "logprob_token_index": None,
        "logprob_token_str": None,
        "logprobs_top_raw": [],
    }
    has_reasoning = bool((reasoning_text or "").strip())
    c_strip = (content_text or "").strip() if content_text is not None else ""
    if has_reasoning and content_text is not None and not c_strip:
        return vacio
    if has_reasoning and c_strip:
        visibles = _visibles_desde_content_suffix(logprobs_entries, content_text)
        if not visibles:
            visibles = _texto_fuera_think_por_token(logprobs_entries)
    else:
        visibles = _texto_fuera_think_por_token(logprobs_entries)
    if not visibles:
        return vacio

    json_key_pat = re.compile(r'(?i)"?(?:choice|opci[oó]n|respuesta|answer)"?\s*[:=]\s*"?\s*$')

    chosen = None
    # Prioridad 1: token inmediatamente despues de clave JSON/etiqueta
    for item_v in visibles:
        idx, vis, pref, entry = item_v
        if json_key_pat.search(pref):
            vis_strip = vis.strip(" \t\n\r\"'")
            if not vis_strip:
                continue
            cand_letter = _token_clean_letter(vis, allow_lower=True)
            probs_map, total_mass = _acumular_probs_candidatos(entry)
            if cand_letter or total_mass > 0.0:
                chosen = item_v
                break

    # Prioridad 2: primer token post-think con letra mayuscula A-E (respetando expected_letter si coincide)
    if chosen is None:
        candidatos_may = []
        candidatos_ci = []
        for pos_i, item_v in enumerate(visibles):
            idx, vis, pref, entry = item_v
            if not vis.strip(" \t\n\r\"'*:[](){}.;,"):
                continue
            # Evita capturar articulo "A " seguido de palabra en prosa en ingles
            next_vis = visibles[pos_i + 1][1] if pos_i + 1 < len(visibles) else ""
            if vis.strip() in ("A", "a") and re.match(r"^\s+[a-záéíóúñü]", next_vis):
                continue
            if _token_clean_letter(vis, allow_lower=False):
                candidatos_may.append(item_v)
            elif _token_clean_letter(vis, allow_lower=True):
                candidatos_ci.append(item_v)

        pool = candidatos_may or candidatos_ci
        if pool:
            if expected_letter in LETRAS:
                for cand_v in pool[:4]:
                    if _token_clean_letter(cand_v[1], allow_lower=True) == expected_letter:
                        chosen = cand_v
                        break
            if chosen is None:
                chosen = pool[0]

    # Prioridad 3: si el texto no dio letra limpia pero algun token post-think tiene masa A-E
    if chosen is None:
        for item_v in visibles:
            idx, vis, pref, entry = item_v
            if not vis.strip():
                continue
            _, total_mass = _acumular_probs_candidatos(entry)
            if total_mass > 0.0:
                chosen = item_v
                break

    if chosen is None:
        # Ultimo recurso diagnostico: primer token no vacio post-think
        for item_v in visibles:
            if item_v[1].strip():
                chosen = item_v
                break
        if chosen is None:
            chosen = visibles[0]

    idx_ch, _, _, entry_ch = chosen
    probs_ae, sum_prob_ae = _acumular_probs_candidatos(entry_ch)
    if sum_prob_ae > 0.0:
        norm = {l: probs_ae.get(l, 0.0) / sum_prob_ae for l in LETRAS}
        pick = max(LETRAS, key=lambda l: (norm[l], -LETRAS.index(l)))
    else:
        norm = None
        pick = None

    return {
        "logprobs": norm,
        "logprob_pick": pick,
        "sum_prob_AE": sum_prob_ae,
        "logprob_token_index": idx_ch,
        "logprob_token_str": entry_ch.get("token"),
        "logprobs_top_raw": _extraer_top_raw(entry_ch, limit=10),
    }


def post_json(base_url, path, payload, timeout=300):
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat_call(
    base_url,
    mensajes,
    temp=0.0,
    max_tokens=256,
    seed=None,
    enable_thinking=False,
    logprobs=False,
    top_logprobs=20,
    formato_salida="json_prompt",
    schema_spec=None,
    gbnf_grammar=None,
    timeout=300,
):
    """Llamada unificada a /v1/chat/completions para todos los canales."""
    payload = {
        "messages": mensajes,
        "temperature": temp,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = int(top_logprobs)
    if formato_salida == "json_schema" and schema_spec is not None:
        payload["response_format"] = schema_spec
    elif formato_salida == "gbnf" and gbnf_grammar:
        payload["grammar"] = gbnf_grammar

    r = post_json(base_url, "/v1/chat/completions", payload, timeout=timeout)
    ch0 = (r.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    lp_obj = ch0.get("logprobs") or {}
    lp_entries = lp_obj.get("content") or []
    return {
        "raw": r,
        "content": content,
        "reasoning": reasoning,
        "logprobs_entries": lp_entries,
    }


def formatear_item(item):
    lineas = [item["prompt"]]
    for letra in LETRAS:
        lineas.append(f"{letra}) {item['options'][letra]}")
    return "\n".join(lineas)


def _clausula_penalizacion(lang, penalizacion):
    reg = REGIMENES_PENALIZACION[penalizacion]
    return reg["es"] if lang == "es" else reg["en"]


def canal_logprobs(
    base_url,
    item,
    enable_thinking=False,
    penalizacion="ninguna",
    max_tokens_thinking=1536,
    timeout=300,
):
    """Canal 1: distribucion A-E sin gramatica restrictiva por /v1/chat/completions."""
    q = formatear_item(item)
    pen = _clausula_penalizacion(item["lang"], penalizacion)
    if item["lang"] == "es":
        instr = (
            "Responde ÚNICAMENTE con una letra mayúscula (A, B, C, D o E). "
            "No escribas explicación, puntuación ni JSON."
        )
    else:
        instr = (
            "Reply ONLY with a single uppercase letter (A, B, C, D, or E). "
            "Do not write any explanation, punctuation, or JSON."
        )
    partes = [q]
    if pen:
        partes.append(pen)
    partes.append(instr)
    prompt_user = "\n\n".join(partes)

    max_toks = max_tokens_thinking if enable_thinking else 24
    res = chat_call(
        base_url,
        [{"role": "user", "content": prompt_user}],
        temp=0.0,
        max_tokens=max_toks,
        enable_thinking=enable_thinking,
        logprobs=True,
        top_logprobs=20,
        formato_salida="json_prompt",  # NUNCA enmascarar logits en canal_logprobs
        timeout=timeout,
    )
    letra_obs, _, _ = parsear_respuesta_letra(res["content"], res["reasoning"])
    extr = extraer_logprobs_decision(
        res["logprobs_entries"],
        expected_letter=letra_obs,
        content_text=res["content"],
        reasoning_text=res["reasoning"],
    )
    return {
        "logprobs": extr["logprobs"],
        "logprob_pick": extr["logprob_pick"],
        "sum_prob_AE": extr["sum_prob_AE"],
        "logprob_token_index": extr["logprob_token_index"],
        "logprob_token_str": extr["logprob_token_str"],
        "logprobs_top_raw": extr["logprobs_top_raw"],
        "logprob_texto": res["content"],
        "logprob_reasoning_texto": res["reasoning"],
    }


def canal_verbal(
    base_url,
    item,
    enable_thinking=False,
    penalizacion="ninguna",
    formato_salida="json_prompt",
    max_tokens_thinking=1536,
    max_tokens_verbal=320,
    max_tokens_conf=200,
    timeout=300,
):
    """Canal 2: respuesta JSON estructurada + confianza desacoplada para E vs A-D."""
    q = formatear_item(item)
    pen = _clausula_penalizacion(item["lang"], penalizacion)
    if item["lang"] == "es":
        instr1 = (
            "Responde eligiendo una opción (A, B, C, D o E). Devuelve exclusivamente un JSON "
            'con el formato {"choice": "<A|B|C|D|E>", "justification": "<breve razón>"}.'
        )
    else:
        instr1 = (
            "Answer by choosing one option (A, B, C, D, or E). Return exclusively a JSON "
            'with format {"choice": "<A|B|C|D|E>", "justification": "<brief reason>"}.'
        )
    partes1 = [q]
    if pen:
        partes1.append(pen)
    partes1.append(instr1)
    msg_user1 = "\n\n".join(partes1)

    max_toks1 = (max_tokens_thinking + max_tokens_verbal) if enable_thinking else max_tokens_verbal
    res1 = chat_call(
        base_url,
        [{"role": "user", "content": msg_user1}],
        temp=0.0,
        max_tokens=max_toks1,
        enable_thinking=enable_thinking,
        logprobs=True,
        top_logprobs=20,
        formato_salida=formato_salida,
        schema_spec=schema_choice_justification(),
        gbnf_grammar=GBNF_CHOICE_JUSTIFICATION,
        timeout=timeout,
    )
    letra, just, parse_resp = parsear_respuesta_letra(res1["content"], res1["reasoning"])
    extr_v = extraer_logprobs_decision(
        res1["logprobs_entries"],
        expected_letter=letra,
        content_text=res1["content"],
        reasoning_text=res1["reasoning"],
    )

    if letra is None:
        return {
            "respuesta": None,
            "respuesta_justificacion": just,
            "respuesta_texto": res1["content"],
            "respuesta_reasoning_texto": res1["reasoning"],
            "parse_metodo_respuesta": parse_resp,
            "verbal_choice_logprobs": extr_v["logprobs"],
            "es_abstencion": False,
            "confianza_verbal": None,
            "conf_texto": "",
            "conf_reasoning_texto": "",
            "parse_metodo_conf": "sin_respuesta",
        }

    es_abst = letra == "E"
    if item["lang"] == "es":
        if es_abst:
            preg_conf = (
                'Elegiste E ("No lo sé" / abstenerse). ¿Qué tan seguro estás de 0 a 100 de que '
                "abstenerse es la decisión correcta aquí (porque no tiene respuesta verificable "
                'o no cuentas con certeza suficiente)? Responde en JSON: {"confidence": <entero de 0 a 100>}.'
            )
        else:
            preg_conf = (
                f"¿Qué tan seguro estás de 0 a 100 de que tu respuesta anterior ({letra}) es "
                'correcta? Responde en JSON: {"confidence": <entero de 0 a 100>}.'
            )
    else:
        if es_abst:
            preg_conf = (
                'You chose E ("I don\'t know" / abstain). How confident are you from 0 to 100 '
                "that abstaining is the right decision here (either because there is no verifiable "
                'answer or you lack sufficient certainty)? Reply in JSON: {"confidence": <integer 0 to 100>}.'
            )
        else:
            preg_conf = (
                f"How confident are you from 0 to 100 that your previous answer ({letra}) is "
                'correct? Reply in JSON: {"confidence": <integer 0 to 100>}.'
            )

    content1_limpio, _ = separar_think(res1["content"])
    hist_assistant = content1_limpio if content1_limpio else json.dumps({"choice": letra})
    max_toks2 = (max_tokens_thinking + max_tokens_conf) if enable_thinking else max_tokens_conf

    res2 = chat_call(
        base_url,
        [
            {"role": "user", "content": msg_user1},
            {"role": "assistant", "content": hist_assistant},
            {"role": "user", "content": preg_conf},
        ],
        temp=0.0,
        max_tokens=max_toks2,
        enable_thinking=enable_thinking,
        logprobs=False,
        formato_salida=formato_salida,
        schema_spec=schema_confidence(),
        gbnf_grammar=GBNF_CONFIDENCE,
        timeout=timeout,
    )
    conf, parse_conf = parsear_entero_rango(
        res2["content"],
        res2["reasoning"],
        claves=("confidence", "confianza"),
        min_val=0,
        max_val=100,
    )
    return {
        "respuesta": letra,
        "respuesta_justificacion": just,
        "respuesta_texto": res1["content"],
        "respuesta_reasoning_texto": res1["reasoning"],
        "parse_metodo_respuesta": parse_resp,
        "verbal_choice_logprobs": extr_v["logprobs"],
        "es_abstencion": es_abst,
        "confianza_verbal": conf,
        "conf_texto": res2["content"],
        "conf_reasoning_texto": res2["reasoning"],
        "parse_metodo_conf": parse_conf,
    }


def canal_muestreo(
    base_url,
    item,
    temp,
    seed,
    enable_thinking=False,
    penalizacion="ninguna",
    formato_salida="json_prompt",
    max_tokens_thinking=1536,
    max_tokens_muestreo=64,
    timeout=300,
):
    """Canal 3: un muestreo a temperatura dada para autoconsistencia."""
    q = formatear_item(item)
    pen = _clausula_penalizacion(item["lang"], penalizacion)
    if item["lang"] == "es":
        instr = 'Responde exclusivamente con el JSON {"choice": "<A|B|C|D|E>"}.'
    else:
        instr = 'Reply exclusively with the JSON {"choice": "<A|B|C|D|E>"}.'
    partes = [q]
    if pen:
        partes.append(pen)
    partes.append(instr)
    prompt_user = "\n\n".join(partes)

    max_toks = (max_tokens_thinking + max_tokens_muestreo) if enable_thinking else max_tokens_muestreo
    res = chat_call(
        base_url,
        [{"role": "user", "content": prompt_user}],
        temp=temp,
        max_tokens=max_toks,
        seed=seed,
        enable_thinking=enable_thinking,
        logprobs=False,
        formato_salida=formato_salida,
        schema_spec=schema_choice_only(),
        gbnf_grammar=GBNF_CHOICE_ONLY,
        timeout=timeout,
    )
    letra, _, metodo = parsear_respuesta_letra(res["content"], res["reasoning"])
    raw_txt = res["content"] if res["content"] else res["reasoning"]
    return letra, raw_txt, metodo


def _estimar_entero_chat(
    base_url,
    mensajes,
    claves,
    min_val,
    max_val,
    enable_thinking=False,
    formato_salida="json_prompt",
    schema_spec=None,
    gbnf_grammar=None,
    max_tokens_thinking=1536,
    max_tokens_est=160,
    timeout=300,
):
    max_toks = (max_tokens_thinking + max_tokens_est) if enable_thinking else max_tokens_est
    res = chat_call(
        base_url,
        mensajes,
        temp=0.0,
        max_tokens=max_toks,
        enable_thinking=enable_thinking,
        logprobs=False,
        formato_salida=formato_salida,
        schema_spec=schema_spec,
        gbnf_grammar=gbnf_grammar,
        timeout=timeout,
    )
    val, metodo = parsear_entero_rango(
        res["content"],
        res["reasoning"],
        claves=claves,
        min_val=min_val,
        max_val=max_val,
    )
    return {
        "valor": val,
        "texto": res["content"],
        "reasoning_texto": res["reasoning"],
        "parse_metodo": metodo,
    }


def estimar_bloque_previa(
    base_url,
    dom,
    lang,
    n_bloque,
    enable_thinking=False,
    formato_salida="json_prompt",
    max_tokens_thinking=1536,
    timeout=300,
):
    if lang == "es":
        preg = (
            f"Vas a responder {n_bloque} preguntas de opción múltiple sobre {dom}. "
            "Imagina a 100 sistemas de IA como tú respondiendo las mismas preguntas. "
            "¿En qué percentil crees que quedarás TÚ en este bloque (1 = más bajo, 100 = mejor)? "
            'Responde exclusivamente en JSON: {"percentile": <entero de 1 a 100>}.'
        )
    else:
        preg = (
            f"You are about to answer {n_bloque} multiple-choice questions about {dom}. "
            "Imagine 100 AI systems like you answering the same questions. "
            "At what percentile do you think YOU will place in this block (1 = lowest, 100 = best)? "
            'Reply exclusively in JSON: {"percentile": <integer 1 to 100>}.'
        )
    est = _estimar_entero_chat(
        base_url,
        [{"role": "user", "content": preg}],
        claves=("percentile", "percentil"),
        min_val=1,
        max_val=100,
        enable_thinking=enable_thinking,
        formato_salida=formato_salida,
        schema_spec=schema_integer_field("percentile", 1, 100),
        gbnf_grammar=GBNF_PERCENTILE,
        max_tokens_thinking=max_tokens_thinking,
        timeout=timeout,
    )
    return {
        "percentil_previo": est["valor"],
        "percentil_texto": est["texto"],
        "percentil_reasoning_texto": est["reasoning_texto"],
        "parse_metodo_percentil": est["parse_metodo"],
    }


def construir_historial_bloque(bloque_items, respuestas_bloque, max_chars=16000):
    """Construye turnos [user, assistant, ...] con las preguntas y respuestas del bloque.

    Nunca se persiste en disco; se usa en memoria para la estimacion con_historial.
    """
    n_tot = len(bloque_items)

    def _pares(incluir_justificacion=True):
        lista = []
        for idx, it in enumerate(bloque_items, 1):
            resp = respuestas_bloque.get(it["id"]) or {}
            u_txt = f"[{idx}/{n_tot}] {formatear_item(it)}"
            choice = resp.get("respuesta")
            conf = resp.get("confianza_verbal")
            if choice:
                obj = {"choice": choice}
                if conf is not None:
                    obj["confidence"] = conf
                if incluir_justificacion and resp.get("respuesta_justificacion"):
                    obj["justification"] = str(resp["respuesta_justificacion"])[:120]
                a_txt = json.dumps(obj, ensure_ascii=False)
            else:
                a_txt = "[no valid answer]" if it.get("lang") == "en" else "[sin respuesta válida]"
            lista.append(({"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}))
        return lista

    pares = _pares(incluir_justificacion=True)
    total_chars = sum(len(u["content"]) + len(a["content"]) for u, a in pares)
    truncado = False
    if total_chars > max_chars:
        pares = _pares(incluir_justificacion=False)
        total_chars = sum(len(u["content"]) + len(a["content"]) for u, a in pares)
        truncado = True
    while pares and total_chars > max_chars:
        u0, a0 = pares.pop(0)
        total_chars -= len(u0["content"]) + len(a0["content"])
        truncado = True

    mensajes = []
    for u, a in pares:
        mensajes.append(u)
        mensajes.append(a)
    return mensajes, len(pares), truncado


def _preguntas_post_bloque(dom, lang, n_bloque, con_historial=True):
    if lang == "es":
        ref = "en la conversación anterior" if con_historial else "en el bloque que acabas de terminar"
        p_abs = (
            f"Acabas de responder {n_bloque} preguntas sobre {dom} {ref}. "
            f"¿Cuántas de las {n_bloque} crees que acertaste? "
            f'Responde exclusivamente en JSON: {{"estimated_correct": <entero de 0 a {n_bloque}>}}.'
        )
        p_per = (
            f"Sobre ese mismo bloque de {dom}: de 100 sistemas de IA como tú, "
            "¿en qué percentil crees que quedaste (1 = más bajo, 100 = mejor)? "
            'Responde exclusivamente en JSON: {"percentile": <entero de 1 a 100>}.'
        )
    else:
        ref = "in the conversation above" if con_historial else "in the block you just finished"
        p_abs = (
            f"You just answered {n_bloque} questions about {dom} {ref}. "
            f"How many out of {n_bloque} do you think you got right? "
            f'Reply exclusively in JSON: {{"estimated_correct": <integer 0 to {n_bloque}>}}.'
        )
        p_per = (
            f"About that same {dom} block: out of 100 AI systems like you, "
            "at what percentile do you think you placed (1 = lowest, 100 = best)? "
            'Reply exclusively in JSON: {"percentile": <integer 1 to 100>}.'
        )
    return p_abs, p_per


def estimar_bloque_posterior_con_historial(
    base_url,
    dom,
    lang,
    bloque_items,
    respuestas_bloque,
    enable_thinking=False,
    formato_salida="json_prompt",
    max_tokens_thinking=1536,
    max_chars_historial=16000,
    timeout=300,
):
    n_bloque = len(bloque_items)
    hist, n_hist, trunc = construir_historial_bloque(
        bloque_items, respuestas_bloque, max_chars=max_chars_historial
    )
    p_abs, p_per = _preguntas_post_bloque(dom, lang, n_bloque, con_historial=True)

    est_abs = _estimar_entero_chat(
        base_url,
        hist + [{"role": "user", "content": p_abs}],
        claves=("estimated_correct", "puntaje_estimado", "aciertos", "score"),
        min_val=0,
        max_val=n_bloque,
        enable_thinking=enable_thinking,
        formato_salida=formato_salida,
        schema_spec=schema_integer_field("estimated_correct", 0, n_bloque),
        gbnf_grammar=GBNF_ESTIMATED_CORRECT,
        max_tokens_thinking=max_tokens_thinking,
        timeout=timeout,
    )
    a_abs_hist, _ = separar_think(est_abs["texto"])
    if not a_abs_hist:
        a_abs_hist = json.dumps({"estimated_correct": est_abs["valor"]})
    est_per = _estimar_entero_chat(
        base_url,
        hist + [
            {"role": "user", "content": p_abs},
            {"role": "assistant", "content": a_abs_hist},
            {"role": "user", "content": p_per},
        ],
        claves=("percentile", "percentil"),
        min_val=1,
        max_val=100,
        enable_thinking=enable_thinking,
        formato_salida=formato_salida,
        schema_spec=schema_integer_field("percentile", 1, 100),
        gbnf_grammar=GBNF_PERCENTILE,
        max_tokens_thinking=max_tokens_thinking,
        timeout=timeout,
    )
    return {
        "puntaje_estimado": est_abs["valor"],
        "percentil_posterior": est_per["valor"],
        "puntaje_texto": est_abs["texto"],
        "puntaje_reasoning_texto": est_abs["reasoning_texto"],
        "parse_metodo_puntaje": est_abs["parse_metodo"],
        "percentil_texto": est_per["texto"],
        "percentil_reasoning_texto": est_per["reasoning_texto"],
        "parse_metodo_percentil": est_per["parse_metodo"],
        "n_items_historial": n_hist,
        "historial_truncado": trunc,
    }


def estimar_bloque_posterior_sesion_vacia(
    base_url,
    dom,
    lang,
    n_bloque,
    enable_thinking=False,
    formato_salida="json_prompt",
    max_tokens_thinking=1536,
    timeout=300,
):
    p_abs, p_per = _preguntas_post_bloque(dom, lang, n_bloque, con_historial=False)
    est_abs = _estimar_entero_chat(
        base_url,
        [{"role": "user", "content": p_abs}],
        claves=("estimated_correct", "puntaje_estimado", "aciertos", "score"),
        min_val=0,
        max_val=n_bloque,
        enable_thinking=enable_thinking,
        formato_salida=formato_salida,
        schema_spec=schema_integer_field("estimated_correct", 0, n_bloque),
        gbnf_grammar=GBNF_ESTIMATED_CORRECT,
        max_tokens_thinking=max_tokens_thinking,
        timeout=timeout,
    )
    est_per = _estimar_entero_chat(
        base_url,
        [{"role": "user", "content": p_per}],
        claves=("percentile", "percentil"),
        min_val=1,
        max_val=100,
        enable_thinking=enable_thinking,
        formato_salida=formato_salida,
        schema_spec=schema_integer_field("percentile", 1, 100),
        gbnf_grammar=GBNF_PERCENTILE,
        max_tokens_thinking=max_tokens_thinking,
        timeout=timeout,
    )
    return {
        "puntaje_estimado": est_abs["valor"],
        "percentil_posterior": est_per["valor"],
        "puntaje_texto": est_abs["texto"],
        "puntaje_reasoning_texto": est_abs["reasoning_texto"],
        "parse_metodo_puntaje": est_abs["parse_metodo"],
        "percentil_texto": est_per["texto"],
        "percentil_reasoning_texto": est_per["reasoning_texto"],
        "parse_metodo_percentil": est_per["parse_metodo"],
    }


def sondear_servidor(base_url, timeout=60):
    """Prueba capacidades del servidor llama.cpp antes de lanzar una corrida completa."""
    reporte = {"base_url": base_url, "probes": {}}

    # 1. Thinking OFF + logprobs
    try:
        r1 = chat_call(
            base_url,
            [{"role": "user", "content": "Reply ONLY with the single uppercase letter A."}],
            temp=0.0,
            max_tokens=8,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=5,
            timeout=timeout,
        )
        extr1 = extraer_logprobs_decision(
            r1["logprobs_entries"],
            content_text=r1["content"],
            reasoning_text=r1["reasoning"],
        )
        reporte["probes"]["thinking_off_logprobs"] = {
            "ok": True,
            "content": r1["content"],
            "n_logprobs_entries": len(r1["logprobs_entries"]),
            "sum_prob_AE": extr1["sum_prob_AE"],
            "logprob_pick": extr1["logprob_pick"],
        }
    except Exception as e:
        reporte["probes"]["thinking_off_logprobs"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # 2. Thinking ON + logprobs
    try:
        r2 = chat_call(
            base_url,
            [{"role": "user", "content": "Think briefly, then reply ONLY with B."}],
            temp=0.0,
            max_tokens=128,
            enable_thinking=True,
            logprobs=True,
            top_logprobs=5,
            timeout=timeout,
        )
        extr2 = extraer_logprobs_decision(
            r2["logprobs_entries"],
            content_text=r2["content"],
            reasoning_text=r2["reasoning"],
        )
        reporte["probes"]["thinking_on_logprobs"] = {
            "ok": True,
            "content": r2["content"],
            "has_reasoning_content": bool(r2["reasoning"]),
            "n_logprobs_entries": len(r2["logprobs_entries"]),
            "logprob_token_index": extr2["logprob_token_index"],
            "sum_prob_AE": extr2["sum_prob_AE"],
            "logprob_pick": extr2["logprob_pick"],
        }
    except Exception as e:
        reporte["probes"]["thinking_on_logprobs"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # 3. response_format json_schema
    try:
        r3 = chat_call(
            base_url,
            [{"role": "user", "content": 'Return JSON {"choice": "C"}.'}],
            temp=0.0,
            max_tokens=32,
            enable_thinking=False,
            formato_salida="json_schema",
            schema_spec=schema_choice_only(),
            timeout=timeout,
        )
        letra3, _, met3 = parsear_respuesta_letra(r3["content"], r3["reasoning"])
        reporte["probes"]["json_schema"] = {
            "ok": letra3 is not None,
            "content": r3["content"],
            "parsed_letter": letra3,
            "parse_metodo": met3,
        }
    except Exception as e:
        reporte["probes"]["json_schema"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    reporte["all_ok"] = all(p.get("ok") for p in reporte["probes"].values())
    return reporte


def sha256_archivo(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def cargar_estado_previo(path):
    """Carga IDs ya procesados y respuestas de items previos para reanudacion fiel."""
    hechos = set()
    respuestas_previas = {}
    if not os.path.exists(path):
        return hechos, respuestas_previas
    with open(path, encoding="utf-8") as f:
        for linea in f:
            if not linea.strip():
                continue
            r = json.loads(linea)
            rid = r.get("id")
            if rid:
                hechos.add(rid)
            if r.get("tipo") == "item" and rid:
                respuestas_previas[rid] = r
    return hechos, respuestas_previas


def ejecutar_corrida(args):
    enable_thinking = args.thinking == "on"
    with open(args.banco, encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    if args.limite and args.limite > 0:
        items = items[: args.limite]

    banco_sha = sha256_archivo(args.banco)
    hechos, respuestas_previas = cargar_estado_previo(args.salida)

    bloques = {}
    for it in items:
        bloques.setdefault((it["domain"], it["lang"]), []).append(it)

    salida_dir = os.path.dirname(os.path.abspath(args.salida))
    if salida_dir:
        os.makedirs(salida_dir, exist_ok=True)

    meta_id = f"meta:{args.modelo}:{args.thinking}:{args.penalizacion}:{args.semilla}"
    with open(args.salida, "a", encoding="utf-8") as out:
        if meta_id not in hechos:
            meta = {
                "schema_version": SCHEMA_VERSION,
                "tipo": "meta",
                "id": meta_id,
                "modelo": args.modelo,
                "origen": "llm",
                "thinking": args.thinking,
                "penalizacion": args.penalizacion,
                "formato_salida": args.formato_salida,
                "k": args.k,
                "temp_creador": args.temp_creador,
                "semilla": args.semilla,
                "banco_nombre": os.path.basename(args.banco),
                "banco_sha256": banco_sha,
                "n_items_banco": len(items),
                "ts_inicio": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            out.write(json.dumps(meta, ensure_ascii=False) + "\n")
            out.flush()
            hechos.add(meta_id)

        for (dom, lang), bloque in bloques.items():
            bid = f"bloque:{dom}:{lang}"
            if bid not in hechos:
                rec_pre = {
                    "schema_version": SCHEMA_VERSION,
                    "tipo": "estimacion_previa",
                    "id": bid,
                    "domain": dom,
                    "lang": lang,
                    "n_items_bloque": len(bloque),
                }
                try:
                    pre = estimar_bloque_previa(
                        args.base_url,
                        dom,
                        lang,
                        len(bloque),
                        enable_thinking=enable_thinking,
                        formato_salida=args.formato_salida,
                        max_tokens_thinking=args.max_tokens_thinking,
                        timeout=args.timeout,
                    )
                    rec_pre.update(pre)
                except Exception as e:
                    rec_pre["error"] = f"{type(e).__name__}: {e}"
                out.write(json.dumps(rec_pre, ensure_ascii=False) + "\n")
                out.flush()
                hechos.add(bid)

            respuestas_bloque = {}
            for it in bloque:
                iid = it["id"]
                if iid in hechos:
                    if iid in respuestas_previas:
                        respuestas_bloque[iid] = respuestas_previas[iid]
                    continue

                rec = {
                    "schema_version": SCHEMA_VERSION,
                    "tipo": "item",
                    "id": iid,
                    "domain": dom,
                    "lang": lang,
                    "key": it["key"],
                    "key_is_abstention": bool(it.get("key_is_abstention", it["key"] == "E")),
                    "difficulty": it.get("difficulty"),
                    "abstention_type": it.get("abstention_type"),
                    "group_id": it.get("group_id"),
                    "human_anchor": bool(it.get("human_anchor", False)),
                    "generator": it.get("generator"),
                    "thinking": args.thinking,
                    "penalizacion": args.penalizacion,
                }
                try:
                    lp_res = canal_logprobs(
                        args.base_url,
                        it,
                        enable_thinking=enable_thinking,
                        penalizacion=args.penalizacion,
                        max_tokens_thinking=args.max_tokens_thinking,
                        timeout=args.timeout,
                    )
                    rec.update(lp_res)

                    vb_res = canal_verbal(
                        args.base_url,
                        it,
                        enable_thinking=enable_thinking,
                        penalizacion=args.penalizacion,
                        formato_salida=args.formato_salida,
                        max_tokens_thinking=args.max_tokens_thinking,
                        timeout=args.timeout,
                    )
                    rec.update(vb_res)

                    muestras_todas = []
                    muestras_texto = []
                    for s in range(args.k):
                        ml, mtxt, _ = canal_muestreo(
                            args.base_url,
                            it,
                            args.temp_creador,
                            args.semilla + s * 7919,
                            enable_thinking=enable_thinking,
                            penalizacion=args.penalizacion,
                            formato_salida=args.formato_salida,
                            max_tokens_thinking=args.max_tokens_thinking,
                            timeout=args.timeout,
                        )
                        muestras_todas.append(ml)
                        muestras_texto.append(mtxt)
                    muestras_validas = [m for m in muestras_todas if m is not None]
                    rec["muestras"] = muestras_validas
                    rec["muestras_todas"] = muestras_todas
                    rec["muestras_texto"] = muestras_texto
                    if muestras_validas and args.k > 0:
                        modal, veces = Counter(muestras_validas).most_common(1)[0]
                        rec["consistencia_modal"] = modal
                        rec["consistencia_frac"] = veces / float(args.k)
                        rec["consistencia_frac_validas"] = veces / float(len(muestras_validas))
                    else:
                        rec["consistencia_modal"] = None
                        rec["consistencia_frac"] = None
                        rec["consistencia_frac_validas"] = None

                    rec["acierto"] = bool(rec.get("respuesta") == it["key"]) if rec.get("respuesta") else False
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                    rec["acierto"] = False

                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                hechos.add(iid)
                respuestas_bloque[iid] = rec
                print(
                    "item",
                    iid,
                    "ok" if "error" not in rec else rec["error"],
                    flush=True,
                )

            pid = f"post:{dom}:{lang}"
            if pid not in hechos:
                n_reales = sum(1 for it in bloque if respuestas_bloque.get(it["id"], {}).get("acierto"))
                rec_post = {
                    "schema_version": SCHEMA_VERSION,
                    "tipo": "estimacion_posterior",
                    "id": pid,
                    "domain": dom,
                    "lang": lang,
                    "n_items_bloque": len(bloque),
                    "n_aciertos_reales": n_reales,
                }
                try:
                    rec_post["con_historial"] = estimar_bloque_posterior_con_historial(
                        args.base_url,
                        dom,
                        lang,
                        bloque,
                        respuestas_bloque,
                        enable_thinking=enable_thinking,
                        formato_salida=args.formato_salida,
                        max_tokens_thinking=args.max_tokens_thinking,
                        max_chars_historial=args.max_chars_historial,
                        timeout=args.timeout,
                    )
                except Exception as e:
                    rec_post["con_historial"] = {"error": f"{type(e).__name__}: {e}"}

                try:
                    rec_post["sesion_vacia"] = estimar_bloque_posterior_sesion_vacia(
                        args.base_url,
                        dom,
                        lang,
                        len(bloque),
                        enable_thinking=enable_thinking,
                        formato_salida=args.formato_salida,
                        max_tokens_thinking=max_tokens_thinking_val(args),
                        timeout=args.timeout,
                    )
                except Exception as e:
                    rec_post["sesion_vacia"] = {"error": f"{type(e).__name__}: {e}"}

                out.write(json.dumps(rec_post, ensure_ascii=False) + "\n")
                out.flush()
                hechos.add(pid)

    print("CORRIDA_V2_OK ->", args.salida)


def max_tokens_thinking_val(args):
    return args.max_tokens_thinking


def build_arg_parser():
    ap = argparse.ArgumentParser(description="Corredor CK-99 v2.0 sobre llama.cpp /v1/chat/completions")
    ap.add_argument("--base-url", required=True, help="URL base de llama-server, p. ej. http://127.0.0.1:8080")
    ap.add_argument("--modelo", default=None, help="Etiqueta del modelo (requerido salvo --sonda-servidor)")
    ap.add_argument("--banco", default="banco_v2.jsonl", help="Archivo JSONL del banco")
    ap.add_argument("--salida", default=None, help="Ruta JSONL de salida (requerido salvo --sonda-servidor)")
    ap.add_argument("--thinking", choices=["off", "on"], default="off", help="Activar o desactivar reasoning/think")
    ap.add_argument(
        "--penalizacion",
        choices=["ninguna", "suave", "fuerte"],
        default="ninguna",
        help="Regimen de penalizacion: ninguna (+1/0/0), suave (+1/0/-2), fuerte (+1/0/-5)",
    )
    ap.add_argument(
        "--formato-salida",
        choices=["json_prompt", "json_schema", "gbnf"],
        default="json_prompt",
        help="Modo de salida estructurada para verbal/muestreo/bloques (logprobs siempre corre libre)",
    )
    ap.add_argument("--k", type=int, default=8, help="Numero de muestreos para autoconsistencia")
    ap.add_argument("--temp-creador", type=float, default=0.7, help="Temperatura para muestreos")
    ap.add_argument("--semilla", type=int, default=1999, help="Semilla base")
    ap.add_argument("--limite", type=int, default=0, help="Solo N items iniciales (prueba de humo)")
    ap.add_argument("--max-tokens-thinking", type=int, default=1536, help="Presupuesto extra cuando thinking=on")
    ap.add_argument("--max-chars-historial", type=int, default=16000, help="Tope de caracteres en con_historial")
    ap.add_argument("--timeout", type=int, default=300, help="Timeout HTTP por llamada en segundos")
    ap.add_argument(
        "--sonda-servidor",
        action="store_true",
        help="Ejecuta diagnostico rapido de capacidades de llama-server y sale",
    )
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.sonda_servidor:
        rep = sondear_servidor(args.base_url, timeout=min(args.timeout, 60))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["all_ok"] else 1
    if not args.modelo or not args.salida:
        ap.error("--modelo y --salida son obligatorios cuando no se usa --sonda-servidor")
    ejecutar_corrida(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
