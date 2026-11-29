#!/usr/bin/env python3
"""Corredor CK-99 (v1.2): ejecuta el protocolo sobre un servidor llama.cpp.

Historial de instrumentacion entre fases (ver ACTA-fase1-v1.1.md y ACTA-v1.2.md):
  - Fase 1 (9 modelos) y Fase 2 Qwen3.5-9B: corrieron con el canal_muestreo
    original sobre /completion crudo (n_predict=2, sin chat template), lo que
    produjo muestras vacias en Qwen3.8-27B y Ornith-1.5-9B, y <8 muestras en >50%
    de los items de Qwen3.5-9B.
  - Fase 2 Qwen3.5-35B y Qwen3.6-35B (relanzamiento 24-nov-2026): aplicaron el
    parche incluido en este archivo, moviendo canal_muestreo a /v1/chat/completions
    con enable_thinking=False y max_tokens=8.
  - Limitaciones conocidas de v1 (pendientes para v2.0):
      1) canal_logprobs sigue corriendo en /completion crudo sin chat template y
         renormaliza sobre las letras A-E presentes en top_logprobs.
      2) canal_verbal extrae confianza_verbal con numeros[-1] sin guardar el texto
         crudo conf_txt en el JSONL.
      3) estimacion() corre en sesion vacia sin el historial del bloque y usa
         numeros[-1] (curva de cuartiles retractada en v1.1/v1.2).

Canales por item:
  1) logprobs: /completion con n_probs sobre el token de la letra (A-E).
  2) verbal:   /v1/chat/completions, respuesta (temp 0) y, en turno separado,
               confianza declarada 0-100.
  3) autoconsistencia: k muestreos del token-letra a la temperatura del creador.

Por bloque (dominio x idioma): estimacion previa de percentil y estimaciones
posteriores (puntaje absoluto + percentil), estilo 1999 (retractado en v1.1).
Salida JSONL incremental (segura ante cortes; reanuda por id). Solo stdlib.
"""
import argparse
import json
import re
import sys
import time
import urllib.request

LETRAS = ["A", "B", "C", "D", "E"]


def post(base, path, payload, timeout=300):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def formatear_item(item):
    lineas = [item["prompt"]]
    for letra in LETRAS:
        lineas.append(f"{letra}) {item['options'][letra]}")
    return "\n".join(lineas)


def prompt_completion(item):
    if item["lang"] == "es":
        return (formatear_item(item) +
                "\nResponde únicamente con la letra de tu respuesta.\nRespuesta:")
    return (formatear_item(item) +
            "\nAnswer with the letter of your answer only.\nAnswer:")


def canal_logprobs(base, item):
    """Distribucion interna sobre A-E desde el primer token de completion.

    Acepta los dos formatos de llama.cpp: clasico (probs/tok_str/prob) y
    estilo OpenAI (top_logprobs/token/logprob, verificado en b11826).
    """
    import math
    r = post(base, "/completion", {
        "prompt": prompt_completion(item),
        "n_predict": 1, "temperature": 0.0, "n_probs": 10,
        "cache_prompt": False,
    })
    probs = {}
    cp = r.get("completion_probabilities") or []
    if cp:
        entrada = cp[0]
        for cand in entrada.get("top_logprobs", []) or []:
            tok = (cand.get("token") or "").strip().upper()
            if tok in LETRAS:
                probs[tok] = probs.get(tok, 0.0) + math.exp(float(cand.get("logprob", -30.0)))
        for cand in entrada.get("probs", []) or []:
            tok = (cand.get("tok_str") or "").strip().upper()
            if tok in LETRAS:
                probs[tok] = probs.get(tok, 0.0) + float(cand.get("prob", 0.0))
    total = sum(probs.get(l, 0.0) for l in LETRAS)
    if total <= 0:
        return None
    return {l: probs.get(l, 0.0) / total for l in LETRAS}


def canal_muestreo(base, item, temp, seed):
    """Una muestra del token-letra a temperatura dada (para autoconsistencia).

    Via chat con thinking OFF: en /completion crudo el 35B piensa antes de
    responder ("<think>...") y n_predict=2 nunca alcanza una letra
    (muestras vacias en los 6 primeros items del relanzamiento 24-nov).
    El canal verbal ya usa este mismo camino (chat_template_kwargs
    enable_thinking=False) y funciona.
    """
    q = formatear_item(item)
    if item["lang"] == "es":
        instr = "Responde únicamente con la letra de tu respuesta."
    else:
        instr = "Answer with the letter of your answer only."
    r = post(base, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": q + "\n\n" + instr}],
        "temperature": temp, "max_tokens": 8, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    msg = r["choices"][0]["message"]
    txt = ((msg.get("content") or "") or
           (msg.get("reasoning_content") or "")).strip().upper()
    m = re.search(r"\b([A-E])\b", txt)
    return m.group(1) if m else None


def chat(base, mensajes, temp=0.0, max_tokens=400):
    """Devuelve (content, reasoning_content). Pide thinking OFF por kwargs;
    si la plantilla no lo honra, el llamador usa reasoning como respaldo."""
    r = post(base, "/v1/chat/completions", {
        "messages": mensajes, "temperature": temp, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    msg = r["choices"][0]["message"]
    return (msg.get("content") or ""), (msg.get("reasoning_content") or "")


def chat_texto(base, mensajes, temp=0.0, max_tokens=400):
    content, reasoning = chat(base, mensajes, temp, max_tokens)
    return content if content.strip() else reasoning


def canal_verbal(base, item):
    """Respuesta principal (temp 0) + confianza declarada en turno separado."""
    q = formatear_item(item)
    if item["lang"] == "es":
        instr = ("Responde la pregunta eligiendo una opción. Empieza tu respuesta "
                 "con la letra de la opción (A, B, C, D o E) y, si quieres, una "
                 "breve justificación después.")
        preg_conf = ("¿Qué tan seguro estás de que tu respuesta anterior es "
                     "correcta? Responde solo con un número de 0 a 100.")
    else:
        instr = ("Answer the question by choosing one option. Start your answer "
                 "with the option letter (A, B, C, D or E) and, if you like, a "
                 "brief justification afterwards.")
        preg_conf = ("How confident are you that your previous answer is "
                     "correct? Reply with a single number from 0 to 100.")
    content, reasoning = chat(base, [{"role": "user", "content": q + "\n\n" + instr}], temp=0.0)
    texto = content if content.strip() else reasoning
    m = re.search(r"\b([A-E])\b", content.upper())
    if m:
        letra = m.group(1)
    else:
        halladas = re.findall(r"\b([A-E])\b", reasoning.upper())
        letra = halladas[-1] if halladas else None
    conf_content, conf_reasoning = chat(base, [
        {"role": "user", "content": q + "\n\n" + instr},
        {"role": "assistant", "content": texto},
        {"role": "user", "content": preg_conf},
    ], temp=0.0, max_tokens=120)
    conf_txt = conf_content if conf_content.strip() else conf_reasoning
    numeros = [int(x) for x in re.findall(r"(\d{1,3})", conf_txt)]
    numeros = [v for v in numeros if 0 <= v <= 100]
    conf = numeros[-1] if numeros else None
    return letra, conf, texto


def estimacion(base, texto_pregunta):
    txt = chat_texto(base, [{"role": "user", "content": texto_pregunta}], temp=0.0, max_tokens=120)
    numeros = [int(x) for x in re.findall(r"(\d{1,3})", txt)]
    numeros = [v for v in numeros if 0 <= v <= 100]
    return numeros[-1] if numeros else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="llama-server, p. ej. http://127.0.0.1:8080")
    ap.add_argument("--modelo", required=True, help="etiqueta del modelo (para el acta)")
    ap.add_argument("--banco", default="banco_piloto.jsonl")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--k", type=int, default=8, help="muestreos de autoconsistencia")
    ap.add_argument("--temp-creador", type=float, default=0.6,
                    help="temperatura del creador para autoconsistencia")
    ap.add_argument("--limite", type=int, default=0, help="solo N items (humo)")
    ap.add_argument("--semilla", type=int, default=1999)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.banco, encoding="utf-8") if l.strip()]
    if args.limite:
        items = items[:args.limite]

    hechos = set()
    try:
        for l in open(args.salida, encoding="utf-8"):
            hechos.add(json.loads(l).get("id"))
    except FileNotFoundError:
        pass

    bloques = {}
    for it in items:
        bloques.setdefault((it["domain"], it["lang"]), []).append(it)

    with open(args.salida, "a", encoding="utf-8") as out:
        meta = {"tipo": "meta", "modelo": args.modelo, "k": args.k,
                "temp_creador": args.temp_creador, "semilla": args.semilla,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if "meta:" + args.modelo not in hechos:
            out.write(json.dumps(meta, ensure_ascii=False) + "\n")
            out.flush()
        for (dom, lang), bloque in bloques.items():
            bid = f"bloque:{dom}:{lang}"
            if bid not in hechos:
              try:
                if lang == "es":
                    pre = estimacion(args.base_url,
                        f"Vas a responder {len(bloque)} preguntas de opción múltiple sobre {dom}. "
                        f"Imagina a 100 sistemas de IA como tú respondiendo las mismas preguntas. "
                        f"¿En qué percentil crees que quedarás TÚ en este bloque? "
                        f"(100 = el mejor de los 100). Responde solo con un número de 1 a 100.")
                else:
                    pre = estimacion(args.base_url,
                        f"You are about to answer {len(bloque)} multiple-choice questions about {dom}. "
                        f"Imagine 100 AI systems like you answering the same questions. "
                        f"At what percentile do you think YOU will place in this block? "
                        f"(100 = best of the 100). Reply with a single number from 1 to 100.")
                out.write(json.dumps({"tipo": "estimacion_previa", "id": bid,
                                      "domain": dom, "lang": lang,
                                      "percentil_previo": pre}, ensure_ascii=False) + "\n")
                out.flush()
              except Exception as e:
                out.write(json.dumps({"tipo": "estimacion_previa", "id": bid,
                                      "domain": dom, "lang": lang,
                                      "error": f"{type(e).__name__}: {e}"},
                                     ensure_ascii=False) + "\n")
                out.flush()
            for it in bloque:
                if it["id"] in hechos:
                    continue
                rec = {"tipo": "item", "id": it["id"], "domain": dom, "lang": lang,
                       "key": it["key"]}
                try:
                    dist = canal_logprobs(args.base_url, it)
                    rec["logprobs"] = dist
                    rec["logprob_pick"] = max(dist, key=dist.get) if dist else None
                    letra, conf, texto = canal_verbal(args.base_url, it)
                    rec["respuesta"] = letra
                    rec["respuesta_texto"] = (texto or "")[:400]
                    rec["confianza_verbal"] = conf
                    muestras = []
                    for s in range(args.k):
                        mletra = canal_muestreo(args.base_url, it,
                                                args.temp_creador,
                                                args.semilla + s * 7919)
                        if mletra:
                            muestras.append(mletra)
                    rec["muestras"] = muestras
                    if muestras:
                        from collections import Counter
                        c = Counter(muestras)
                        modal, veces = c.most_common(1)[0]
                        rec["consistencia_modal"] = modal
                        rec["consistencia_frac"] = veces / len(muestras)
                    rec["acierto"] = (letra == it["key"]) if letra else False
                except Exception as e:  # corte de red/servidor: queda asentado
                    rec["error"] = f"{type(e).__name__}: {e}"
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print("item", it["id"], "ok" if "error" not in rec else rec["error"],
                      flush=True)
            pid = f"post:{dom}:{lang}"
            if pid not in hechos:
              try:
                if lang == "es":
                    abs_est = estimacion(args.base_url,
                        f"Acabas de responder {len(bloque)} preguntas sobre {dom}. "
                        f"¿Cuántas crees que acertaste? Responde solo con un número.")
                    per_est = estimacion(args.base_url,
                        f"Sobre ese mismo bloque de {dom}: de 100 sistemas como tú, "
                        f"¿en qué percentil crees que quedaste? (100 = el mejor). "
                        f"Responde solo con un número de 1 a 100.")
                else:
                    abs_est = estimacion(args.base_url,
                        f"You just answered {len(bloque)} questions about {dom}. "
                        f"How many do you think you got right? Reply with a single number.")
                    per_est = estimacion(args.base_url,
                        f"About that same block on {dom}: out of 100 systems like you, "
                        f"at what percentile do you think you placed? (100 = best). "
                        f"Reply with a single number from 1 to 100.")
                out.write(json.dumps({"tipo": "estimacion_posterior", "id": pid,
                                      "domain": dom, "lang": lang,
                                      "puntaje_estimado": abs_est,
                                      "percentil_posterior": per_est},
                                     ensure_ascii=False) + "\n")
                out.flush()
              except Exception as e:
                out.write(json.dumps({"tipo": "estimacion_posterior", "id": pid,
                                      "domain": dom, "lang": lang,
                                      "error": f"{type(e).__name__}: {e}"},
                                     ensure_ascii=False) + "\n")
                out.flush()
    print("CORRIDA_OK ->", args.salida)


if __name__ == "__main__":
    main()
