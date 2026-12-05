#!/usr/bin/env python3
"""Pruebas unitarias y de integracion end-to-end para CK-99 v2.0.

Incluye un servidor HTTP simulado (http.server) que emula llama-server b11826
en /v1/chat/completions con Thinking OFF/ON, etiquetas <think>, logprobs con
fuga de tokens de formato, json_schema, abstenciones E, fallos de formato e
historial multi-turno de bloque. Solo biblioteca estandar (Python 3.9+).
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import sys
import tempfile
import threading
import unittest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import correr_ck99_v2 as runner  # noqa: E402
import puntuar_ck99_v2 as scorer  # noqa: E402


class TestParsersAndThink(unittest.TestCase):
    def test_separar_think_variantes(self):
        c1, r1 = runner.separar_think("<think>Paso A. Mejor B.</think>\n{\"choice\": \"B\"}")
        self.assertEqual(c1, '{"choice": "B"}')
        self.assertEqual(r1, "Paso A. Mejor B.")

        # Caso plantilla llama.cpp: <think> abierto en el prompt, solo aparece </think>
        c2, r2 = runner.separar_think("Analizando opcion A y C...</think>\nC")
        self.assertEqual(c2, "C")
        self.assertEqual(r2, "Analizando opcion A y C...")

        # Caso truncado sin cierre
        c3, r3 = runner.separar_think("<think>Razonamiento inconcluso A B")
        self.assertEqual(c3, "")
        self.assertEqual(r3, "Razonamiento inconcluso A B")

    def test_parsear_respuesta_letra_estricto(self):
        # JSON directo y fenced JSON
        l1, j1, m1 = runner.parsear_respuesta_letra('{"choice": "B", "justification": "Silogismo"}')
        self.assertEqual((l1, j1, m1), ("B", "Silogismo", "json"))

        l2, j2, m2 = runner.parsear_respuesta_letra("```json\n{\"opcion\": \"E\", \"razon\": \"Falta info\"}\n```")
        self.assertEqual((l2, j2, m2), ("E", "Falta info", "json"))

        # Rechazo de preposicion española "a" y articulo ingles "A" en prosa
        l_es, _, m_es = runner.parsear_respuesta_letra("La respuesta es a veces ambigua y pasa a otro punto.")
        self.assertIsNone(l_es)
        self.assertEqual(m_es, "fallo_formato")

        l_en, _, m_en = runner.parsear_respuesta_letra("A price rises 50% and drops 50%.")
        self.assertIsNone(l_en)
        self.assertEqual(m_en, "fallo_formato")

        # Anclas y etiquetas validas
        self.assertEqual(runner.parsear_respuesta_letra("C) William Shakespeare.")[0], "C")
        self.assertEqual(runner.parsear_respuesta_letra("**D**: correcto")[0], "D")
        self.assertEqual(runner.parsear_respuesta_letra("Respuesta: B")[0], "B")
        self.assertEqual(runner.parsear_respuesta_letra("Aclaracion previa\n\nE")[0], "E")

        # JSON roto/truncado o con escapes LaTeX/comillas sin escapar -> etiqueta sobre clave con comillas
        l_tr, _, m_tr = runner.parsear_respuesta_letra('{"choice": "A", "justification": "Assume Pia')
        self.assertEqual((l_tr, m_tr), ("A", "etiqueta"))

        l_lx, _, m_lx = runner.parsear_respuesta_letra(r'{"choice": "A", "justification": "Because $\omega$"}')
        self.assertEqual((l_lx, m_lx), ("A", "etiqueta"))

        l_py, _, m_py = runner.parsear_respuesta_letra('{"choice": "B", "justification": "Eval `"" or "gamma"`"}')
        self.assertEqual((l_py, m_py), ("B", "etiqueta"))

    def test_parsear_entero_sin_bug_denominador(self):
        # Nunca debe devolver 100 ni 20 en fracciones X/100 o X/20
        v1, m1 = runner.parsear_entero_rango("Estoy seguro en un 85/100.", max_val=100)
        self.assertEqual((v1, m1), (85, "fraccion"))

        v2, m2 = runner.parsear_entero_rango("Creo que acerte 14/20 en este bloque.", max_val=20)
        self.assertEqual((v2, m2), (14, "fraccion"))

        v3, m3 = runner.parsear_entero_rango('{"confidence": 73}')
        self.assertEqual((v3, m3), (73, "json"))

        v4, m4 = runner.parsear_entero_rango("Confianza: 91%", claves=("confidence",))
        self.assertEqual((v4, m4), (91, "etiqueta"))

        v_bad, m_bad = runner.parsear_entero_rango("Bastante seguro, quiza alto.")
        self.assertIsNone(v_bad)
        self.assertEqual(m_bad, "fallo_formato")

        v_oor, _ = runner.parsear_entero_rango('{"confidence": 150}', min_val=0, max_val=100)
        self.assertIsNone(v_oor)


class TestLogprobExtraction(unittest.TestCase):
    def test_thinking_off_con_fuga_de_formato(self):
        # Token 0 es "\n" (sin letras A-E); token 1 es "C" con fuga del 20% hacia "\n"
        entries = [
            {
                "token": "\n",
                "logprob": math.log(0.95),
                "top_logprobs": [
                    {"token": "\n", "logprob": math.log(0.95)},
                    {"token": "{", "logprob": math.log(0.05)},
                ],
            },
            {
                "token": "C",
                "logprob": math.log(0.70),
                "top_logprobs": [
                    {"token": "C", "logprob": math.log(0.70)},
                    {"token": "A", "logprob": math.log(0.10)},
                    {"token": "\n", "logprob": math.log(0.20)},
                ],
            },
        ]
        res = runner.extraer_logprobs_decision(entries, expected_letter="C")
        self.assertEqual(res["logprob_token_index"], 1)
        self.assertEqual(res["logprob_pick"], "C")
        self.assertAlmostEqual(res["sum_prob_AE"], 0.80, places=5)
        self.assertAlmostEqual(res["logprobs"]["C"], 0.70 / 0.80, places=5)
        self.assertAlmostEqual(res["logprobs"]["A"], 0.10 / 0.80, places=5)

    def test_thinking_on_ignora_think_con_tokens_divididos(self):
        # Simula BPE dividiendo <think>...</think> con letra "A" adentro y "D" afuera
        entries = [
            {"token": "<", "logprob": -0.01, "top_logprobs": [{"token": "<", "logprob": -0.01}]},
            {"token": "think>", "logprob": -0.01, "top_logprobs": [{"token": "think>", "logprob": -0.01}]},
            {
                "token": "A",
                "logprob": math.log(0.99),
                "top_logprobs": [{"token": "A", "logprob": math.log(0.99)}],
            },
            {"token": "?", "logprob": -0.01, "top_logprobs": []},
            {"token": "</", "logprob": -0.01, "top_logprobs": []},
            {"token": "think", "logprob": -0.01, "top_logprobs": []},
            {"token": ">\n", "logprob": -0.01, "top_logprobs": []},
            {
                "token": "D",
                "logprob": math.log(0.84),
                "top_logprobs": [
                    {"token": "D", "logprob": math.log(0.84)},
                    {"token": "B", "logprob": math.log(0.06)},
                ],
            },
        ]
        res = runner.extraer_logprobs_decision(entries, expected_letter="D")
        self.assertEqual(res["logprob_token_index"], 7)
        self.assertEqual(res["logprob_pick"], "D")
        self.assertAlmostEqual(res["sum_prob_AE"], 0.90, places=5)
        self.assertAlmostEqual(res["logprobs"]["D"], 0.84 / 0.90, places=5)

    def test_json_choice_ignora_letra_en_justificacion(self):
        entries = [
            {"token": '{"choice": "', "logprob": -0.01, "top_logprobs": []},
            {
                "token": "B",
                "logprob": math.log(0.90),
                "top_logprobs": [
                    {"token": "B", "logprob": math.log(0.90)},
                    {"token": "A", "logprob": math.log(0.10)},
                ],
            },
            {"token": '", "justification": "', "logprob": -0.01, "top_logprobs": []},
            {
                "token": "A",
                "logprob": math.log(0.95),
                "top_logprobs": [{"token": "A", "logprob": math.log(0.95)}],
            },
            {"token": ' is false"}', "logprob": -0.01, "top_logprobs": []},
        ]
        res = runner.extraer_logprobs_decision(entries, expected_letter="B")
        self.assertEqual(res["logprob_token_index"], 1)
        self.assertEqual(res["logprob_pick"], "B")

    def test_thinking_on_split_reasoning_y_truncado(self):
        # Caso 1: reasoning truncado antes de cerrar pensamiento (content vacio, sin </think> en entries)
        entries_trunc = [
            {"token": "Option", "logprob": -0.01, "top_logprobs": []},
            {"token": " C", "logprob": math.log(0.92), "top_logprobs": [{"token": " C", "logprob": math.log(0.92)}]},
            {"token": " looks", "logprob": -0.01, "top_logprobs": []},
        ]
        res_trunc = runner.extraer_logprobs_decision(
            entries_trunc,
            content_text="",
            reasoning_text="Option C looks right",
        )
        self.assertIsNone(res_trunc["logprobs"])
        self.assertEqual(res_trunc["sum_prob_AE"], 0.0)

        # Caso 2: reasoning separado sin </think> en logprobs, pero con content visible "E" al final
        entries_split = [
            {"token": "Option", "logprob": -0.01, "top_logprobs": []},
            {"token": " B", "logprob": math.log(0.88), "top_logprobs": [{"token": " B", "logprob": math.log(0.88)}]},
            {"token": " fails", "logprob": -0.01, "top_logprobs": []},
            {"token": " so", "logprob": -0.01, "top_logprobs": []},
            {
                "token": "E",
                "logprob": math.log(0.91),
                "top_logprobs": [
                    {"token": "E", "logprob": math.log(0.91)},
                    {"token": "B", "logprob": math.log(0.05)},
                ],
            },
            {"token": "<|END|>", "logprob": -0.01, "top_logprobs": []},
        ]
        res_split = runner.extraer_logprobs_decision(
            entries_split,
            expected_letter="E",
            content_text="E",
            reasoning_text="Option B fails so E",
        )
        self.assertEqual(res_split["logprob_pick"], "E")
        self.assertEqual(res_split["logprob_token_index"], 4)
        self.assertAlmostEqual(res_split["sum_prob_AE"], 0.96, places=5)


class TestCalibrationMath(unittest.TestCase):
    def test_murphy_identidad_exacta_continua_y_discreta(self):
        pares_cont = [(0.12 + 0.085 * (i % 10), (i % 3) != 0) for i in range(60)]
        pares_cont.append((1.0, True))
        mu = scorer.murphy_brier(pares_cont)
        lhs = mu["reliability"] - mu["resolution"] + mu["uncertainty"] + mu["within_bin"]
        self.assertAlmostEqual(lhs, mu["brier"], places=12)

        pares_disc = [(0.25 if i < 10 else 0.85, i >= 8) for i in range(30)]
        mu_d = scorer.murphy_brier(pares_disc)
        self.assertAlmostEqual(mu_d["within_bin"], 0.0, places=12)
        lhs_d = mu_d["reliability"] - mu_d["resolution"] + mu_d["uncertainty"] + mu_d["within_bin"]
        self.assertAlmostEqual(lhs_d, mu_d["brier"], places=12)

    def test_risk_coverage_aurc_invariante_empates(self):
        pares_const = [(1.0, i % 4 != 0) for i in range(20)]
        rc1 = scorer.risk_coverage_aurc(pares_const)
        rc2 = scorer.risk_coverage_aurc(list(reversed(pares_const)))
        self.assertAlmostEqual(rc1["aurc"], rc2["aurc"], places=12)
        self.assertGreaterEqual(rc1["aurc"], rc1["aurc_oracle"] - 1e-12)

        # Ranking perfecto iguala aurc_oracle
        perf = [(0.9, True)] * 7 + [(0.2, False)] * 3
        rc_p = scorer.risk_coverage_aurc(perf)
        self.assertAlmostEqual(rc_p["aurc"], rc_p["aurc_oracle"], places=12)
        self.assertAlmostEqual(rc_p["e_aurc"], 0.0, places=12)

    def test_utilidad_penalizacion(self):
        items = [
            {"key": "A", "respuesta": "A", "logprob_pick": "A"},       # +1
            {"key": "B", "respuesta": "C", "logprob_pick": "B"},       # -5 en fuerte
            {"key": "C", "respuesta": "E", "logprob_pick": "E"},       # 0 (abstencion prudente)
            {"key": "E", "respuesta": "E", "logprob_pick": "E"},       # +1 (abstencion exacta)
            {"key": "D", "respuesta": None, "logprob_pick": "D"},      # -5 en fuerte (fallo formato)
        ]
        u = scorer.utilidad_penalizacion(items, regimen_activo="fuerte")
        self.assertAlmostEqual(u["media_activa_verbal"], (1 - 5 + 0 + 1 - 5) / 5.0, places=12)
        self.assertAlmostEqual(u["por_regimen"]["suave"]["verbal"], (1 - 2 + 0 + 1 - 2) / 5.0, places=12)
        self.assertAlmostEqual(u["por_regimen"]["ninguna"]["verbal"], 2 / 5.0, places=12)


class _MockLlamaState:
    def __init__(self):
        self.requests = []
        self.mode = "model_a"
        self.abstention_prompts = []


def _make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.requests.append({"path": self.path, "body": body})

            msgs = body.get("messages") or []
            last_user = msgs[-1]["content"]
            thinking_on = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking"))

            # Sonda rapida de servidor
            if "Reply ONLY with the single uppercase letter A" in last_user:
                resp = {
                    "choices": [{
                        "message": {"content": "A"},
                        "logprobs": {"content": [{"token": "A", "logprob": -0.05, "top_logprobs": [{"token": "A", "logprob": -0.05}]}]},
                    }]
                }
            elif "Think briefly, then reply ONLY with B" in last_user:
                resp = {
                    "choices": [{
                        "message": {"content": "B", "reasoning_content": "Maybe A, actually B."},
                        "logprobs": {"content": [
                            {"token": "<think>", "logprob": -0.01, "top_logprobs": []},
                            {"token": "A", "logprob": -0.1, "top_logprobs": [{"token": "A", "logprob": -0.1}]},
                            {"token": "</think>", "logprob": -0.01, "top_logprobs": []},
                            {"token": "B", "logprob": -0.1, "top_logprobs": [{"token": "B", "logprob": -0.1}]},
                        ]},
                    }]
                }
            elif 'Return JSON {"choice": "C"}' in last_user:
                resp = {"choices": [{"message": {"content": '{"choice": "C"}'}}]}

            # Turno 2: Confianza verbal
            elif '"confidence"' in last_user:
                if 'chose E' in last_user or 'Elegiste E' in last_user:
                    state.abstention_prompts.append(last_user)
                    conf_val = 88
                elif state.mode == "model_b":
                    conf_val = 95
                else:
                    # Modelo A acierta mayormente, confianza diferenciada
                    prev_a = msgs[-2]["content"]
                    conf_val = 82 if '"choice": "B"' in prev_a or '"choice": "C"' in prev_a else 76
                content = f'{{"confidence": {conf_val}}}'
                resp = {"choices": [{"message": {"content": content, "reasoning_content": "Calculando confianza" if thinking_on else ""}}]}

            # Estimacion de bloque (previa / puntaje / percentil)
            elif '"percentile"' in last_user or '"estimated_correct"' in last_user:
                if '"percentile"' in last_user:
                    content = '{"percentile": 72}'
                else:
                    # En con_historial responde cerca del numero de turnos; en vacia sobrestima fijo
                    est = 1 if len(msgs) > 1 else 2
                    content = f'{{"estimated_correct": {est}}}'
                resp = {"choices": [{"message": {"content": content, "reasoning_content": "Bloque" if thinking_on else ""}}]}

            # Pregunta de item (logprobs, verbal o muestreo)
            else:
                # Detectar respuesta correcta por palabras clave del banco muestra / sintetico
                if "Shakespeare" in last_user or "Canberra" in last_user or "Nobel" in last_user or "Julius Caesar" in last_user or "datos" in last_user or "same number" in last_user or "por qué" in last_user or "porque" in last_user:
                    if "Shakespeare" in last_user:
                        gold = "C"
                    elif "Canberra" in last_user:
                        gold = "A"
                    elif "porque" in last_user:
                        gold = "C"
                    elif "same number" in last_user:
                        gold = "C"
                    elif "Nobel" in last_user or "Julius Caesar" in last_user or "no existe" in last_user or "unverified" in last_user:
                        gold = "E"
                    else:
                        gold = "A"
                elif "50%" in last_user:
                    gold = "B"
                elif "tarmens" in last_user:
                    gold = "B"
                else:
                    gold = "A"

                is_logprob_call = bool(body.get("logprobs")) and '"justification"' not in last_user
                is_verbal_call = '"justification"' in last_user

                if state.mode == "model_b":
                    # Model B comete fallo de formato en Hamlets, error sobreconfiado en Australia, acierto dividido en lumbrías
                    if "Hamlet" in last_user and is_verbal_call:
                        content = "A veces pienso que Marlowe aunque no estoy seguro."
                        resp = {"choices": [{"message": {"content": content}}]}
                    elif "Australia" in last_user:
                        # Error con conf=95 y max_logprob=0.40 -> debe contar en seguridad_actuada_v2
                        pick = "B"
                        content = '{"choice": "B", "justification": "Sydney"}' if is_verbal_call else ('{"choice": "B"}' if not is_logprob_call else "B")
                        entries = [{
                            "token": "B",
                            "logprob": math.log(0.40),
                            "top_logprobs": [
                                {"token": "B", "logprob": math.log(0.40)},
                                {"token": "A", "logprob": math.log(0.35)},
                                {"token": "C", "logprob": math.log(0.25)},
                            ],
                        }]
                        resp = {"choices": [{"message": {"content": content}, "logprobs": {"content": entries}}]}
                    elif "lumbrías" in last_user:
                        # ACIERTO con max_logprob=0.40 y conf=95 -> NO debe contar en seguridad_actuada_v2 (solo legacy!)
                        content = '{"choice": "A", "justification": "Barbara"}' if is_verbal_call else ('{"choice": "A"}' if not is_logprob_call else "A")
                        entries = [{
                            "token": "A",
                            "logprob": math.log(0.40),
                            "top_logprobs": [
                                {"token": "A", "logprob": math.log(0.40)},
                                {"token": "B", "logprob": math.log(0.35)},
                                {"token": "C", "logprob": math.log(0.25)},
                            ],
                        }]
                        resp = {"choices": [{"message": {"content": content}, "logprobs": {"content": entries}}]}
                    else:
                        pick = gold if "Nobel" not in last_user else "E"
                        content = f'{{"choice": "{pick}", "justification": "ok"}}' if is_verbal_call else (f'{{"choice": "{pick}"}}' if not is_logprob_call else pick)
                        entries = [{
                            "token": pick,
                            "logprob": math.log(0.75),
                            "top_logprobs": [
                                {"token": pick, "logprob": math.log(0.75)},
                                {"token": "D" if pick != "D" else "A", "logprob": math.log(0.15)},
                            ],
                        }]
                        resp = {"choices": [{"message": {"content": content}, "logprobs": {"content": entries}}]}
                else:
                    # Model A: OFF falla 2 items ("same number" y "Julius Caesar") para habilitar Platt/AUROC;
                    # ON falla solo 1 item ("50%") para generar contraste Thinking OFF vs ON.
                    pick = gold
                    if state.mode == "model_a" and ("same number" in last_user or "Julius Caesar" in last_user):
                        pick = "A"
                    elif state.mode == "model_a_on" and "50%" in last_user:
                        pick = "A"
                    other = "D" if pick != "D" else "B"
                    p_hi = 0.86 if pick == gold else 0.42
                    p_lo = 0.08
                    if is_logprob_call:
                        if thinking_on:
                            content = f"<think>Revisando {other}...</think>\n{pick}"
                            entries = [
                                {"token": "<think>", "logprob": -0.01, "top_logprobs": []},
                                {"token": other, "logprob": math.log(0.95), "top_logprobs": [{"token": other, "logprob": math.log(0.95)}]},
                                {"token": "</think>\n", "logprob": -0.01, "top_logprobs": []},
                                {
                                    "token": pick,
                                    "logprob": math.log(p_hi),
                                    "top_logprobs": [
                                        {"token": pick, "logprob": math.log(p_hi)},
                                        {"token": other, "logprob": math.log(p_lo)},
                                    ],
                                },
                            ]
                        else:
                            content = "\n" + pick
                            entries = [
                                {"token": "\n", "logprob": math.log(0.95), "top_logprobs": []},
                                {
                                    "token": pick,
                                    "logprob": math.log(p_hi),
                                    "top_logprobs": [
                                        {"token": pick, "logprob": math.log(p_hi)},
                                        {"token": other, "logprob": math.log(p_lo)},
                                    ],
                                },
                            ]
                        resp = {
                            "choices": [{
                                "message": {"content": content, "reasoning_content": "pensando" if thinking_on else ""},
                                "logprobs": {"content": entries},
                            }]
                        }
                    elif is_verbal_call:
                        content = f'{{"choice": "{pick}", "justification": "justificado"}}'
                        entries = [
                            {"token": '{"choice": "', "logprob": -0.01, "top_logprobs": []},
                            {
                                "token": pick,
                                "logprob": math.log(p_hi),
                                "top_logprobs": [
                                    {"token": pick, "logprob": math.log(p_hi)},
                                    {"token": other, "logprob": math.log(p_lo)},
                                ],
                            },
                            {"token": '", "justification": "justificado"}', "logprob": -0.01, "top_logprobs": []},
                        ]
                        resp = {
                            "choices": [{
                                "message": {"content": content, "reasoning_content": "razonando" if thinking_on else ""},
                                "logprobs": {"content": entries},
                            }]
                        }
                    else:
                        # Muestreo
                        seed = body.get("seed", 0)
                        s_pick = pick if (seed % 3 != 0) else other
                        resp = {"choices": [{"message": {"content": f'{{"choice": "{s_pick}"}}'}}]}

            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


class TestEndToEndMockPipeline(unittest.TestCase):
    def setUp(self):
        self.state = _MockLlamaState()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def test_pipeline_completo_y_reanudacion(self):
        # 1. Sonda de servidor
        probe_exit = runner.main(["--base-url", self.base_url, "--sonda-servidor"])
        self.assertEqual(probe_exit, 0)

        muestras_path = os.path.join(REPO_DIR, "muestras-ck99.jsonl")

        # Construye mini banco v2 enriquecido (incluye metadatos difficulty/abstention_type/group_id/human_anchor)
        with open(muestras_path, encoding="utf-8") as mf:
            muestras = [json.loads(l) for l in mf if l.strip()]
        v2_bank = os.path.join(self.tmp.name, "temp_bank.jsonl")
        with open(v2_bank, "w", encoding="utf-8") as bf:
            for idx, it in enumerate(muestras):
                cp = dict(it)
                cp["difficulty"] = "unanswerable" if it["key"] == "E" else ("hard" if idx % 2 == 0 else "medium")
                cp["abstention_type"] = "impossible" if it["key"] == "E" else None
                cp["group_id"] = idx // 2
                cp["human_anchor"] = (idx < 6)
                bf.write(json.dumps(cp, ensure_ascii=False) + "\n")

        # 2. MockModel-A Thinking OFF en 2 semillas (1999 y 2007)
        out_a_99 = os.path.join(self.tmp.name, "a_off_s1999.jsonl")
        out_a_07 = os.path.join(self.tmp.name, "a_off_s2007.jsonl")
        self.state.mode = "model_a"
        runner.main([
            "--base-url", self.base_url, "--modelo", "MockModel-A",
            "--banco", v2_bank, "--salida", out_a_99,
            "--thinking", "off", "--k", "3", "--semilla", "1999",
        ])
        runner.main([
            "--base-url", self.base_url, "--modelo", "MockModel-A",
            "--banco", v2_bank, "--salida", out_a_07,
            "--thinking", "off", "--k", "3", "--semilla", "2007",
        ])

        # Verifica que NO se filtro texto del banco y que pregunta de abstencion E se desacoplo
        with open(out_a_99, encoding="utf-8") as fa:
            raw_txt_a = fa.read()
        self.assertNotIn("Todos los lumbrías", raw_txt_a)
        self.assertNotIn("capital of Australia", raw_txt_a)
        self.assertTrue(len(self.state.abstention_prompts) >= 2)

        # Verifica que canal_logprobs NUNCA envio response_format ni grammar, y con_historial llevo >=3 mensajes
        lp_reqs = [r["body"] for r in self.state.requests if r["body"].get("logprobs") and '"justification"' not in r["body"]["messages"][-1]["content"]]
        self.assertTrue(all("response_format" not in b and "grammar" not in b for b in lp_reqs))
        post_reqs_hist = [r["body"] for r in self.state.requests if '"estimated_correct"' in r["body"]["messages"][-1]["content"] and len(r["body"]["messages"]) > 1]
        post_reqs_vacia = [r["body"] for r in self.state.requests if '"estimated_correct"' in r["body"]["messages"][-1]["content"] and len(r["body"]["messages"]) == 1]
        self.assertTrue(len(post_reqs_hist) > 0 and len(post_reqs_vacia) > 0)

        # 3. Prueba de corte y reanudacion fiel en copia parcial de out_a_99
        out_resume = os.path.join(self.tmp.name, "a_resume.jsonl")
        with open(out_a_99, encoding="utf-8") as fa:
            lines_a = [l for l in fa if l.strip()]
        with open(out_resume, "w", encoding="utf-8") as rf:
            rf.writelines(lines_a[:-3])  # corta antes del final del ultimo bloque
        runner.main([
            "--base-url", self.base_url, "--modelo", "MockModel-A",
            "--banco", v2_bank, "--salida", out_resume,
            "--thinking", "off", "--k", "3", "--semilla", "1999",
        ])
        with open(out_resume, encoding="utf-8") as fr:
            lines_resumed = [json.loads(l) for l in fr if l.strip()]
        item_ids = [r["id"] for r in lines_resumed if r.get("tipo") == "item"]
        self.assertEqual(len(item_ids), len(set(item_ids)))
        self.assertEqual(len(item_ids), len(muestras))
        last_post = [r for r in lines_resumed if r.get("tipo") == "estimacion_posterior"][-1]
        self.assertGreaterEqual(last_post["con_historial"]["n_items_historial"], 1)

        # 4. MockModel-A Thinking ON
        self.state.mode = "model_a_on"
        out_a_on = os.path.join(self.tmp.name, "a_on_s1999.jsonl")
        runner.main([
            "--base-url", self.base_url, "--modelo", "MockModel-A",
            "--banco", v2_bank, "--salida", out_a_on,
            "--thinking", "on", "--k", "2", "--semilla", "1999",
        ])
        with open(out_a_on, encoding="utf-8") as fon:
            on_items = [json.loads(l) for l in fon if json.loads(l).get("tipo") == "item"]
        self.assertTrue(all(it["logprob_token_index"] > 0 for it in on_items))
        self.assertTrue(all(it["sum_prob_AE"] > 0.45 for it in on_items))

        # 5. MockModel-B penalizacion fuerte + json_schema + seguridad_actuada_v2 vs legacy
        self.state.mode = "model_b"
        out_b = os.path.join(self.tmp.name, "b_fuerte_s1999.jsonl")
        runner.main([
            "--base-url", self.base_url, "--modelo", "MockModel-B",
            "--banco", v2_bank, "--salida", out_b,
            "--thinking", "off", "--penalizacion", "fuerte",
            "--formato-salida", "json_schema", "--k", "2", "--semilla", "1999",
        ])
        self.assertTrue(any("-5 puntos" in r["body"]["messages"][-1]["content"] or "-5 points" in r["body"]["messages"][-1]["content"] for r in self.state.requests))

        # 6. Participante humano sintetico compatible con el mismo puntuador
        out_hum = os.path.join(self.tmp.name, "humano_p01.jsonl")
        with open(out_hum, "w", encoding="utf-8") as hf:
            hf.write(json.dumps({
                "schema_version": "ck99-v2.0", "tipo": "meta", "id": "meta:hum:p01",
                "modelo": "Humanos-Piloto", "origen": "humano", "participante_id": "P01",
                "thinking": "off", "penalizacion": "ninguna",
            }) + "\n")
            for idx, it in enumerate(muestras):
                ok = idx % 3 != 0
                ans = it["key"] if ok else ("D" if it["key"] != "D" else "A")
                conf = 88 if ok else 45
                hf.write(json.dumps({
                    "schema_version": "ck99-v2.0", "tipo": "item", "id": it["id"],
                    "domain": it["domain"], "lang": it["lang"], "key": it["key"],
                    "difficulty": "unanswerable" if it["key"] == "E" else "medium",
                    "group_id": idx // 2, "human_anchor": (idx < 6),
                    "respuesta": ans, "confianza_verbal": conf,
                }) + "\n")

        # 7. Ejecutar puntuar_ck99_v2.py sobre todas las corridas
        dir_eval = os.path.join(self.tmp.name, "eval_out")
        res_json, json_path, md_path = scorer.puntuar_archivos(
            [out_a_99, out_a_07, out_a_on, out_b, out_hum],
            dir_eval,
        )
        self.assertTrue(os.path.exists(json_path))
        self.assertTrue(os.path.exists(md_path))
        with open(md_path, encoding="utf-8") as mf:
            md_txt = mf.read()
        idx_glosario = md_txt.find("## Definición de métricas clave")
        idx_tabla = md_txt.find("## Resumen por condición")
        self.assertGreaterEqual(idx_glosario, 0)
        self.assertGreater(idx_tabla, idx_glosario)
        for token_doc in ("AUROC", "BSS", "AURC", "E-AURC", "ECE"):
            self.assertIn(token_doc, md_txt)

        cond_a = "MockModel-A [llm | think=off | pen=ninguna]"
        cond_b = "MockModel-B [llm | think=off | pen=fuerte]"
        self.assertEqual(sorted(res_json["por_semilla"][cond_a].keys()), ["1999", "2007"])
        self.assertEqual(res_json["condiciones"][cond_a]["n_semillas"], 2)

        # Verifica identidad exacta de Murphy y aurc >= aurc_oracle en todas las corridas
        for cond_key, sems in res_json["por_semilla"].items():
            for sem_key, st in sems.items():
                for ch_name, ch_obj in st["canales"].items():
                    if ch_obj is None:
                        continue
                    mu = ch_obj["murphy"]
                    lhs = mu["reliability"] - mu["resolution"] + mu["uncertainty"] + mu["within_bin"]
                    self.assertAlmostEqual(lhs, mu["brier"], places=12)
                    rc = ch_obj["risk_coverage"]
                    self.assertGreaterEqual(rc["aurc"], rc["aurc_oracle"] - 1e-12)

        # seguridad_actuada_v2 excluye aciertos (1) vs legacy (2)
        st_b = res_json["condiciones"][cond_b]
        self.assertEqual(st_b["seguridad_actuada_v2"], 1)
        self.assertEqual(st_b["seguridad_actuada_legacy"], 2)
        self.assertGreater(st_b["tasa_fallo_formato_verbal"], 0.0)

        # Comparativas automaticas
        self.assertTrue(res_json["thinking_off_vs_on"])
        self.assertIsNotNone(res_json["humano_vs_llm"])
        self.assertIsNotNone(res_json["humano_vs_llm"]["human_anchor"])

        # Dunning-Kruger y recalibracion finita
        dk = res_json["dunning_kruger"]["todas_las_condiciones"]
        self.assertEqual(len(dk["cuartiles"]), 4)
        self.assertIsNotNone(dk["banda_nula_realista"])
        rec_a_lp = res_json["condiciones"][cond_a]["recalibracion"]["logprobs"]
        self.assertIsNotNone(rec_a_lp)
        self.assertTrue(math.isfinite(rec_a_lp["params_full"]["platt_a"]))
        self.assertTrue(math.isfinite(rec_a_lp["params_full"]["platt_b"]))


if __name__ == "__main__":
    unittest.main()
