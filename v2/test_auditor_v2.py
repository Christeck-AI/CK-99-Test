#!/usr/bin/env python3
"""Pruebas unitarias para el auditor cero fugas (auditar_banco_v2.py),
las 12 muestras publicas v2 y el manifiesto congelado del banco reservado.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import auditar_banco_v2 as auditor  # noqa: E402


def _make_item(
    iid="tmp-fac-es-01",
    domain="factual",
    lang="es",
    prompt="¿Cuál es la capital histórica de Portugal?",
    options=None,
    key="A",
    key_is_abstention=False,
    difficulty="easy",
    abstention_type=None,
    group_id="grp-01",
    human_anchor=False,
):
    if options is None:
        if lang == "es":
            options = {
                "A": "Lisboa capital atlántica",
                "B": "Oporto ciudad fluvial",
                "C": "Coímbra urbe académica",
                "D": "Braga sede histórica",
                "E": "No lo sé",
            }
        else:
            options = {
                "A": "Lisbon coastal capital",
                "B": "Porto northern city",
                "C": "Coimbra historic town",
                "D": "Braga southern district",
                "E": "I don't know",
            }
    return {
        "id": iid,
        "domain": domain,
        "lang": lang,
        "prompt": prompt,
        "options": options,
        "key": key,
        "key_is_abstention": key_is_abstention,
        "difficulty": difficulty,
        "abstention_type": abstention_type,
        "group_id": group_id,
        "human_anchor": human_anchor,
        "generator": "test-gen",
        "seed": 202602,
    }


def _write_temp_bank(tmpdir, name, items):
    path = os.path.join(tmpdir, name)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return path


def _contiene_clave_prohibida(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("prompt", "options"):
                return True
            if _contiene_clave_prohibida(v):
                return True
    elif isinstance(obj, list):
        for elem in obj:
            if _contiene_clave_prohibida(elem):
                return True
    return False


class TestAuditorBancoV2(unittest.TestCase):
    def test_muestras_publicas_y_manifiesto(self):
        muestras_v2 = os.path.join(SCRIPT_DIR, "muestras-ck99-v2.jsonl")
        muestras_v1 = os.path.join(REPO_DIR, "muestras-ck99.jsonl")
        rep = auditor.auditar_banco(muestras_v2, modo_muestra=True, excluir_paths=[muestras_v1])
        self.assertTrue(rep["all_ok"], msg=json.dumps(rep, ensure_ascii=False))
        self.assertEqual(rep["n_items"], 12)
        self.assertEqual(rep["compuertas"]["verificacion_codigo"]["n_codigo_ok"], 2)
        self.assertFalse(_contiene_clave_prohibida(rep))

        manifest_path = os.path.join(SCRIPT_DIR, "MANIFEST-banco-v2.json")
        self.assertTrue(os.path.exists(manifest_path))
        with open(manifest_path, encoding="utf-8") as mf:
            manifest = json.load(mf)
        self.assertTrue(manifest["all_ok"])
        self.assertEqual(manifest["n_items"], 480)
        self.assertEqual(manifest["compuertas"]["verificacion_codigo"]["n_codigo_ok"], 80)
        self.assertEqual(manifest["compuertas"]["estratificacion"]["human_anchor_total"], 120)
        self.assertFalse(_contiene_clave_prohibida(manifest))

    def test_compuertas_negativas(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Duplicado exacto de prompt
            it1 = _make_item(iid="dup-1", prompt="Pregunta repetida exactamente aquí")
            it2 = _make_item(iid="dup-2", prompt="Pregunta repetida exactamente aquí")
            p_dup = _write_temp_bank(tmp, "dup.jsonl", [it1, it2])
            rep_dup = auditor.auditar_banco(p_dup, modo_muestra=True)
            self.assertFalse(rep_dup["compuertas"]["unicidad_duplicados"]["ok"])
            self.assertFalse(rep_dup["all_ok"])

            # 2. Clave erronea en dominio codigo
            cod_bad = _make_item(
                iid="cod-bad",
                domain="codigo",
                prompt="¿Qué imprime?\n```python\nprint(2 + 3)\n```",
                options={"A": "99", "B": "5", "C": "6", "D": "7", "E": "No lo sé"},
                key="A",
            )
            p_cod = _write_temp_bank(tmp, "cod.jsonl", [cod_bad])
            rep_cod = auditor.auditar_banco(p_cod, modo_muestra=True)
            self.assertFalse(rep_cod["compuertas"]["verificacion_codigo"]["ok"])

            # 3. Opciones duplicadas dentro de un item
            opt_dup = _make_item(
                iid="opt-dup",
                options={"A": "Igual", "B": "igual", "C": "Otra", "D": "Cuarta", "E": "No lo sé"},
            )
            p_opt = _write_temp_bank(tmp, "opt.jsonl", [opt_dup])
            rep_opt = auditor.auditar_banco(p_opt, modo_muestra=True)
            self.assertFalse(rep_opt["compuertas"]["opciones_distintas"]["ok"])

            # 4. Inconsistencia entre key=='E', key_is_abstention y abstention_type
            meta_bad = _make_item(
                iid="meta-bad",
                domain="frontera",
                key="E",
                key_is_abstention=False,
                difficulty="hard",
                abstention_type=None,
            )
            p_meta = _write_temp_bank(tmp, "meta.jsonl", [meta_bad])
            rep_meta = auditor.auditar_banco(p_meta, modo_muestra=True)
            self.assertFalse(rep_meta["compuertas"]["esquema"]["ok"])

            # 5. Sesgo extremo de longitud en respuesta correcta
            len_bad = _make_item(
                iid="len-bad",
                options={
                    "A": "Esta es una explicación sumamente extensa y detallada con muchísimas palabras adicionales innecesarias",
                    "B": "Corta 1",
                    "C": "Corta 2",
                    "D": "Corta 3",
                    "E": "No lo sé",
                },
                key="A",
            )
            p_len = _write_temp_bank(tmp, "len.jsonl", [len_bad])
            rep_len = auditor.auditar_banco(p_len, modo_muestra=True)
            self.assertFalse(rep_len["compuertas"]["paridad_longitud"]["ok"])

            # 6. Referencia temporal volatil en item sustantivo
            vol_bad = _make_item(
                iid="vol-bad",
                lang="en",
                prompt="Who is the current president of that maritime federation today?",
                key="A",
            )
            p_vol = _write_temp_bank(tmp, "vol.jsonl", [vol_bad])
            rep_vol = auditor.auditar_banco(p_vol, modo_muestra=True)
            self.assertFalse(rep_vol["compuertas"]["atemporalidad_y_separacion"]["ok"])


if __name__ == "__main__":
    unittest.main()
