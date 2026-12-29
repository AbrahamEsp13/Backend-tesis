"""Exportación para la tesis: filtro por examen y textos para los expertos."""
import csv

import pytest

import exportar_valoraciones as ex

OPCIONES = ["a) uno", "b) dos", "c) tres", "d) cuatro"]
FUENTE = {"texto": "la cita", "pagina": 4, "pagina_fin": 4, "literal": True, "fragmento": "todo el fragmento con la cita"}


def leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


@pytest.fixture
def examenes(crear_cuestionario):
    base = {"opciones": OPCIONES, "respuesta_correcta": "c) tres"}
    return [
        crear_cuestionario(1, "Uno", preguntas=[
            {**base, "pregunta": "¿Con acentos, y comas?", "fuente": FUENTE, "valoracion": {"util": True}},
            {**base, "pregunta": "sin cita literal", "fuente": {"texto": "fragmento", "pagina": 2, "literal": False}},
            {**base, "pregunta": "escrita a mano", "origen": "manual"},
            {"tipo": "respuesta_corta", "pregunta": "corta", "opciones": [], "respuesta_correcta": "x"}]),
        crear_cuestionario(2, "De otro docente", preguntas=[{**base, "pregunta": "ajena"}]),
    ]


def test_filtra_por_examen(examenes, tmp_path):
    ex.main([str(tmp_path / "p.csv"), "--examenes", str(examenes[0])])
    assert {f["cuestionario_id"] for f in leer(tmp_path / "p.csv")} == {str(examenes[0])}
    ex.main([str(tmp_path / "todos.csv")])
    assert {f["cuestionario_id"] for f in leer(tmp_path / "todos.csv")} == set(map(str, examenes))


def test_textos_para_los_expertos(examenes, tmp_path):
    ex.main(["--examenes", str(examenes[0]), "--textos", str(tmp_path / "t.csv")])
    filas = leer(tmp_path / "t.csv")
    assert [f["pregunta"] for f in filas] == ["0", "1"]  # ni la manual ni la corta
    assert filas[0]["enunciado"] == "¿Con acentos, y comas?" and filas[0]["clave"] == "C" and filas[0]["opcion_d"] == "d) cuatro"
    assert (filas[0]["cita"], filas[0]["fragmento"]) == ("la cita", "todo el fragmento con la cita")
    assert (filas[1]["cita"], filas[1]["fragmento"]) == ("", "fragmento")


@pytest.mark.parametrize("argumentos", [["--textos", "t.csv"], ["--examenes", "uno"], ["--examenes", "99999"]])
def test_argumentos_invalidos(examenes, argumentos, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        ex.main(argumentos)
    assert list(tmp_path.iterdir()) == []
