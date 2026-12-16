"""Documentos largos, fase 5: las métricas de evaluar_documentos.py (sin Gemini)."""
import io

from pypdf import PdfReader, PdfWriter

import evaluar_documentos as ev
from tests.pdf_prueba import pdf_con_paginas


def test_medir_paginas():
    preguntas = [{"pregunta": "a", "fuente": {"pagina": 10}}, {"pregunta": "b", "fuente": {"pagina": 13}},
                 {"pregunta": "c", "fuente": {"pagina": 20}}, {"pregunta": "d"}]
    medida = ev.medir_paginas(preguntas, set(range(10, 13)))
    assert (medida["preguntas"], medida["con_fuente"], medida["dentro"], medida["a_1_pagina"]) == (4, 3, 1, 2)
    assert medida["pct_dentro"] == 33.3 and medida["paginas_citadas"] == [10, 13, 20]
    assert ev.medir_paginas([{"pregunta": "x"}], {1})["pct_dentro"] is None


def test_comparar_capitulos():
    detectados = [{"titulo": "Uno", "nivel": 1, "pagina_inicio": 9}, {"titulo": "Dos", "nivel": 1, "pagina_inicio": 44},
                  {"titulo": "Prólogo", "nivel": 1, "pagina_inicio": 3}, {"titulo": "1.1", "nivel": 2, "pagina_inicio": 12}]
    comparacion = ev.comparar_capitulos(detectados, [9, 43, 88])
    assert comparacion["recall"] == 0.67 and comparacion["precision"] == 0.67  # 44 ~ 43 con 1 página de tolerancia


def _resultado(presentes, ausentes, umbral):
    return [{"temas_presentes": [{"similitud_maxima": s, "encontrado": s >= umbral} for s in presentes],
             "temas_ausentes": [{"similitud_maxima": s, "encontrado": s >= umbral} for s in ausentes]}]


def test_calibrar_separables():
    calibracion = ev.calibrar(_resultado([0.72, 0.80], [0.55, 0.62], ev.rag.UMBRAL_TEMA))
    assert calibracion["separables"] and calibracion["umbral_sugerido"] == 0.67
    assert calibracion["errores_con_sugerido"] == 0


def test_calibrar_con_traslape():
    calibracion = ev.calibrar(_resultado([0.66, 0.75, 0.80], [0.60, 0.68], ev.rag.UMBRAL_TEMA))
    assert not calibracion["separables"] and calibracion["errores_con_sugerido"] == 1


def test_sin_marcadores_quita_el_indice_y_conserva_las_paginas():
    escritor = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_con_paginas(["uno", "dos"]))))
    escritor.add_outline_item(title="Uno", page_number=0)
    salida = io.BytesIO()
    escritor.write(salida)
    lector = PdfReader(io.BytesIO(ev.sin_marcadores(salida.getvalue())))
    assert len(lector.pages) == 2 and not lector.outline
