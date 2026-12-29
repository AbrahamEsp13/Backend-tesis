"""Documentos largos, fase 3: analizar primero (páginas, capítulos, guardado) y generar después."""
import datetime
import io

import numpy as np
import pytest
from pypdf import PdfReader, PdfWriter

import documentos
import generacion
import main
from database import DocumentoAnalizado, EmbeddingFragmento
from tests.conftest import PASSWORD
from tests.pdf_prueba import pdf_con_paginas

def paginas_en(contexto: str) -> set[int]:
    """Las páginas de LIBRO cuyo texto aparece en el contexto (cada fragmento puede seguir en la página siguiente)."""
    return {n for n in range(1, 13) if f"Pagina {n}:" in contexto}


TEMAS = ["fotosintesis", "mitosis", "revolucion", "ohm"]
LIBRO = [(t + " ") * 11 for t in (["Pagina %d: la fotosintesis convierte la luz en energia quimica en las plantas." % n for n in range(1, 4)]
         + ["Pagina %d: la mitosis divide una celula en dos celulas hijas identicas en varias fases." % n for n in range(4, 8)]
         + ["Pagina %d: la revolucion inicio en 1910 con el plan de San Luis contra la reeleccion." % n for n in range(8, 11)]
         + ["Pagina %d: la ley de ohm relaciona voltaje corriente y resistencia en un circuito." % n for n in range(11, 13)])]


def con_marcadores(contenido: bytes) -> bytes:
    escritor = PdfWriter(clone_from=PdfReader(io.BytesIO(contenido)))
    escritor.add_outline_item(title="1. Fotosíntesis", page_number=0)
    mitosis = escritor.add_outline_item(title="2. Mitosis", page_number=3)
    escritor.add_outline_item(title="2.1 Fases", page_number=5, parent=mitosis)
    escritor.add_outline_item(title="3. La Revolución", page_number=7)
    escritor.add_outline_item(title="4. Ley de Ohm", page_number=10)
    salida = io.BytesIO()
    escritor.write(salida)
    return salida.getvalue()


PDF_MARCADORES = con_marcadores(pdf_con_paginas(LIBRO))


def analizar(cliente, encabezados, contenido=PDF_MARCADORES, nombre="libro.pdf"):
    """Sube el PDF y devuelve el estado final (TestClient corre la tarea en segundo plano antes de responder)."""
    respuesta = cliente.post("/api/documentos", headers=encabezados, files={"archivo": (nombre, contenido, "application/pdf")})
    if respuesta.status_code != 200:
        return respuesta
    return cliente.get(f"/api/documentos/{respuesta.json()['documento_id']}", headers=encabezados)


def generar(cliente, encabezados, **datos):
    formulario = {"num_preguntas": 3, "nombre_examen": "Examen", "materia": "Biología", **datos}
    return cliente.post("/api/generar-cuestionario", headers=encabezados, data=formulario)


@pytest.fixture
def ia(monkeypatch):
    """Gemini simulado: registra el contexto de cada generación y cuántos textos se embebieron."""
    registro = {"contextos": [], "embebidos": []}

    def generar_preguntas(contexto, num_preguntas, complejidad, tipos=None, tema=None):
        registro["contextos"].append(contexto)
        return [{"pregunta": "p", "opciones": ["a) x", "b) y"], "respuesta_correcta": "a) x",
                 "justificacion_pedagogica": "j", "puntuacion": 1, "fragmento": 1, "cita": ""}]

    def embeber(textos, consulta=False):
        registro["embebidos"].append((len(textos), consulta))
        matriz = np.asarray([[t.lower().count(x) for x in TEMAS] + [0.2] for t in textos], dtype=float)
        return matriz / np.linalg.norm(matriz, axis=1, keepdims=True)

    monkeypatch.setattr(main, "generar_preguntas", generar_preguntas)
    monkeypatch.setattr(generacion, "embeber", embeber)
    monkeypatch.setattr(generacion, "detectar_capitulos", lambda encabezados: pytest.fail("no debe llamar a Gemini"))
    return registro


# ---------- Análisis ----------

def test_analiza_paginas_y_capitulos_de_los_marcadores(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    respuesta = analizar(cliente, docente)
    assert respuesta.status_code == 200, respuesta.text
    datos = respuesta.json()
    assert datos["paginas_totales"] == 12 and datos["paginas_sin_texto"] == 0
    assert datos["origen_capitulos"] == "marcadores"
    assert [(c["titulo"], c["nivel"], c["pagina_inicio"], c["pagina_fin"]) for c in datos["capitulos"]] == [
        ("1. Fotosíntesis", 1, 1, 3), ("2. Mitosis", 1, 4, 7), ("2.1 Fases", 2, 6, 7),
        ("3. La Revolución", 1, 8, 10), ("4. Ley de Ohm", 1, 11, 12)]
    assert [c["indice"] for c in datos["capitulos"]] == [0, 1, 2, 3, 4]


def test_el_mismo_pdf_reutiliza_el_analisis(cliente, registrar, ia, db):
    docente, _ = registrar("docente", "docente")
    primero = analizar(cliente, docente).json()
    segundo = analizar(cliente, docente, nombre="copia.pdf").json()
    assert primero["documento_id"] == segundo["documento_id"] and segundo["nombre_archivo"] == "copia.pdf"
    assert db.query(DocumentoAnalizado).count() == 1


def test_otro_docente_no_ve_el_documento(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    otro, _ = registrar("otra", "docente")
    estudiante, _ = registrar("ana")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    assert cliente.get(f"/api/documentos/{documento_id}", headers=docente).status_code == 200
    assert cliente.get(f"/api/documentos/{documento_id}", headers=otro).status_code == 404
    assert generar(cliente, otro, documento_id=documento_id).status_code == 404
    assert analizar(cliente, estudiante).status_code == 403
    # El mismo PDF subido por el otro docente es un análisis aparte
    assert analizar(cliente, otro).json()["documento_id"] != documento_id


def test_sin_marcadores_documento_corto_no_usa_gemini(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    datos = analizar(cliente, docente, pdf_con_paginas(LIBRO)).json()
    assert datos["capitulos"] == [] and datos["origen_capitulos"] == "ninguno"


def test_sin_marcadores_documento_largo_usa_gemini(cliente, registrar, ia, monkeypatch):
    docente, _ = registrar("docente", "docente")
    recibidos = []

    def detectar(encabezados):
        recibidos.append(encabezados)
        return [{"titulo": "Unidad 1", "pagina": 1}, {"titulo": "Unidad 2", "pagina": 11}]
    monkeypatch.setattr(generacion, "detectar_capitulos", detectar)
    datos = analizar(cliente, docente, pdf_con_paginas(LIBRO * 2)).json()
    assert len(recibidos[0]) == 24 and all(len(e) <= documentos.CARACTERES_ENCABEZADO for e in recibidos[0])
    assert datos["origen_capitulos"] == "ia"
    assert [(c["titulo"], c["pagina_inicio"], c["pagina_fin"]) for c in datos["capitulos"]] == [("Unidad 1", 1, 10), ("Unidad 2", 11, 24)]


def test_si_gemini_falla_quedan_las_paginas(cliente, registrar, ia, monkeypatch):
    docente, _ = registrar("docente", "docente")

    def falla(encabezados):
        raise RuntimeError("sin cuota")
    monkeypatch.setattr(generacion, "detectar_capitulos", falla)
    datos = analizar(cliente, docente, pdf_con_paginas(LIBRO * 2)).json()
    assert datos["capitulos"] == [] and datos["paginas_totales"] == 24


def test_pdf_demasiado_largo(cliente, registrar, ia, monkeypatch):
    docente, _ = registrar("docente", "docente")
    monkeypatch.setattr(documentos, "MAX_PAGINAS", 10)
    respuesta = analizar(cliente, docente)
    assert respuesta.status_code == 422 and "12 páginas" in respuesta.json()["detail"]


def test_pdf_escaneado_cuenta_paginas_sin_texto(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    datos = analizar(cliente, docente, pdf_con_paginas(LIBRO[:2] + [" "] * 3)).json()
    assert datos["paginas_sin_texto"] == 3


def test_solo_se_guardan_los_mas_recientes(cliente, registrar, ia, monkeypatch, db):
    docente, _ = registrar("docente", "docente")
    monkeypatch.setattr(documentos, "MAX_DOCUMENTOS_POR_DOCENTE", 2)
    ids = [analizar(cliente, docente, pdf_con_paginas(LIBRO[:n])).json()["documento_id"] for n in (3, 4, 5)]
    assert {d.id for d in db.query(DocumentoAnalizado)} == set(ids[1:])


def test_completar_capitulos():
    capitulos = [{"titulo": "B", "nivel": 1, "pagina": 5}, {"titulo": "A", "nivel": 1, "pagina": 1},
                 {"titulo": "A", "nivel": 1, "pagina": 1}, {"titulo": "Fuera", "nivel": 1, "pagina": 99},
                 {"titulo": "B.1", "nivel": 2, "pagina": 5}]
    assert documentos.completar_capitulos(capitulos, 9) == [
        {"titulo": "A", "nivel": 1, "pagina_inicio": 1, "pagina_fin": 4},
        {"titulo": "B", "nivel": 1, "pagina_inicio": 5, "pagina_fin": 9},
        {"titulo": "B.1", "nivel": 2, "pagina_inicio": 5, "pagina_fin": 9}]


# ---------- Generación desde el documento ----------

def test_generar_por_capitulos(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    respuesta = generar(cliente, docente, documento_id=documento_id, capitulos="1")
    assert respuesta.status_code == 200, respuesta.text
    datos = respuesta.json()
    assert datos["capitulos"] == ["2. Mitosis"] and (datos["pagina_inicio"], datos["pagina_fin"]) == (4, 7)
    assert {4, 5, 6, 7} <= paginas_en(ia["contextos"][-1]) <= {4, 5, 6, 7, 8}
    examen = cliente.get("/api/cuestionarios", headers=docente).json()["data"][0]
    assert examen["nombre_documento"] == "libro.pdf"
    assert examen["preguntas_json"][0]["fuente"]["pagina"] in {4, 5, 6, 7}


def test_generar_varios_capitulos_no_contiguos(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    assert generar(cliente, docente, documento_id=documento_id, capitulos="0,4").status_code == 200
    assert {1, 2, 3, 11, 12} <= paginas_en(ia["contextos"][-1]) <= {1, 2, 3, 4, 11, 12}


def test_generar_por_rango_y_completo(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    assert generar(cliente, docente, documento_id=documento_id, pagina_inicio=8, pagina_fin=10).status_code == 200
    assert {8, 9, 10} <= paginas_en(ia["contextos"][-1]) <= {8, 9, 10, 11}
    assert generar(cliente, docente, documento_id=documento_id).json()["paginas_totales"] == 12


def test_tema_con_embeddings_guardados(cliente, registrar, ia, db):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    assert generar(cliente, docente, documento_id=documento_id, tema="ley de ohm").status_code == 200
    documento_embebido = [n for n, consulta in ia["embebidos"] if not consulta]
    assert len(documento_embebido) == 1 and db.query(EmbeddingFragmento).count() == documento_embebido[0]
    # Segunda vez: solo se embebe el tema, los fragmentos ya están guardados
    ia["embebidos"].clear()
    assert generar(cliente, docente, documento_id=documento_id, tema="mitosis").status_code == 200
    assert ia["embebidos"] == [(1, True)]
    assert "mitosis" in ia["contextos"][-1]


def test_la_cuota_se_acaba_y_el_siguiente_intento_sigue_desde_ahi(cliente, registrar, ia, db, monkeypatch):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    monkeypatch.setattr(documentos.rag, "LOTE_TEMA", 5)
    completo, enviados = generacion.embeber, []

    def con_cuota(textos, consulta=False):
        if not consulta:
            if len(enviados) == 2:
                raise RuntimeError("429 cuota")
            enviados.append(len(textos))
        return completo(textos, consulta)
    monkeypatch.setattr(generacion, "embeber", con_cuota)
    assert generar(cliente, docente, documento_id=documento_id, tema="mitosis").status_code == 200
    assert db.query(EmbeddingFragmento).count() == 10  # los dos lotes que respondieron quedaron guardados
    total = len(db.query(DocumentoAnalizado).one().fragmentos)
    monkeypatch.setattr(generacion, "embeber", completo)
    ia["embebidos"].clear()
    assert generar(cliente, docente, documento_id=documento_id, tema="mitosis").status_code == 200
    assert sum(n for n, consulta in ia["embebidos"] if not consulta) == total - 10
    assert db.query(EmbeddingFragmento).count() == total


@pytest.fixture
def cobertura(monkeypatch):
    """Cobertura simulada en un documento que no cabe completo: cuenta cuántas veces se calcula."""
    calculos = []

    def elegir(textos):
        calculos.append(len(textos))
        return [0, len(textos) - 1]
    monkeypatch.setattr(documentos.rag, "MAX_CARACTERES_CONTEXTO_AMPLIO", 100)
    monkeypatch.setattr(documentos.rag, "_indices_por_cobertura", elegir)
    return calculos


def test_la_seleccion_por_cobertura_se_guarda(cliente, registrar, ia, cobertura):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    for datos in ({}, {}, {"capitulos": "1"}, {"capitulos": "1"}, {}):  # cada selección de capítulos tiene la suya
        assert generar(cliente, docente, documento_id=documento_id, **datos).status_code == 200
    completo, _, capitulo, _, otra_vez = ia["contextos"]
    assert len(cobertura) == 2 and cobertura[1] < cobertura[0]
    assert ia["contextos"][1] == completo == otra_vez and ia["contextos"][3] == capitulo != completo
    assert "[Fragmento 2]" in completo and "[Fragmento 3]" not in completo


def test_la_seleccion_no_se_comparte_entre_documentos(cliente, registrar, ia, cobertura):
    for nombre in ("uno", "dos"):
        docente, _ = registrar(nombre, "docente")
        assert generar(cliente, docente, documento_id=analizar(cliente, docente).json()["documento_id"]).status_code == 200
    assert len(cobertura) == 2


def test_si_no_se_puede_guardar_la_seleccion_se_genera_igual(registrar, cliente, ia, cobertura, db, monkeypatch, capsys):
    docente, _ = registrar("docente", "docente")
    documento = db.get(DocumentoAnalizado, analizar(cliente, docente).json()["documento_id"])
    monkeypatch.setattr(db, "commit", lambda: (_ for _ in ()).throw(RuntimeError("sin conexión")))
    assert documentos.contexto_de_documento(db, documento, None, None)["fragmentos_usados"] == 2
    assert "no se guardó" in capsys.readouterr().out


def test_tema_dentro_de_capitulo_que_no_lo_tiene(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    respuesta = generar(cliente, docente, documento_id=documento_id, capitulos="0", tema="ley de ohm")
    assert respuesta.status_code == 422 and "no parece estar" in respuesta.json()["detail"]


def test_combinaciones_invalidas(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    pdf = {"archivo": ("libro.pdf", PDF_MARCADORES, "application/pdf")}
    base = {"num_preguntas": 3, "nombre_examen": "x", "materia": "y"}
    assert generar(cliente, docente).status_code == 422  # ni PDF ni documento
    ambos = cliente.post("/api/generar-cuestionario", headers=docente, files=pdf, data={**base, "documento_id": documento_id})
    assert ambos.status_code == 422
    sin_documento = cliente.post("/api/generar-cuestionario", headers=docente, files=pdf, data={**base, "capitulos": "1"})
    assert sin_documento.status_code == 422
    assert generar(cliente, docente, documento_id=documento_id, capitulos="1", pagina_inicio=2).status_code == 422
    assert generar(cliente, docente, documento_id=documento_id, capitulos="9").status_code == 422
    assert generar(cliente, docente, documento_id=documento_id, capitulos="uno").status_code == 422
    assert generar(cliente, docente, documento_id=documento_id, pagina_inicio=30).status_code == 422
    assert ia["contextos"] == []


def test_documento_caducado(cliente, registrar, ia, db):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    documento = db.get(DocumentoAnalizado, documento_id)
    documento.expira = datetime.datetime(2000, 1, 1)
    db.commit()
    respuesta = generar(cliente, docente, documento_id=documento_id)
    assert respuesta.status_code == 404 and "24 horas" in respuesta.json()["detail"]
    assert documentos.borrar_vencidos(db) == 1


def test_borrar_documento_y_cuenta(cliente, registrar, ia, db):
    docente, usuario = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    generar(cliente, docente, documento_id=documento_id, tema="mitosis")
    assert cliente.delete(f"/api/documentos/{documento_id}", headers=docente).status_code == 200
    assert db.query(DocumentoAnalizado).count() == 0 and db.query(EmbeddingFragmento).count() == 0
    analizar(cliente, docente)
    cliente.request("DELETE", f"/api/usuarios/{usuario['id']}", headers=docente, json={"password": PASSWORD})
    db.expire_all()
    assert db.query(DocumentoAnalizado).count() == 0


def test_limite_de_analisis(cliente, registrar, ia, monkeypatch):
    docente, _ = registrar("docente", "docente")
    monkeypatch.setattr(documentos, "ANALISIS_DOCENTE", documentos.limites.Limite(
        "analisis_docente", 1, datetime.timedelta(hours=1), "Espera {minutos}."))
    assert analizar(cliente, docente).status_code == 200
    assert analizar(cliente, docente).status_code == 200  # el mismo PDF no cuenta
    assert analizar(cliente, docente, pdf_con_paginas(LIBRO[:3])).status_code == 429


# ---------- Análisis en segundo plano (4.3) ----------

def test_el_analisis_corre_en_segundo_plano(cliente, registrar, ia):
    docente, _ = registrar("docente", "docente")
    inicial = cliente.post("/api/documentos", headers=docente, files={"archivo": ("libro.pdf", PDF_MARCADORES, "application/pdf")})
    assert inicial.status_code == 200
    # La respuesta sale antes del análisis: ya trae las páginas, pero no los capítulos
    assert inicial.json()["estado"] == "procesando" and inicial.json()["paginas_totales"] == 12
    assert inicial.json()["capitulos"] == []
    final = cliente.get(f"/api/documentos/{inicial.json()['documento_id']}", headers=docente).json()
    assert final["estado"] == "listo" and final["error"] is None and len(final["capitulos"]) == 5


def test_no_se_genera_mientras_se_analiza(cliente, registrar, ia, db):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    documento = db.get(DocumentoAnalizado, documento_id)
    documento.estado = "procesando"
    db.commit()
    respuesta = generar(cliente, docente, documento_id=documento_id)
    assert respuesta.status_code == 409 and "leyendo" in respuesta.json()["detail"]
    assert ia["contextos"] == []


def test_pdf_sin_texto_termina_en_error_y_se_puede_repetir(cliente, registrar, ia, db):
    docente, _ = registrar("docente", "docente")
    escaneo = pdf_con_paginas([" "] * 3)
    datos = analizar(cliente, docente, escaneo).json()
    assert datos["estado"] == "error" and "texto" in datos["error"]
    respuesta = generar(cliente, docente, documento_id=datos["documento_id"])
    assert respuesta.status_code == 422 and "texto" in respuesta.json()["detail"]
    # Subir el mismo PDF otra vez repite el análisis (no se queda con el error)
    otra = analizar(cliente, docente, escaneo).json()
    assert otra["documento_id"] != datos["documento_id"] and db.query(DocumentoAnalizado).count() == 1


def test_analisis_interrumpido_se_repite(cliente, registrar, ia, db):
    docente, _ = registrar("docente", "docente")
    documento_id = analizar(cliente, docente).json()["documento_id"]
    documento = db.get(DocumentoAnalizado, documento_id)
    documento.estado = "procesando"  # p. ej. el servidor se reinició a mitad del análisis
    documento.creado -= documentos.TIEMPO_MAXIMO_ANALISIS + datetime.timedelta(minutes=1)
    db.commit()
    datos = cliente.get(f"/api/documentos/{documento_id}", headers=docente).json()
    assert datos["estado"] == "error" and "interrumpió" in datos["error"]
    nuevo = analizar(cliente, docente).json()
    assert nuevo["estado"] == "listo" and nuevo["documento_id"] != documento_id


def test_si_lo_borran_mientras_se_analiza_no_falla(db):
    documentos.procesar_documento("no-existe", PDF_MARCADORES)
    assert db.query(DocumentoAnalizado).count() == 0


def test_capitulos_de_la_ia_con_niveles(cliente, registrar, ia, monkeypatch):
    """Los anexos y problemas (nivel 2) quedan dentro de su capítulo, que no termina donde empiezan."""
    docente, _ = registrar("docente", "docente")
    monkeypatch.setattr(generacion, "detectar_capitulos", lambda encabezados: [
        {"titulo": "Capítulo 1", "pagina": 1, "nivel": 1}, {"titulo": "Problemas", "pagina": 8, "nivel": 2},
        {"titulo": "Capítulo 2", "pagina": 11, "nivel": 1}])
    datos = analizar(cliente, docente, pdf_con_paginas(LIBRO * 2)).json()
    assert [(c["titulo"], c["nivel"], c["pagina_inicio"], c["pagina_fin"]) for c in datos["capitulos"]] == [
        ("Capítulo 1", 1, 1, 10), ("Problemas", 2, 8, 10), ("Capítulo 2", 1, 11, 24)]


def test_prompt_de_capitulos():
    prompt = generacion.construir_prompt_capitulos(["Indice", "", "Capitulo 1. Celulas"])
    assert "[Página 1] Indice" in prompt and "[Página 3] Capitulo 1. Celulas" in prompt and "[Página 2]" not in prompt
