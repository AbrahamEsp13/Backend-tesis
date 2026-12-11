"""Documentos largos, fase 3: analizar primero, generar después.

- POST /api/documentos lee el PDF una sola vez: páginas, páginas sin texto (¿escaneado?), capítulos y
  fragmentos de todo el documento. Los capítulos salen de los marcadores del PDF; si no tiene y es largo,
  Gemini los detecta con las primeras líneas de cada página. Si no se pueden obtener, queda el rango de
  páginas.
- Se guarda en Postgres (documentos_analizados) DURACION horas; si el mismo docente sube el mismo PDF
  (mismo sha256) se reutiliza. Nunca se comparte entre docentes. Se guarda el texto, no el archivo.
- generar-cuestionario acepta documento_id con capítulos, páginas y/o tema (ver contexto_de_documento).
  Los embeddings de Gemini de cada fragmento se calculan una vez y se guardan (embeddings_fragmentos).
"""
import datetime
import hashlib
import io
import secrets

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pypdf import PdfReader
from sqlalchemy.orm import Session

import limites
import rag
from auth import docente_actual
from database import DocumentoAnalizado, EmbeddingFragmento, Usuario, ahora_utc, get_db

DURACION = datetime.timedelta(hours=24)
MAX_TAMANO_PDF = 25 * 1024 * 1024        # 25 MB (el mismo límite que muestra el frontend)
MAX_PAGINAS = 600                        # más que esto no se analiza completo (queda el rango de páginas)
MAX_DOCUMENTOS_POR_DOCENTE = 10          # se conservan los más recientes
MIN_PAGINAS_CAPITULOS_IA = 20            # documentos más cortos no necesitan capítulos
MAX_CAPITULOS = 80
CARACTERES_ENCABEZADO = 120              # de cada página, para que Gemini detecte los capítulos
MIN_TEXTO_PAGINA = 20                    # menos que esto: página sin texto (imagen o escaneo)

ANALISIS_DOCENTE = limites.Limite(
    "analisis_docente", 30, datetime.timedelta(hours=1),
    "Analizaste muchos documentos en poco tiempo. Espera {minutos} e inténtalo de nuevo.")

router = APIRouter(prefix="/api/documentos", tags=["documentos"])


class DocumentoMuyLargo(ValueError):
    """El PDF tiene más de MAX_PAGINAS páginas."""


# ---------- Lectura ----------

def leer_pdf_subido(archivo: UploadFile) -> bytes:
    """El contenido del PDF subido, o HTTPException (413 si pesa demasiado, 400 si no es un PDF)."""
    contenido = archivo.file.read(MAX_TAMANO_PDF + 1)
    if len(contenido) > MAX_TAMANO_PDF:
        raise HTTPException(status_code=413, detail="El PDF supera el límite de 25 MB.")
    if not (archivo.filename or "").lower().endswith(".pdf") or not contenido.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="El archivo debe ser un PDF válido.")
    return contenido


def capitulos_de_marcadores(lector: PdfReader) -> list[dict]:
    """[{titulo, nivel, pagina}] de los marcadores del PDF (dos niveles: capítulos y secciones)."""
    resultado = []

    def recorrer(items, nivel):
        for item in items:
            if isinstance(item, list):  # los hijos van en una lista justo después de su padre
                if nivel < 2:
                    recorrer(item, nivel + 1)
                continue
            try:
                indice = lector.get_destination_page_number(item)
            except Exception:
                continue
            titulo = " ".join(str(getattr(item, "title", "") or "").split())[:150]
            if titulo and indice is not None and indice >= 0:
                resultado.append({"titulo": titulo, "nivel": nivel, "pagina": indice + 1})

    try:
        recorrer(lector.outline, 1)
    except Exception as e:
        print(f"AVISO documentos: no se pudieron leer los marcadores ({e})")
        return []
    return resultado


def completar_capitulos(capitulos: list[dict], total: int) -> list[dict]:
    """
    Ordena, quita repetidos y agrega pagina_fin: termina donde empieza el siguiente del mismo nivel o
    superior. Si son demasiados, se quedan los de primer nivel (y, si aún sobran, los primeros).
    """
    capitulos = sorted((c for c in capitulos if 1 <= c["pagina"] <= total), key=lambda c: (c["pagina"], c["nivel"]))
    unicos, vistos = [], set()
    for c in capitulos:
        if (c["titulo"], c["pagina"]) not in vistos:
            vistos.add((c["titulo"], c["pagina"]))
            unicos.append(c)
    if len(unicos) > MAX_CAPITULOS:
        unicos = [c for c in unicos if c["nivel"] == 1][:MAX_CAPITULOS]
    resultado = []
    for i, c in enumerate(unicos):
        siguiente = next((d["pagina"] for d in unicos[i + 1:] if d["nivel"] <= c["nivel"]), total + 1)
        resultado.append({"titulo": c["titulo"], "nivel": c["nivel"], "pagina_inicio": c["pagina"],
                          "pagina_fin": max(c["pagina"], siguiente - 1)})
    return resultado


def analizar_pdf(contenido: bytes) -> dict:
    """Lee el PDF completo. Lanza DocumentoMuyLargo o rag.DocumentoSinTexto."""
    lector = PdfReader(io.BytesIO(contenido))
    total = len(lector.pages)
    if total > MAX_PAGINAS:
        raise DocumentoMuyLargo(
            f"El PDF tiene {total} páginas: se analizan documentos de hasta {MAX_PAGINAS}. "
            "Puedes generar igual indicando las páginas del capítulo que quieres evaluar.")
    paginas = [rag._normalizar(pagina.extract_text() or "") for pagina in lector.pages]
    if len("".join(paginas).strip()) < 50:
        raise rag.DocumentoSinTexto("El PDF no contiene texto que se pueda leer (¿es un escaneo o una imagen?).")

    capitulos, origen = capitulos_de_marcadores(lector), "marcadores"
    if not capitulos and total >= MIN_PAGINAS_CAPITULOS_IA:
        try:
            from generacion import detectar_capitulos
            encabezados = [" ".join(p.split())[:CARACTERES_ENCABEZADO] for p in paginas]
            capitulos = [{**c, "nivel": 1} for c in detectar_capitulos(encabezados)]
            origen = "ia"
        except Exception as e:
            print(f"AVISO documentos: Gemini no detectó los capítulos ({e})")
            capitulos = []
    capitulos = completar_capitulos(capitulos, total)
    return {
        "paginas_totales": total,
        "paginas_sin_texto": sum(len(p.strip()) < MIN_TEXTO_PAGINA for p in paginas),
        "capitulos": capitulos,
        "origen_capitulos": origen if capitulos else "ninguno",
        "fragmentos": rag.fragmentos_de_paginas(paginas),
    }


# ---------- Guardado ----------

def datos_documento(documento: DocumentoAnalizado) -> dict:
    return {
        "documento_id": documento.id,
        "nombre_archivo": documento.nombre_archivo,
        "paginas_totales": documento.paginas_totales,
        "paginas_sin_texto": documento.paginas_sin_texto,
        "capitulos": [{"indice": i, **c} for i, c in enumerate(documento.capitulos or [])],
        "origen_capitulos": documento.origen_capitulos,
        "expira": documento.expira.isoformat() + "Z",
    }


def _borrar(db: Session, ids: list[str]):
    if ids:
        db.query(EmbeddingFragmento).filter(EmbeddingFragmento.documento_id.in_(ids)).delete(synchronize_session=False)
        db.query(DocumentoAnalizado).filter(DocumentoAnalizado.id.in_(ids)).delete(synchronize_session=False)


def borrar_vencidos(db: Session, ahora: datetime.datetime | None = None) -> int:
    """Lo llama el ciclo de avisos: borra los documentos caducados y sus embeddings."""
    ids = [fila.id for fila in db.query(DocumentoAnalizado.id).filter(DocumentoAnalizado.expira <= (ahora or ahora_utc()))]
    _borrar(db, ids)
    db.commit()
    return len(ids)


def borrar_de_usuario(db: Session, usuario_id: int):
    """Al eliminar la cuenta (sin commit: lo hace quien llama)."""
    _borrar(db, [fila.id for fila in db.query(DocumentoAnalizado.id).filter(DocumentoAnalizado.usuario_id == usuario_id)])


def documento_de(db: Session, documento_id: str, usuario: Usuario) -> DocumentoAnalizado:
    """El documento vigente del docente, o 404 (no existe, es de otro o caducó: lo mismo para no revelar nada)."""
    documento = db.query(DocumentoAnalizado).filter(
        DocumentoAnalizado.id == documento_id, DocumentoAnalizado.usuario_id == usuario.id,
        DocumentoAnalizado.expira > ahora_utc()).first()
    if documento is None:
        raise HTTPException(status_code=404, detail="El documento ya no está disponible (se guarda 24 horas). Vuelve a subir el PDF.")
    return documento


# ---------- Selección y contexto ----------

def paginas_de_seleccion(documento: DocumentoAnalizado, capitulos: str | None, inicio: int | None,
                         fin: int | None) -> tuple[set[int] | None, list[str]]:
    """
    Las páginas elegidas (None = todo el documento) y los títulos de los capítulos elegidos.
    `capitulos`: índices separados por comas. Lanza rag.RangoInvalido.
    """
    if capitulos:
        try:
            indices = sorted({int(x) for x in capitulos.split(",") if x.strip()})
        except ValueError:
            raise rag.RangoInvalido("Los capítulos elegidos no son válidos.")
        lista = documento.capitulos or []
        if not indices or any(not 0 <= i < len(lista) for i in indices):
            raise rag.RangoInvalido("Los capítulos elegidos no son válidos. Vuelve a elegirlos.")
        paginas = set()
        for i in indices:
            paginas.update(range(lista[i]["pagina_inicio"], lista[i]["pagina_fin"] + 1))
        return paginas, [lista[i]["titulo"] for i in indices]
    if inicio or fin:
        desde, hasta = rag.validar_rango(documento.paginas_totales, inicio, fin)
        return set(range(desde, hasta + 1)), []
    return None, []


def _embeddings_con_cache(db: Session, documento: DocumentoAnalizado, indices: list[int]) -> np.ndarray:
    """Embeddings de los fragmentos `indices` del documento: los guardados, y los que falten se piden y guardan."""
    from generacion import embeber
    guardados = {fila.indice: np.frombuffer(fila.vector, dtype=np.float32) for fila in db.query(EmbeddingFragmento).filter(
        EmbeddingFragmento.documento_id == documento.id, EmbeddingFragmento.indice.in_(indices))}
    faltan = [i for i in indices if i not in guardados]
    if faltan:
        nuevos = embeber([documento.fragmentos[i]["texto"] for i in faltan]).astype(np.float32)
        for i, vector in zip(faltan, nuevos):
            guardados[i] = vector
            db.add(EmbeddingFragmento(documento_id=documento.id, indice=i, vector=vector.tobytes()))
        db.commit()
    return np.vstack([guardados[i] for i in indices]).astype(float)


def contexto_de_documento(db: Session, documento: DocumentoAnalizado, paginas: set[int] | None, tema: str | None) -> dict:
    """
    Como rag.construir_contexto, pero desde un documento analizado: solo los fragmentos que empiezan en
    `paginas` (None = todos), con los embeddings guardados. Lanza DocumentoSinTexto o TemaNoEncontrado.
    """
    todos = documento.fragmentos or []
    elegibles = [i for i, f in enumerate(todos) if paginas is None or f["pagina"] in paginas]
    fragmentos = [todos[i] for i in elegibles]
    if len("".join(f["texto"] for f in fragmentos).strip()) < 50:
        raise rag.DocumentoSinTexto("Las páginas elegidas no contienen texto que se pueda leer (¿son imágenes o un escaneo?).")
    resultado = rag.seleccionar_contexto(
        fragmentos, tema, embeber_pool=lambda pool: _embeddings_con_cache(db, documento, [elegibles[i] for i in pool]))
    resultado.update(
        pagina_inicio=min(paginas) if paginas else 1,
        pagina_fin=max(paginas) if paginas else documento.paginas_totales,
        paginas_totales=documento.paginas_totales,
    )
    return resultado


# ---------- Endpoints ----------

@router.post("")
def analizar_documento(request: Request, archivo: UploadFile = File(...), usuario: Usuario = Depends(docente_actual),
                       db: Session = Depends(get_db)):
    """Docente: analiza un PDF (o reutiliza el análisis del mismo archivo) y devuelve páginas y capítulos."""
    contenido = leer_pdf_subido(archivo)
    huella = hashlib.sha256(contenido).hexdigest()
    ahora = ahora_utc()
    existente = db.query(DocumentoAnalizado).filter(
        DocumentoAnalizado.usuario_id == usuario.id, DocumentoAnalizado.hash_pdf == huella,
        DocumentoAnalizado.expira > ahora).first()
    if existente:
        existente.expira = ahora + DURACION
        existente.nombre_archivo = archivo.filename
        db.commit()
        return datos_documento(existente)

    limite = [(ANALISIS_DOCENTE, str(usuario.id))]
    limites.exigir(db, limite)
    limites.anotar(db, limite)
    try:
        analisis = analizar_pdf(contenido)
    except (DocumentoMuyLargo, rag.DocumentoSinTexto) as e:
        # 422: el archivo es válido pero demasiado largo para analizarlo (se puede generar con un rango)
        raise HTTPException(status_code=422 if isinstance(e, DocumentoMuyLargo) else 400, detail=str(e))
    except Exception as e:
        print(f"ERROR al analizar el PDF: {e}")
        raise HTTPException(status_code=400, detail="No se pudo leer el PDF. Verifica que no esté dañado o protegido.")
    print(f"INFO documentos: {analisis['paginas_totales']} páginas, {len(analisis['fragmentos'])} fragmentos, "
          f"{len(analisis['capitulos'])} capítulos ({analisis['origen_capitulos']})")

    # Solo los más recientes de cada docente (este nuevo cuenta como uno)
    viejos = [fila.id for fila in db.query(DocumentoAnalizado.id).filter(DocumentoAnalizado.usuario_id == usuario.id)
              .order_by(DocumentoAnalizado.creado.desc()).offset(MAX_DOCUMENTOS_POR_DOCENTE - 1)]
    _borrar(db, viejos)
    documento = DocumentoAnalizado(id=secrets.token_urlsafe(16), usuario_id=usuario.id, hash_pdf=huella,
                                   nombre_archivo=archivo.filename, creado=ahora, expira=ahora + DURACION, **analisis)
    db.add(documento)
    db.commit()
    return datos_documento(documento)


@router.get("/{documento_id}")
def obtener_documento(documento_id: str, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    return datos_documento(documento_de(db, documento_id, usuario))


@router.delete("/{documento_id}")
def borrar_documento(documento_id: str, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    _borrar(db, [documento_de(db, documento_id, usuario).id])
    db.commit()
    return {"mensaje": "Documento borrado."}
