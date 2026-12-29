"""Documentos largos, fase 3: analizar primero, generar después.

- POST /api/documentos lee el PDF una sola vez: páginas, páginas sin texto (¿escaneado?), capítulos y
  fragmentos de todo el documento. Los capítulos salen de los marcadores del PDF; si no tiene y es largo,
  Gemini los detecta con las primeras líneas de cada página. Si no se pueden obtener, queda el rango de
  páginas.
- Se guarda en Postgres (documentos_analizados) DURACION horas; si el mismo docente sube el mismo PDF
  (mismo sha256) se reutiliza. Nunca se comparte entre docentes. Se guarda el texto, no el archivo.
- generar-cuestionario acepta documento_id con capítulos, páginas y/o tema (ver contexto_de_documento).
  Los embeddings de Gemini de cada fragmento se calculan una vez y se guardan (embeddings_fragmentos).
  Sin tema, los fragmentos elegidos por cobertura también se guardan (`selecciones`): calcularlos tarda varios
  segundos y el resultado siempre es el mismo.
- 4.3: la petición solo valida el PDF y cuenta sus páginas; la lectura del texto y la detección de capítulos
  corren en segundo plano (BackgroundTasks). El frontend consulta GET /api/documentos/{id} hasta que el
  estado pase de "procesando" a "listo" o "error".
"""
import datetime
import hashlib
import io
import itertools
import secrets

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile
from pypdf import PdfReader
from sqlalchemy.orm import Session

import limites
import rag
from auth import docente_actual
from database import DocumentoAnalizado, EmbeddingFragmento, SessionLocal, Usuario, ahora_utc, get_db

DURACION = datetime.timedelta(hours=24)
MAX_TAMANO_PDF = 25 * 1024 * 1024        # 25 MB (el mismo límite que muestra el frontend)
MAX_PAGINAS = 600                        # más que esto no se analiza completo (queda el rango de páginas)
MAX_DOCUMENTOS_POR_DOCENTE = 10          # se conservan los más recientes
MIN_PAGINAS_CAPITULOS_IA = 20            # documentos más cortos no necesitan capítulos
MAX_CAPITULOS = 80
CARACTERES_ENCABEZADO = 120              # de cada página, para que Gemini detecte los capítulos
MIN_TEXTO_PAGINA = 20                    # menos que esto: página sin texto (imagen o escaneo)
TIEMPO_MAXIMO_ANALISIS = datetime.timedelta(minutes=10)  # más que esto procesando: se interrumpió (reinicio)

PROCESANDO, LISTO, ERROR = "procesando", "listo", "error"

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


def contar_paginas(contenido: bytes) -> int:
    """Lo único que se hace antes de responder: abrir el PDF y contar sus páginas. Lanza DocumentoMuyLargo."""
    total = len(PdfReader(io.BytesIO(contenido)).pages)
    if total > MAX_PAGINAS:
        raise DocumentoMuyLargo(
            f"El PDF tiene {total} páginas: se analizan documentos de hasta {MAX_PAGINAS}. "
            "Puedes generar igual indicando las páginas del capítulo que quieres evaluar.")
    return total


def analizar_pdf(contenido: bytes) -> dict:
    """Lee el PDF completo. Lanza DocumentoMuyLargo o rag.DocumentoSinTexto."""
    contar_paginas(contenido)
    lector = PdfReader(io.BytesIO(contenido))
    total = len(lector.pages)
    paginas = rag.quitar_encabezados([rag._normalizar(pagina.extract_text() or "") for pagina in lector.pages])
    if len("".join(paginas).strip()) < 50:
        raise rag.DocumentoSinTexto("El PDF no contiene texto que se pueda leer (¿es un escaneo o una imagen?).")

    capitulos, origen = capitulos_de_marcadores(lector), "marcadores"
    if not capitulos and total >= MIN_PAGINAS_CAPITULOS_IA:
        try:
            from generacion import detectar_capitulos
            encabezados = [" ".join(p.split())[:CARACTERES_ENCABEZADO] for p in paginas]
            capitulos = [{"nivel": 1, **c} for c in detectar_capitulos(encabezados)]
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

def estado_de(documento: DocumentoAnalizado) -> str:
    """procesando | listo | error. Un análisis que lleva demasiado procesando se interrumpió: error."""
    estado = documento.estado or LISTO
    if estado == PROCESANDO and documento.creado < ahora_utc() - TIEMPO_MAXIMO_ANALISIS:
        return ERROR
    return estado


def datos_documento(documento: DocumentoAnalizado) -> dict:
    estado = estado_de(documento)
    error = None
    if estado == ERROR:
        error = documento.error or "El análisis del documento se interrumpió. Vuelve a elegir el PDF."
    return {
        "documento_id": documento.id,
        "estado": estado,
        "error": error,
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


def documento_de(db: Session, documento_id: str, usuario: Usuario, listo: bool = False) -> DocumentoAnalizado:
    """
    El documento vigente del docente, o 404 (no existe, es de otro o caducó: lo mismo para no revelar nada).
    Con `listo`, además 409 si aún se analiza y 422 si el análisis falló.
    """
    documento = db.query(DocumentoAnalizado).filter(
        DocumentoAnalizado.id == documento_id, DocumentoAnalizado.usuario_id == usuario.id,
        DocumentoAnalizado.expira > ahora_utc()).first()
    if documento is None:
        raise HTTPException(status_code=404, detail="El documento ya no está disponible (se guarda 24 horas). Vuelve a subir el PDF.")
    if listo:
        estado = estado_de(documento)
        if estado == PROCESANDO:
            raise HTTPException(status_code=409, detail="El documento aún se está leyendo. Espera unos segundos e inténtalo de nuevo.")
        if estado == ERROR:
            raise HTTPException(status_code=422, detail=datos_documento(documento)["error"])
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


def _embeddings_con_cache(db: Session, documento: DocumentoAnalizado, indices: list[int]) -> list[np.ndarray]:
    """
    Embeddings de los fragmentos `indices` del documento, en ese orden: los guardados, y los que falten se piden.
    Cada lote se guarda al recibirlo: si la cuota de Gemini se acaba a la mitad, el siguiente intento sigue desde
    ahí. En ese caso devuelve solo los primeros, hasta el primero que falta.
    """
    guardados = {fila.indice: np.frombuffer(fila.vector, dtype=np.float32) for fila in db.query(EmbeddingFragmento).filter(
        EmbeddingFragmento.documento_id == documento.id, EmbeddingFragmento.indice.in_(indices))}
    faltan = [i for i in indices if i not in guardados]

    def guardar(inicio: int, vectores: np.ndarray):
        for i, vector in zip(faltan[inicio:], np.asarray(vectores, dtype=np.float32)):
            guardados[i] = vector
            db.add(EmbeddingFragmento(documento_id=documento.id, indice=i, vector=vector.tobytes()))
        db.commit()

    if faltan:
        rag.embeber_por_lotes([documento.fragmentos[i]["texto"] for i in faltan], al_recibir=guardar)
    return [guardados[i] for i in itertools.takewhile(guardados.__contains__, indices)]


def _cobertura_con_cache(db: Session, documento_id: str, textos: list[str]) -> list[int]:
    """
    rag._indices_por_cobertura, guardado por documento y por los textos entre los que se eligió (cada combinación
    de capítulos o páginas tiene la suya). Si no se puede guardar, se usa igual y se calculará la próxima vez.
    """
    clave = hashlib.sha256("\x00".join(textos).encode("utf-8", "surrogatepass")).hexdigest()[:16]
    guardadas = db.query(DocumentoAnalizado.selecciones).filter(DocumentoAnalizado.id == documento_id).scalar() or {}
    if clave in guardadas:
        return guardadas[clave]
    indices = rag._indices_por_cobertura(textos)
    try:
        # Se vuelve a leer: el cálculo tarda y otra generación pudo guardar la suya mientras tanto
        guardadas = db.query(DocumentoAnalizado.selecciones).filter(DocumentoAnalizado.id == documento_id).scalar() or {}
        db.query(DocumentoAnalizado).filter(DocumentoAnalizado.id == documento_id).update(
            {"selecciones": {**guardadas, clave: indices}}, synchronize_session=False)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"AVISO documentos: no se guardó la selección de fragmentos ({e})")
    return indices


def contexto_de_documento(db: Session, documento: DocumentoAnalizado, paginas: set[int] | None, tema: str | None) -> dict:
    """
    Como rag.construir_contexto, pero desde un documento analizado: solo los fragmentos que empiezan en
    `paginas` (None = todos), con los embeddings guardados. Lanza DocumentoSinTexto o TemaNoEncontrado.
    """
    todos, documento_id, paginas_totales = documento.fragmentos or [], documento.id, documento.paginas_totales
    elegibles = [i for i, f in enumerate(todos) if paginas is None or f["pagina"] in paginas]
    fragmentos = [todos[i] for i in elegibles]
    if len("".join(f["texto"] for f in fragmentos).strip()) < 50:
        raise rag.DocumentoSinTexto("Las páginas elegidas no contienen texto que se pueda leer (¿son imágenes o un escaneo?).")
    resultado = rag.seleccionar_contexto(
        fragmentos, tema, embeber_pool=lambda pool: _embeddings_con_cache(db, documento, [elegibles[i] for i in pool]),
        cobertura=lambda textos: _cobertura_con_cache(db, documento_id, textos))
    resultado.update(
        pagina_inicio=min(paginas) if paginas else 1,
        pagina_fin=max(paginas) if paginas else paginas_totales,
        paginas_totales=paginas_totales,
    )
    return resultado


# ---------- Endpoints ----------

def procesar_documento(documento_id: str, contenido: bytes):
    """
    Tarea en segundo plano (4.3): lee el texto y los capítulos y deja el documento "listo", o "error" con un
    mensaje para el docente. Usa su propia sesión: la de la petición ya se cerró.
    """
    db = SessionLocal()
    try:
        try:
            analisis, error = analizar_pdf(contenido), None
            print(f"INFO documentos: {analisis['paginas_totales']} páginas, {len(analisis['fragmentos'])} fragmentos "
                  f"({sum(bool(f.get('ruido')) for f in analisis['fragmentos'])} de ruido), "
                  f"{len(analisis['capitulos'])} capítulos ({analisis['origen_capitulos']})")
        except (DocumentoMuyLargo, rag.DocumentoSinTexto) as e:
            analisis, error = None, str(e)
        except Exception as e:
            print(f"ERROR al analizar el PDF: {e}")
            analisis, error = None, "No se pudo leer el PDF. Verifica que no esté dañado o protegido."
        documento = db.get(DocumentoAnalizado, documento_id)
        if documento is None:
            return  # el docente lo borró (o subió otros) mientras se analizaba
        if analisis:
            for campo, valor in analisis.items():
                setattr(documento, campo, valor)
            documento.estado = LISTO
        else:
            documento.estado, documento.error = ERROR, error
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"ERROR al guardar el análisis del PDF: {e}")
    finally:
        db.close()


@router.post("")
def analizar_documento(request: Request, tareas: BackgroundTasks, archivo: UploadFile = File(...),
                       usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """
    Docente: empieza a analizar un PDF (estado "procesando"; ver procesar_documento) o reutiliza el análisis
    del mismo archivo. Consultar GET /api/documentos/{id} hasta que esté "listo".
    """
    contenido = leer_pdf_subido(archivo)
    huella = hashlib.sha256(contenido).hexdigest()
    ahora = ahora_utc()
    mismos = db.query(DocumentoAnalizado).filter(
        DocumentoAnalizado.usuario_id == usuario.id, DocumentoAnalizado.hash_pdf == huella,
        DocumentoAnalizado.expira > ahora).all()
    existente = next((d for d in mismos if estado_de(d) != ERROR), None)
    if existente:
        existente.expira = ahora + DURACION
        existente.nombre_archivo = archivo.filename
        db.commit()
        return datos_documento(existente)
    _borrar(db, [d.id for d in mismos])  # análisis fallidos o interrumpidos del mismo PDF: se repiten

    limite = [(ANALISIS_DOCENTE, str(usuario.id))]
    limites.exigir(db, limite)
    try:
        total = contar_paginas(contenido)
    except DocumentoMuyLargo as e:
        # 422: el archivo es válido pero demasiado largo para analizarlo (se puede generar con un rango)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        print(f"ERROR al abrir el PDF: {e}")
        raise HTTPException(status_code=400, detail="No se pudo leer el PDF. Verifica que no esté dañado o protegido.")
    limites.anotar(db, limite)

    # Solo los más recientes de cada docente (este nuevo cuenta como uno)
    viejos = [fila.id for fila in db.query(DocumentoAnalizado.id).filter(DocumentoAnalizado.usuario_id == usuario.id)
              .order_by(DocumentoAnalizado.creado.desc()).offset(MAX_DOCUMENTOS_POR_DOCENTE - 1)]
    _borrar(db, viejos)
    documento = DocumentoAnalizado(id=secrets.token_urlsafe(16), usuario_id=usuario.id, hash_pdf=huella,
                                   nombre_archivo=archivo.filename, creado=ahora, expira=ahora + DURACION,
                                   paginas_totales=total, paginas_sin_texto=0, capitulos=[], fragmentos=[],
                                   origen_capitulos="ninguno", estado=PROCESANDO)
    db.add(documento)
    db.commit()
    tareas.add_task(procesar_documento, documento.id, contenido)
    return datos_documento(documento)


@router.get("/{documento_id}")
def obtener_documento(documento_id: str, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    return datos_documento(documento_de(db, documento_id, usuario))


@router.delete("/{documento_id}")
def borrar_documento(documento_id: str, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    _borrar(db, [documento_de(db, documento_id, usuario).id])
    db.commit()
    return {"mensaje": "Documento borrado."}
