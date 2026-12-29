"""6.3 Guía de estudio antes del examen.

Un resumen por temas del material, sin preguntas ni respuestas, para estudiar antes de presentar.

- Solo si el docente la activa en Configurar (`guia_estudio`). El docente siempre puede verla (vista previa).
- El documento PDF no se guarda: la guía se escribe con los fragmentos del documento de donde salieron las
  preguntas (`fuente.fragmento`, o la cita si la pregunta es anterior a ese campo), es decir, con el material
  que cubre el examen. A la IA no se le envían las preguntas ni sus respuestas.
- Se genera la primera vez que alguien la abre y se guarda (`guia_json`) con la firma de sus fragmentos: si
  el docente edita el examen y cambian los fragmentos, se vuelve a generar sola. No gasta créditos.
- El docente puede pedir otra redacción (MAX_REGENERACIONES al día por examen).
"""
import hashlib

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

import clases
import generacion
from auth import usuario_actual
from database import Cuestionario, Usuario, ahora_utc, get_db

router = APIRouter(tags=["guia"])

MAX_CARACTERES = 40000   # del material que se envía a la IA
MAX_TEMAS = 8
MAX_IDEAS = 6
MAX_REGENERACIONES = 3   # "Volver a generar" por examen y por día


# ---------- Lógica (sin FastAPI, para probarla directo) ----------

def fragmentos_del_examen(preguntas: list) -> list[dict]:
    """
    Los fragmentos del material de las preguntas, sin repetir y en el orden del documento:
    [{numero, texto, pagina, pagina_fin}]. Los que no caben en MAX_CARACTERES se dejan fuera.
    """
    vistos, encontrados = set(), []
    for pregunta in preguntas or []:
        fuente = pregunta.get("fuente") or {}
        texto = (fuente.get("fragmento") or fuente.get("texto") or "").strip()
        if not texto or texto in vistos:
            continue
        vistos.add(texto)
        encontrados.append({"texto": texto, "pagina": fuente.get("pagina"), "pagina_fin": fuente.get("pagina_fin")})
    encontrados.sort(key=lambda f: (f["pagina"] is None, f["pagina"] or 0))
    fragmentos, total = [], 0
    for f in encontrados:
        if total + len(f["texto"]) > MAX_CARACTERES:
            continue
        total += len(f["texto"])
        fragmentos.append({"numero": len(fragmentos) + 1, **f})
    return fragmentos


def firma(fragmentos: list[dict]) -> str:
    return hashlib.sha256("\n\n".join(f["texto"] for f in fragmentos).encode("utf-8")).hexdigest()


def huella(texto: str) -> str:
    """Identifica un fragmento por su texto (6.4: así se sabe a qué tema de la guía pertenece cada pregunta)."""
    return hashlib.sha256(texto.strip().encode("utf-8")).hexdigest()[:16]


def construir_prompt(nombre: str, materia: str | None, fragmentos: list[dict]) -> str:
    def encabezado(f):
        return f"[Fragmento {f['numero']}]" + (f" (página {f['pagina']})" if f["pagina"] is not None else "")
    material = "\n\n".join(f"{encabezado(f)}\n{f['texto']}" for f in fragmentos)
    return f"""Eres un docente que prepara una guía de estudio para sus estudiantes antes de un examen.

Examen: {nombre}{f" ({materia})" if materia else ""}

MATERIAL (fragmentos del documento del curso):
{material}

Escribe una guía de estudio con SOLO este material:
- "introduccion": 1 o 2 oraciones sobre de qué trata el material y cómo usar la guía.
- "temas": de 2 a {MAX_TEMAS} temas, en el orden del material. Cada uno con:
  - "titulo": breve (máximo 8 palabras).
  - "resumen": de 2 a 4 oraciones que expliquen el tema con claridad.
  - "ideas_clave": de 2 a {MAX_IDEAS} ideas cortas que conviene recordar (definiciones, diferencias, pasos, datos).
  - "fragmentos": los números de los fragmentos en que se basa el tema.
REGLAS:
- No escribas preguntas, ejercicios, ni respuestas de examen, y no menciones qué se va a preguntar.
- No inventes nada que no esté en el material. Español claro, al nivel del material, sin formato Markdown."""


def _texto(valor, maximo: int) -> str:
    return " ".join(str(valor or "").split())[:maximo]


def validar_guia(datos: dict, fragmentos: list[dict]) -> dict:
    """Normaliza la salida de la IA y agrega las páginas de cada tema. Lanza RespuestaInvalida si no sirve."""
    por_numero = {f["numero"]: f for f in fragmentos}
    temas = []
    for tema in (datos.get("temas") or [])[:MAX_TEMAS]:
        if not isinstance(tema, dict):
            continue
        titulo, resumen = _texto(tema.get("titulo"), 120), _texto(tema.get("resumen"), 1200)
        if not titulo or not resumen:
            continue
        ideas = [_texto(i, 300) for i in (tema.get("ideas_clave") or []) if _texto(i, 300)][:MAX_IDEAS]
        usados = [por_numero[n] for n in (tema.get("fragmentos") or []) if isinstance(n, int) and n in por_numero]
        paginas = sorted({p for f in usados for p in (f["pagina"], f["pagina_fin"] or f["pagina"]) if p is not None})
        temas.append({"titulo": titulo, "resumen": resumen, "ideas_clave": ideas,
                      "paginas": [paginas[0], paginas[-1]] if paginas else None,
                      "huellas": [huella(f["texto"]) for f in usados]})
    if not temas:
        raise generacion.RespuestaInvalida("La IA no devolvió una guía utilizable. Intenta de nuevo.")
    return {"introduccion": _texto(datos.get("introduccion"), 600), "temas": temas}


def generar(cuestionario: Cuestionario, fragmentos: list[dict]) -> dict:
    datos = generacion.generar_guia(construir_prompt(
        cuestionario.nombre_examen or cuestionario.nombre_documento, cuestionario.materia, fragmentos))
    return validar_guia(datos, fragmentos)


def guia_vigente(cuestionario: Cuestionario, db: Session, forzar: bool = False) -> dict:
    """La guía guardada si sigue al día con los fragmentos del examen; si no (o `forzar`), una nueva."""
    fragmentos = fragmentos_del_examen(cuestionario.preguntas_json)
    if not fragmentos:
        raise HTTPException(status_code=409, detail="Este examen no tiene material del documento (sus preguntas no tienen fuente): no se puede hacer una guía.")
    guardada = cuestionario.guia_json or {}
    actual = firma(fragmentos)
    if not forzar and guardada.get("firma") == actual and guardada.get("temas"):
        return guardada
    try:
        nueva = generar(cuestionario, fragmentos)
    except generacion.RespuestaInvalida as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        print(f"ERROR al generar la guía de estudio: {e}")
        raise HTTPException(status_code=502, detail="El servicio de IA no respondió correctamente. Intenta de nuevo en unos minutos.")
    ahora = ahora_utc()
    hoy = ahora.date().isoformat()
    regeneraciones = guardada.get("regeneraciones", 0) if guardada.get("dia") == hoy else 0
    cuestionario.guia_json = {**nueva, "firma": actual, "fecha": ahora.isoformat(), "dia": hoy,
                              "regeneraciones": regeneraciones + (1 if forzar else 0)}
    db.commit()
    print(f"INFO guía de estudio: examen {cuestionario.id}, {len(nueva['temas'])} temas con {len(fragmentos)} fragmentos")
    return cuestionario.guia_json


def regeneraciones_restantes(cuestionario: Cuestionario) -> int:
    guardada = cuestionario.guia_json or {}
    usadas = guardada.get("regeneraciones", 0) if guardada.get("dia") == ahora_utc().date().isoformat() else 0
    return max(0, MAX_REGENERACIONES - usadas)


def _respuesta(cuestionario: Cuestionario, guia: dict, es_docente: bool) -> dict:
    respuesta = {
        "examen": {"id": cuestionario.id, "nombre_examen": cuestionario.nombre_examen or cuestionario.nombre_documento,
                   "materia": cuestionario.materia},
        "guia": {"introduccion": guia.get("introduccion", ""), "fecha": guia.get("fecha"),
                 "temas": [{k: v for k, v in t.items() if k != "huellas"} for t in guia.get("temas", [])]},
    }
    if es_docente:
        respuesta["activa"] = bool(cuestionario.guia_estudio)
        respuesta["regeneraciones_restantes"] = regeneraciones_restantes(cuestionario)
    return respuesta


def _cuestionario_visible(cuestionario_id: int, usuario: Usuario, db: Session) -> tuple[Cuestionario, bool]:
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == cuestionario_id).first()
    if cuestionario is None:
        raise HTTPException(status_code=404, detail="Examen no encontrado.")
    if cuestionario.usuario_id == usuario.id:
        return cuestionario, True
    if usuario.rol != "estudiante" or not cuestionario.publicado or not clases.estudiante_puede_ver(usuario.id, cuestionario.id, db):
        raise HTTPException(status_code=404, detail="Examen no encontrado.")
    if not cuestionario.guia_estudio:
        raise HTTPException(status_code=403, detail="Tu docente no activó la guía de estudio de este examen.")
    return cuestionario, False


# ---------- Endpoints ----------

# "def" y no "async def": la primera vez se genera con Gemini y tarda segundos.
@router.get("/api/cuestionarios/{cuestionario_id}/guia")
def ver_guia(cuestionario_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """La guía de estudio (se genera si no existe o si cambió el material). Docente: aunque no esté activa."""
    cuestionario, es_docente = _cuestionario_visible(cuestionario_id, usuario, db)
    return _respuesta(cuestionario, guia_vigente(cuestionario, db), es_docente)


@router.post("/api/cuestionarios/{cuestionario_id}/guia/regenerar")
def regenerar_guia(cuestionario_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Docente: otra redacción de la guía (MAX_REGENERACIONES al día por examen)."""
    cuestionario, es_docente = _cuestionario_visible(cuestionario_id, usuario, db)
    if not es_docente:
        raise HTTPException(status_code=403, detail="Solo el docente puede volver a generar la guía.")
    if regeneraciones_restantes(cuestionario) <= 0:
        raise HTTPException(status_code=429, detail=f"Ya generaste la guía {MAX_REGENERACIONES} veces hoy. Mañana podrás volver a hacerlo.")
    return _respuesta(cuestionario, guia_vigente(cuestionario, db, forzar=True), True)
