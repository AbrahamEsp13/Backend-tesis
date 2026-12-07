"""6.4 Mapa de temas débiles.

Los errores del estudiante en un examen, agrupados por tema o por página del material, con lo que conviene
repasar. Sin IA.

- Cada pregunta cuenta según el ÚLTIMO intento en que se le presentó (con la versión que le tocó, 2.6, y
  solo si estaba en su selección impresa, 5.7): si la volvió a responder bien, ya no es un error.
  Las respuestas cortas que la IA no pudo calificar (pendientes del docente) no cuentan todavía.
- Por tema si la guía de estudio (6.3) está activa y al día con los fragmentos del examen: cada pregunta va
  al tema que usa su fragmento (o, en guías anteriores a las huellas, al tema cuyas páginas la contienen).
  Si no, por las páginas de la cita (2.1). Las preguntas sin fuente van en un grupo aparte.
- Nivel de cada grupo: "repasar" (acertó menos del 60 %), "reforzar" (algún error) o "bien" (sin errores).
- Solo si el docente ya muestra las respuestas (4.1): el mapa dice qué preguntas falló.
- Privado del estudiante: solo sus intentos.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

import configuracion
import guia
import versiones
from auth import usuario_actual
from calificacion import es_respuesta_corta
from database import Cuestionario, Intento, Usuario, ahora_utc, get_db
from identificadores import cortas_actuales, respuestas_para_mostrar
from practicas import preguntas_falladas

router = APIRouter(tags=["temas_debiles"])

UMBRAL_REPASAR = 60      # % de aciertos por debajo del cual el grupo es "repasar"
MAX_ERRORES = 5          # errores que se muestran por grupo
ORDEN_NIVEL = {"repasar": 0, "reforzar": 1, "bien": 2}


# ---------- Lógica (sin FastAPI, para probarla directo) ----------

def estado_de_preguntas(preguntas_actuales: list, intentos: list[Intento]) -> dict[str, dict]:
    """
    { id de pregunta: {"pregunta": como la vio, "acertada": bool, "intento_id"} } según el último intento
    (por fecha) en que se le presentó. `preguntas_actuales`: las del examen hoy (con ids).
    """
    estado = {}
    for intento in sorted((i for i in intentos if i.fecha is not None), key=lambda i: (i.fecha, i.id)):
        preguntas = versiones.preguntas_efectivas(preguntas_actuales, intento.orden)
        respuestas, _ = respuestas_para_mostrar(preguntas, intento.respuestas, cortas=intento.respuestas_cortas)
        cortas = cortas_actuales(preguntas, intento.respuestas_cortas)
        falladas = set(preguntas_falladas(preguntas, respuestas, cortas, cortas_actuales(preguntas, intento.ajustes)))
        presentadas = versiones.presentadas(intento.orden, preguntas)
        for i, pregunta in enumerate(preguntas):
            if not pregunta.get("id") or (presentadas is not None and i not in presentadas):
                continue
            if es_respuesta_corta(pregunta) and (cortas.get(str(i)) or {}).get("estado") == "pendiente":
                continue
            estado[pregunta["id"]] = {"pregunta": pregunta, "acertada": i not in falladas, "intento_id": intento.id}
    return estado


def _paginas(fuente: dict) -> tuple[int, int] | None:
    pagina = fuente.get("pagina")
    if not isinstance(pagina, int):
        return None
    fin = fuente.get("pagina_fin")
    return pagina, fin if isinstance(fin, int) and fin >= pagina else pagina


def temas_de_la_guia(cuestionario: Cuestionario) -> list[dict] | None:
    """Los temas de la guía si está activa y al día con los fragmentos del examen; si no, None."""
    guardada = cuestionario.guia_json or {}
    if not cuestionario.guia_estudio or not guardada.get("temas"):
        return None
    fragmentos = guia.fragmentos_del_examen(cuestionario.preguntas_json)
    if not fragmentos or guardada.get("firma") != guia.firma(fragmentos):
        return None
    return guardada["temas"]


def _tema_de(pregunta: dict, temas: list[dict]) -> int | None:
    fuente = pregunta.get("fuente") or {}
    texto = (fuente.get("fragmento") or fuente.get("texto") or "").strip()
    if texto:
        huella = guia.huella(texto)
        for n, tema in enumerate(temas):
            if huella in (tema.get("huellas") or []):
                return n
    paginas = _paginas(fuente)
    if paginas:  # guías sin huellas: el primer tema cuyas páginas contienen las de la pregunta
        for n, tema in enumerate(temas):
            rango = tema.get("paginas")
            if rango and rango[0] <= paginas[0] and paginas[1] <= rango[1]:
                return n
    return None


def _texto_paginas(paginas: tuple[int, int]) -> str:
    return f"Página {paginas[0]}" if paginas[0] == paginas[1] else f"Páginas {paginas[0]}-{paginas[1]}"


def agrupar(estado: dict[str, dict], temas: list[dict] | None) -> list[dict]:
    """Los grupos con sus aciertos, del más débil al más fuerte (y, a igual nivel, en el orden del material)."""
    grupos: dict[tuple, dict] = {}
    for dato in estado.values():
        pregunta = dato["pregunta"]
        fuente = pregunta.get("fuente") or {}
        paginas = _paginas(fuente)
        n_tema = _tema_de(pregunta, temas) if temas else None
        if n_tema is not None:
            clave = (0, n_tema)
            nuevo = {"tipo": "tema", "titulo": temas[n_tema]["titulo"], "orden": (0, n_tema)}
        elif paginas:
            clave = (1, paginas)
            nuevo = {"tipo": "pagina", "titulo": _texto_paginas(paginas), "orden": (1, paginas[0], paginas[1])}
        else:
            clave = (2,)
            nuevo = {"tipo": "sin_fuente", "titulo": "Preguntas sin página del material", "orden": (2,)}
        grupo = grupos.setdefault(clave, {**nuevo, "total": 0, "falladas": 0, "paginas_vistas": set(), "errores": []})
        grupo["total"] += 1
        if paginas:
            grupo["paginas_vistas"].update(paginas)
        if not dato["acertada"]:
            grupo["falladas"] += 1
            grupo["errores"].append({
                "pregunta": pregunta.get("pregunta", ""),
                "cita": fuente.get("texto") or None,
                "pagina": paginas[0] if paginas else None,
                "pagina_fin": paginas[1] if paginas else None,
            })
    resultado = []
    for grupo in grupos.values():
        aciertos = grupo["total"] - grupo["falladas"]
        porcentaje = round(100 * aciertos / grupo["total"])
        nivel = "bien" if not grupo["falladas"] else "repasar" if porcentaje < UMBRAL_REPASAR else "reforzar"
        vistas = sorted(grupo["paginas_vistas"])
        errores = sorted(grupo["errores"], key=lambda e: (e["pagina"] is None, e["pagina"] or 0))
        resultado.append({
            "tipo": grupo["tipo"], "titulo": grupo["titulo"], "nivel": nivel,
            "total": grupo["total"], "falladas": grupo["falladas"], "porcentaje": porcentaje,
            "paginas": [vistas[0], vistas[-1]] if vistas else None,
            "errores": errores[:MAX_ERRORES], "errores_ocultos": max(0, len(errores) - MAX_ERRORES),
            "_orden": (ORDEN_NIVEL[nivel], porcentaje, grupo["orden"]),
        })
    resultado.sort(key=lambda g: g["_orden"])
    for grupo in resultado:
        del grupo["_orden"]
    return resultado


def mapa(cuestionario: Cuestionario, intentos: list[Intento], db: Session) -> dict:
    from main import preguntas_con_ids  # aquí: main importa este módulo
    estado = estado_de_preguntas(preguntas_con_ids(cuestionario, db), intentos)
    temas = temas_de_la_guia(cuestionario)
    grupos = agrupar(estado, temas)
    ultimo = max((i for i in intentos if i.fecha is not None), key=lambda i: (i.fecha, i.id), default=None)
    return {
        "examen": {"id": cuestionario.id, "nombre_examen": cuestionario.nombre_examen or cuestionario.nombre_documento,
                   "materia": cuestionario.materia},
        "agrupado_por": "tema" if any(g["tipo"] == "tema" for g in grupos) else "pagina",
        "guia_activa": bool(cuestionario.guia_estudio),
        "ultimo_intento_id": ultimo.id if ultimo else None,
        "intentos": len(intentos),
        "preguntas": len(estado),
        "falladas": sum(not d["acertada"] for d in estado.values()),
        "grupos": grupos,
    }


# ---------- Endpoint ----------

@router.get("/api/cuestionarios/{cuestionario_id}/temas-debiles")
def ver_temas_debiles(cuestionario_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Estudiante: sus errores en el examen agrupados por tema o página del material."""
    if usuario.rol != "estudiante":
        raise HTTPException(status_code=403, detail="El mapa de temas es solo para estudiantes.")
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == cuestionario_id).first()
    intentos = db.query(Intento).filter(Intento.cuestionario_id == cuestionario_id, Intento.estudiante_id == usuario.id).all() \
        if cuestionario else []
    if not intentos:
        raise HTTPException(status_code=404, detail="Todavía no has entregado este examen.")
    if not configuracion.respuestas_visibles(cuestionario, ahora_utc()):
        raise HTTPException(status_code=403, detail="Tu docente todavía no muestra las respuestas de este examen: el mapa de temas estará disponible cuando las muestre.")
    return mapa(cuestionario, intentos, db)
