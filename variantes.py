"""2.6 Preguntas equivalentes: la IA escribe una versión equivalente de cada pregunta del examen.

- El docente las genera desde "Configurar": cada llamada genera hasta LOTE preguntas en UNA llamada a la
  IA y gasta 1 crédito (solo si se generó alguna); si el examen tiene más, se vuelve a pulsar para las que
  faltan. Desde la vista del examen se regenera la de una sola pregunta con el cupo de regeneraciones (4.3).
- Contexto de cada pregunta: su fragmento del documento (`fuente.fragmento`, o la cita); si no tiene
  fuente, la pregunta misma con su clave y su justificación (como la práctica adaptativa).
- Se guarda en la pregunta: `variantes: [{id, base, pregunta, opciones, correcta, respuesta_correcta,
  justificacion_pedagogica, fuente, fecha}]` (una por ahora). `base` es la huella de la pregunta original:
  si el docente la edita, la variante queda desactualizada y no se usa hasta regenerarla.
- Cómo se usan al presentar el examen y por qué no cambian la calificación: versiones.py.
"""
import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import generacion
import regeneracion
from auth import cuestionario_propio, docente_actual
from database import Usuario, get_db
from identificadores import nuevo_id, normalizar_preguntas, tiene_ids
from versiones import PREFIJO_VARIANTE, huella, variante_valida

router = APIRouter(tags=["variantes"])

LOTE = 10


class SolicitudVariantes(BaseModel):
    # Sin ids: las preguntas que todavía no tienen una versión vigente. Con ids: esas (se reemplaza la que tengan).
    pregunta_ids: list[str] | None = Field(default=None, max_length=LOTE)


def estado_de(pregunta: dict) -> str:
    """'lista' (tiene una versión vigente), 'desactualizada' (la pregunta cambió después) o 'sin'."""
    variantes = pregunta.get("variantes") or []
    if any(variante_valida(pregunta, v) for v in variantes):
        return "lista"
    return "desactualizada" if variantes else "sin"


def resumen(preguntas: list) -> dict:
    estados = [estado_de(p) for p in preguntas]
    return {
        "total": len(preguntas),
        "listas": estados.count("lista"),
        "desactualizadas": estados.count("desactualizada"),
        "estados": {p.get("id"): e for p, e in zip(preguntas, estados) if p.get("id")},
    }


def contexto_de(pregunta: dict) -> str:
    fuente = pregunta.get("fuente") or {}
    texto = (fuente.get("fragmento") or fuente.get("texto") or "").strip()
    if texto:
        return texto
    return "\n".join(filter(None, [pregunta.get("pregunta"), f"Respuesta correcta: {pregunta.get('respuesta_correcta')}",
                                   pregunta.get("justificacion_pedagogica")]))


def fuente_de_variante(original: dict, cita: str) -> dict | None:
    """La cita de la variante si está en el mismo fragmento; si no, la fuente de la original."""
    fuente = original.get("fuente") or {}
    if not fuente or fuente.get("pagina") is None:
        return None
    fragmento = {"numero": 1, "texto": fuente.get("fragmento") or fuente.get("texto") or "",
                 "pagina": fuente.get("pagina"), "pagina_fin": fuente.get("pagina_fin")}
    encontrada = generacion.buscar_fuente(1, cita, [fragmento])
    return encontrada if encontrada and encontrada.get("literal") else fuente


def guardar_variante(pregunta: dict, generada: dict) -> dict:
    variante = {
        "id": nuevo_id(PREFIJO_VARIANTE),
        "base": huella(pregunta),
        "pregunta": generada["pregunta"],
        "opciones": generada["opciones"],
        "correcta": generada["correcta"],
        "respuesta_correcta": generada["respuesta_correcta"],
        "justificacion_pedagogica": generada["justificacion_pedagogica"],
        "fecha": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    fuente = fuente_de_variante(pregunta, generada.get("cita") or "")
    if fuente:
        variante["fuente"] = fuente
    return variante


@router.get("/api/cuestionarios/{cuestionario_id}/variantes")
def estado(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    return resumen(cuestionario.preguntas_json or [])


# "def": la llamada a la IA tarda segundos y no debe bloquear a los demás
@router.post("/api/cuestionarios/{cuestionario_id}/variantes")
def generar(cuestionario_id: int, datos: SolicitudVariantes | None = None, usuario: Usuario = Depends(docente_actual),
            db: Session = Depends(get_db)):
    from main import regenerar_creditos  # aquí: main importa este módulo
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    preguntas = cuestionario.preguntas_json or []
    if not tiene_ids(preguntas):  # las variantes usan los ids de opción (versiones.aplicar_variante)
        preguntas = normalizar_preguntas(preguntas)
    preguntas = [dict(p) for p in preguntas]

    pedidas = datos.pregunta_ids if datos and datos.pregunta_ids else None
    if pedidas:
        indices = [i for i, p in enumerate(preguntas) if p.get("id") in pedidas]
        if not indices:
            raise HTTPException(status_code=404, detail="Esas preguntas no existen en el examen (si las acabas de agregar, guarda el examen primero).")
    else:
        indices = [i for i, p in enumerate(preguntas) if estado_de(p) != "lista"]
        if not indices:
            raise HTTPException(status_code=400, detail="Todas las preguntas ya tienen su versión equivalente.")
    lote = indices[:LOTE]

    regenerar_creditos(usuario, db)
    # Una sola pregunta (desde la vista del examen) usa el cupo de regeneraciones (4.3); varias, 1 crédito
    una_sola = len(lote) == 1 and bool(pedidas)
    if una_sola and regeneracion.regeneraciones_restantes(usuario) <= 0:
        raise HTTPException(status_code=429, detail="Ya usaste las regeneraciones de hoy. Mañana podrás generar más.")
    if not una_sola and (usuario.creditos_disponibles or 0) < 1:
        raise HTTPException(status_code=429, detail="No te quedan créditos hoy. Mañana podrás generar las versiones equivalentes.")

    items = [{"numero": n + 1, "tipo": preguntas[i].get("tipo") or generacion.OPCION_MULTIPLE,
              "pregunta": preguntas[i].get("pregunta"), "opciones": preguntas[i].get("opciones") or [],
              "respuesta_correcta": preguntas[i].get("respuesta_correcta"), "contexto": contexto_de(preguntas[i])}
             for n, i in enumerate(lote)]
    originales = {n + 1: preguntas[i] for n, i in enumerate(lote)}
    try:
        generadas = generacion.generar_variantes(items, originales)
    except generacion.RespuestaInvalida as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        print(f"ERROR al generar las versiones equivalentes: {e}")
        raise HTTPException(status_code=502, detail="El servicio de IA no respondió correctamente. Intenta de nuevo en unos minutos.")
    if not generadas:
        raise HTTPException(status_code=502, detail="La IA no devolvió versiones válidas. Intenta de nuevo.")

    for numero, generada in generadas.items():
        i = lote[numero - 1]
        preguntas[i]["variantes"] = [guardar_variante(preguntas[i], generada)]
    cuestionario.preguntas_json = preguntas  # lista nueva: SQLAlchemy detecta el cambio del JSON
    if una_sola:
        usuario.regeneraciones_usadas = (usuario.regeneraciones_usadas or 0) + 1
    else:
        usuario.creditos_disponibles -= 1
    db.commit()
    estado_actual = resumen(preguntas)
    print(f"INFO variantes: {len(generadas)} de {len(lote)} generadas para el examen {cuestionario.id}")
    return {
        **estado_actual,
        "generadas": len(generadas),
        "sin_generar": len(lote) - len(generadas),
        # Las que siguen sin versión (si eran más de LOTE, se vuelve a pulsar)
        "pendientes": estado_actual["total"] - estado_actual["listas"],
        "preguntas_json": preguntas,
        "creditos_disponibles": usuario.creditos_disponibles,
        "regeneraciones_restantes": regeneracion.regeneraciones_restantes(usuario),
    }


@router.delete("/api/cuestionarios/{cuestionario_id}/preguntas/{pregunta_id}/variantes")
def quitar(cuestionario_id: int, pregunta_id: str, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionario = cuestionario_propio(cuestionario_id, usuario, db)
    preguntas = [dict(p) for p in cuestionario.preguntas_json or []]
    pregunta = next((p for p in preguntas if p.get("id") == pregunta_id), None)
    if pregunta is None:
        raise HTTPException(status_code=404, detail="Esa pregunta no existe en el examen.")
    pregunta.pop("variantes", None)
    cuestionario.preguntas_json = preguntas
    db.commit()
    return {**resumen(preguntas), "preguntas_json": preguntas}
