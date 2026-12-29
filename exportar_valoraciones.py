"""Exporta la calidad del generador de TODOS los docentes (datos para el capítulo de resultados).

Uso (con la DATABASE_URL del .env):
    python exportar_valoraciones.py                  # resumen por complejidad en la consola
    python exportar_valoraciones.py preguntas.csv    # además, una fila por pregunta generada
    python exportar_valoraciones.py preguntas.csv --examenes 12,15,18    # solo esos exámenes
    python exportar_valoraciones.py --examenes 12,15 --textos textos.csv # enunciado, opciones, clave y fragmento

El id de un examen es el número de su dirección (/app/resultados/12). --textos es para armar la hoja de los
expertos (analisis/expertos.py) y exige --examenes: así no salen las preguntas de otros docentes.

El CSV no incluye nombres ni correos: solo ids de examen, complejidad y datos de cada pregunta.
"""
import argparse
import csv

from calificacion import OPCION_MULTIPLE, tipo_de
from database import Cuestionario, SessionLocal
from valoraciones import SIN_COMPLEJIDAD, es_generada, estadisticas


def porcentaje(parte: int, total: int) -> str:
    return f"{parte / total * 100:.1f}%" if total else "-"


def imprimir(nombre: str, d: dict):
    print(f"\n[{nombre}]")
    print(f"  Preguntas generadas: {d['generadas']}")
    print(f"  Con cita al documento: {d['con_fuente']} ({porcentaje(d['con_fuente'], d['generadas'])}),"
          f" literal: {d['con_cita_literal']} ({porcentaje(d['con_cita_literal'], d['generadas'])})")
    print(f"  Valoradas: {d['valoradas']} ({porcentaje(d['valoradas'], d['generadas'])})")
    print(f"  Útiles: {d['utiles']} ({porcentaje(d['utiles'], d['valoradas'])} de las valoradas)")
    print(f"  No útiles: {d['no_utiles']}")
    for motivo, veces in d["motivos"].items():
        if veces:
            print(f"    - {motivo}: {veces}")


def exportar_csv(cuestionarios, ruta: str):
    with open(ruta, "w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo)
        # origen: "generada" (al crear el examen) o "regenerada" (4.3, a pedido del docente)
        escritor.writerow(["cuestionario_id", "complejidad", "pregunta", "origen", "con_fuente", "cita_literal", "util", "motivo"])
        for c in cuestionarios:
            for indice, p in enumerate(c.preguntas_json or []):
                if not isinstance(p, dict) or not es_generada(p):
                    continue
                fuente = p.get("fuente") or {}
                valoracion = p.get("valoracion") or {}
                util = valoracion.get("util")
                escritor.writerow([
                    c.id, c.complejidad or SIN_COMPLEJIDAD, indice, p.get("origen") or "generada",
                    int(bool(fuente)), int(bool(fuente.get("literal"))),
                    "" if util is None else int(util), valoracion.get("motivo") or "",
                ])
    print(f"\nCSV guardado en {ruta}")


def exportar_textos(cuestionarios, ruta: str):
    """Lo que un experto necesita para calificar cada pregunta de opción múltiple generada."""
    omitidas = 0
    with open(ruta, "w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["cuestionario_id", "pregunta", "complejidad", "documento", "enunciado", "opcion_a", "opcion_b",
                           "opcion_c", "opcion_d", "clave", "pagina", "cita", "fragmento"])
        for c in cuestionarios:
            for indice, p in enumerate(c.preguntas_json or []):
                if not isinstance(p, dict) or not es_generada(p):
                    continue
                opciones = p.get("opciones") or []
                if tipo_de(p) != OPCION_MULTIPLE or len(opciones) != 4 or p.get("respuesta_correcta") not in opciones:
                    omitidas += 1
                    continue
                fuente = p.get("fuente") or {}
                escritor.writerow([
                    c.id, indice, c.complejidad or SIN_COMPLEJIDAD, c.nombre_documento, p.get("pregunta"), *opciones,
                    "ABCD"[opciones.index(p["respuesta_correcta"])], fuente.get("pagina") or "",
                    fuente.get("texto") if fuente.get("literal") else "", fuente.get("fragmento") or fuente.get("texto") or "",
                ])
    print(f"\nTextos guardados en {ruta}" + (f" ({omitidas} preguntas omitidas: no son de opción múltiple con 4 opciones)" if omitidas else ""))


def ids_de_examenes(texto: str) -> list[int]:
    try:
        return sorted({int(parte) for parte in texto.split(",") if parte.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError("deben ser números separados por comas, por ejemplo 12,15,18")


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="?", help="CSV con una fila por pregunta generada")
    parser.add_argument("--examenes", type=ids_de_examenes, help="ids separados por comas (sin esto, todos)")
    parser.add_argument("--textos", help="CSV con los textos de las preguntas, para los expertos")
    args = parser.parse_args(argumentos)
    if args.textos and not args.examenes:
        parser.error("--textos necesita --examenes")
    sesion = SessionLocal()
    try:
        consulta = sesion.query(Cuestionario)
        if args.examenes:
            consulta = consulta.filter(Cuestionario.id.in_(args.examenes))
        cuestionarios = consulta.order_by(Cuestionario.id).all()
        faltan = set(args.examenes or []) - {c.id for c in cuestionarios}
        if faltan:
            parser.error(f"no existen los exámenes {', '.join(map(str, sorted(faltan)))}")
        resumen = estadisticas(cuestionarios)
        imprimir("TOTAL", resumen["total"])
        for complejidad, datos in sorted(resumen["por_complejidad"].items()):
            imprimir(complejidad, datos)
        if args.csv:
            exportar_csv(cuestionarios, args.csv)
        if args.textos:
            exportar_textos(cuestionarios, args.textos)
    finally:
        sesion.close()


if __name__ == "__main__":
    main()
