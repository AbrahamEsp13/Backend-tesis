"""Documentos largos, fase 5: evaluación con PDFs reales y Gemini real.

Uso (desde Backend-tesis, con el venv):
    python evaluar_documentos.py ../pruebas_documentos/casos.json [--sin-generar]

Por cada documento de casos.json (ver el ejemplo en pruebas_documentos/):
  1. Analiza el PDF como POST /api/documentos (documentos.analizar_pdf): tiempo, fragmentos, páginas de ruido.
     Con "sin_marcadores" se le quitan los marcadores para que Gemini detecte los capítulos, y se comparan con
     "capitulos_reales" (página de inicio de cada capítulo, con 1 página de tolerancia).
  2. Capítulos o rangos: genera y mide qué parte de las preguntas cita páginas dentro de lo elegido.
  3. Temas presentes: similitud máxima (calibración), genera y mide (a) qué parte cita las páginas donde está
     el tema según el índice del libro y (b) la similitud entre cada pregunta (con su cita) y el tema.
  4. Temas ausentes: solo la similitud máxima (no se genera). Con 3 y 4 se propone el umbral UMBRAL_TEMA.

No toca la base de datos (usa SQLite en memoria) y guarda los embeddings de cada PDF en
<carpeta de casos>/cache para no volver a pedirlos. Los resultados van a <carpeta de casos>/resultados/.
"""
import os

if __name__ == "__main__":
    os.environ["DATABASE_URL"] = "sqlite://"   # antes de importar database: nunca conectar a Neon
    os.environ.setdefault("AVISOS_CORREO_MINUTOS", "0")

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pypdf import PdfReader, PdfWriter  # noqa: E402

import documentos  # noqa: E402
import generacion  # noqa: E402
import rag  # noqa: E402
from identificadores import normalizar_preguntas  # noqa: E402

NUM_PREGUNTAS = 5
_embeber_original = generacion.embeber

# Nivel gratuito de Gemini: 30 000 tokens de embeddings por minuto. Se embebe en lotes pequeños y se
# espera lo necesario (estimación: 3.5 caracteres por token, a lo seguro).
LOTE = 25
TOKENS_POR_MINUTO = 26000
_gastado: list[tuple[float, float]] = []  # (momento, tokens) del último minuto


def esperar_cuota(caracteres: int):
    tokens = caracteres / 3.5
    while True:
        ahora = time.time()
        _gastado[:] = [(t, n) for t, n in _gastado if ahora - t < 60]
        if sum(n for _, n in _gastado) + tokens <= TOKENS_POR_MINUTO:
            _gastado.append((ahora, tokens))
            return
        time.sleep(max(1.0, 60 - (ahora - _gastado[0][0])))


def con_reintentos(funcion, *args, intentos=5, **kwargs):
    """Gemini puede responder 429 (cuota por minuto) o 503: se espera y se reintenta."""
    for intento in range(intentos):
        try:
            return funcion(*args, **kwargs)
        except Exception as e:
            if intento == intentos - 1:
                raise
            espera = 15 * (intento + 1)
            print(f"  [reintento] {type(e).__name__}: {str(e)[:120]} (espera {espera} s)")
            time.sleep(espera)




def sin_marcadores(contenido: bytes) -> bytes:
    escritor = PdfWriter()
    for pagina in PdfReader(io.BytesIO(contenido)).pages:
        escritor.add_page(pagina)
    salida = io.BytesIO()
    escritor.write(salida)
    return salida.getvalue()


class Documento:
    """Un PDF analizado en memoria, con caché de embeddings en disco (como embeddings_fragmentos)."""

    def __init__(self, ruta: Path, quitar_marcadores: bool, carpeta_cache: Path):
        contenido = ruta.read_bytes()
        if quitar_marcadores:
            contenido = sin_marcadores(contenido)
        inicio = time.time()
        self.analisis = documentos.analizar_pdf(contenido)
        self.segundos_analisis = round(time.time() - inicio, 1)
        self.fragmentos = self.analisis["fragmentos"]
        carpeta_cache.mkdir(parents=True, exist_ok=True)
        # La clave es el texto de los fragmentos: si cambia cómo se fragmenta, la caché vieja no se usa
        huella = hashlib.sha256("\x00".join(f["texto"] for f in self.fragmentos).encode("utf-8")).hexdigest()[:16]
        self.ruta_cache = carpeta_cache / f"{huella}.npz"
        self.cache = {}
        if self.ruta_cache.exists():
            datos = np.load(self.ruta_cache)
            self.cache = dict(zip(datos["indices"].tolist(), datos["vectores"]))

    def embeddings(self, indices: list[int]) -> np.ndarray:
        faltan = [i for i in indices if i not in self.cache]
        for inicio in range(0, len(faltan), LOTE):
            lote = faltan[inicio:inicio + LOTE]
            textos = [self.fragmentos[i]["texto"] for i in lote]
            esperar_cuota(sum(len(t) for t in textos))
            self.cache.update(zip(lote, generacion.embeber(textos).astype(np.float32)))
            np.savez(self.ruta_cache, indices=np.array(list(self.cache)), vectores=np.vstack(list(self.cache.values())))
        return np.vstack([self.cache[i] for i in indices]).astype(float)

    def contexto(self, paginas: set[int] | None, tema: str | None) -> dict:
        """Igual que documentos.contexto_de_documento, sin base de datos."""
        elegibles = [i for i, f in enumerate(self.fragmentos) if paginas is None or f["pagina"] in paginas]
        return rag.seleccionar_contexto([self.fragmentos[i] for i in elegibles], tema,
                                        embeber_pool=lambda pool: self.embeddings([elegibles[i] for i in pool]))

    def similitud_tema(self, tema: str) -> dict:
        """Lo que decide si el tema está: similitud máxima (embeddings) y coincidencia de palabras."""
        utiles = rag.indices_utiles(self.fragmentos)
        textos = [self.fragmentos[i]["texto"] for i in utiles]
        lexico = rag.puntaje_lexico(rag.limpiar_tema(tema), textos)
        pool = rag.preseleccionar(lexico)
        similitud = self.embeddings([utiles[i] for i in pool]) @ generacion.embeber([tema], consulta=True)[0]
        mejor = int(np.argmax(similitud))
        return {"similitud_maxima": round(float(similitud.max()), 3), "lexico_maximo": round(float(lexico[pool].max()), 3),
                "pagina_mas_parecida": self.fragmentos[utiles[pool[mejor]]]["pagina"]}


def generar(contexto: dict, tema: str | None = None) -> tuple[list[dict], float]:
    inicio = time.time()
    preguntas = con_reintentos(generacion.generar_preguntas, contexto["contexto"], NUM_PREGUNTAS,
                               tipos=["opcion_multiple"], tema=contexto.get("tema") or tema)
    preguntas = normalizar_preguntas(generacion.agregar_fuentes(preguntas, contexto["fragmentos"]))
    return preguntas, round(time.time() - inicio, 1)


def medir_paginas(preguntas: list[dict], paginas: set[int]) -> dict:
    con_fuente = [p for p in preguntas if "fuente" in p]
    dentro = [p for p in con_fuente if p["fuente"].get("pagina") in paginas]
    cerca = [p for p in con_fuente if {p["fuente"].get("pagina") - 1, p["fuente"].get("pagina") + 1} & paginas
             or p["fuente"].get("pagina") in paginas]
    return {"preguntas": len(preguntas), "con_fuente": len(con_fuente), "dentro": len(dentro), "a_1_pagina": len(cerca),
            "pct_dentro": round(100 * len(dentro) / len(con_fuente), 1) if con_fuente else None,
            "paginas_citadas": sorted(p["fuente"]["pagina"] for p in con_fuente)}


def similitud_preguntas(preguntas: list[dict], tema: str) -> list[float]:
    textos = [f"{p['pregunta']} {p.get('fuente', {}).get('cita', '')}".strip() for p in preguntas]
    if not textos:
        return []
    esperar_cuota(sum(len(t) for t in textos))
    return [round(float(s), 3) for s in generacion.embeber(textos) @ generacion.embeber([tema], consulta=True)[0]]


def comparar_capitulos(detectados: list[dict], reales: list[int]) -> dict:
    inicios = [c["pagina_inicio"] for c in detectados if c["nivel"] == 1]
    aciertos = [r for r in reales if any(abs(r - d) <= 1 for d in inicios)]
    correctos = [d for d in inicios if any(abs(r - d) <= 1 for r in reales)]
    return {"reales": reales, "detectados": inicios, "recall": round(len(aciertos) / len(reales), 2) if reales else None,
            "precision": round(len(correctos) / len(inicios), 2) if inicios else None,
            "titulos": [f"{c['pagina_inicio']}: {c['titulo']}" for c in detectados]}


def evaluar_documento(caso: dict, base: Path, generar_preguntas: bool, con_temas: bool = True) -> dict:
    print(f"\n== {caso['nombre']}")
    documento = Documento(base / caso["archivo"], caso.get("sin_marcadores", False), base / "cache")
    analisis = documento.analisis
    ruido = sorted({f["pagina"] for f in documento.fragmentos if f.get("ruido")})
    resultado = {
        "nombre": caso["nombre"], "paginas": analisis["paginas_totales"], "segundos_analisis": documento.segundos_analisis,
        "fragmentos": len(documento.fragmentos), "fragmentos_ruido": sum(bool(f.get("ruido")) for f in documento.fragmentos),
        "paginas_ruido": ruido, "origen_capitulos": analisis["origen_capitulos"], "capitulos_detectados": len(analisis["capitulos"]),
        "capitulos": [], "temas_presentes": [], "temas_ausentes": [],
    }
    print(f"  análisis: {documento.segundos_analisis} s, {len(documento.fragmentos)} fragmentos, "
          f"páginas de ruido {ruido}, capítulos: {len(analisis['capitulos'])} ({analisis['origen_capitulos']})")
    if caso.get("capitulos_reales"):
        resultado["deteccion_capitulos"] = comparar_capitulos(analisis["capitulos"], caso["capitulos_reales"])
        print(f"  detección de capítulos: {resultado['deteccion_capitulos']}")

    for capitulo in caso.get("capitulos", []):
        paginas = set(range(capitulo["paginas"][0], capitulo["paginas"][1] + 1))
        contexto = documento.contexto(paginas, None)
        fila = {"titulo": capitulo["titulo"], "paginas": capitulo["paginas"], "seleccion": contexto["seleccion"],
                "fragmentos_usados": contexto["fragmentos_usados"], "fragmentos_ruido": contexto["fragmentos_ruido"],
                "caracteres_contexto": len(contexto["contexto"])}
        if generar_preguntas:
            preguntas, segundos = generar(contexto)
            fila.update(medir_paginas(preguntas, paginas), segundos_generacion=segundos,
                        ejemplo=[p["pregunta"] for p in preguntas[:2]])
        resultado["capitulos"].append(fila)
        print(f"  capítulo {capitulo['titulo']}: {fila}")

    for presente in caso.get("temas_presentes", []) if con_temas else []:
        paginas = set(range(presente["paginas"][0], presente["paginas"][1] + 1))
        fila = {"tema": presente["tema"], "paginas_esperadas": presente["paginas"], **documento.similitud_tema(presente["tema"])}
        try:
            contexto = documento.contexto(None, presente["tema"])
            fila["encontrado"] = True
            fila["paginas_contexto"] = sorted({f["pagina"] for f in contexto["fragmentos"]})
            fila["contexto_en_paginas"] = round(100 * sum(f["pagina"] in paginas for f in contexto["fragmentos"])
                                                / len(contexto["fragmentos"]), 1)
            if generar_preguntas:
                preguntas, segundos = generar(contexto)
                similitudes = similitud_preguntas(preguntas, presente["tema"])
                fila.update(medir_paginas(preguntas, paginas), segundos_generacion=segundos, similitud_preguntas=similitudes,
                            similitud_media=round(float(np.mean(similitudes)), 3) if similitudes else None,
                            ejemplo=[p["pregunta"] for p in preguntas[:2]])
        except rag.TemaNoEncontrado:
            fila["encontrado"] = False
        resultado["temas_presentes"].append(fila)
        print(f"  tema presente {fila['tema']}: {fila}")

    for ausente in caso.get("temas_ausentes", []) if con_temas else []:
        fila = {"tema": ausente, **documento.similitud_tema(ausente)}
        try:
            documento.contexto(None, ausente)
            fila["encontrado"] = True
        except rag.TemaNoEncontrado:
            fila["encontrado"] = False
        resultado["temas_ausentes"].append(fila)
        print(f"  tema ausente {ausente}: {fila}")
    return resultado


def calibrar(resultados: list[dict]) -> dict:
    """Separación entre temas presentes y ausentes con la similitud máxima, y el umbral que mejor los separa."""
    presentes = [t["similitud_maxima"] for r in resultados for t in r["temas_presentes"]]
    ausentes = [t["similitud_maxima"] for r in resultados for t in r["temas_ausentes"]]
    if not presentes or not ausentes:
        return {"nota": "sin temas presentes y ausentes que comparar"}
    candidatos = sorted(set(presentes + ausentes))
    mejor, errores_mejor = None, None
    for umbral in candidatos:
        errores = sum(s < umbral for s in presentes) + sum(s >= umbral for s in ausentes)
        if errores_mejor is None or errores < errores_mejor:
            mejor, errores_mejor = umbral, errores
    separables = bool(presentes and ausentes and min(presentes) > max(ausentes))
    return {
        "presentes": {"min": min(presentes, default=None), "max": max(presentes, default=None)},
        "ausentes": {"min": min(ausentes, default=None), "max": max(ausentes, default=None)},
        "separables": separables,
        "umbral_sugerido": round((min(presentes) + max(ausentes)) / 2, 3) if separables else mejor,
        "errores_con_sugerido": 0 if separables else errores_mejor,
        "umbral_actual": rag.UMBRAL_TEMA,
        "errores_con_actual": sum(s < rag.UMBRAL_TEMA for s in presentes) + sum(s >= rag.UMBRAL_TEMA for s in ausentes),
        "decision_actual_correcta": (sum(t["encontrado"] for r in resultados for t in r["temas_presentes"]), len(presentes),
                                     sum(not t["encontrado"] for r in resultados for t in r["temas_ausentes"]), len(ausentes)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("casos", type=Path)
    parser.add_argument("--sin-generar", action="store_true", help="solo análisis y calibración (sin generar preguntas)")
    parser.add_argument("--sin-temas", action="store_true", help="sin temas (no usa embeddings: cuota diaria del nivel gratuito)")
    parser.add_argument("--solo", help="solo los documentos cuyo archivo contiene este texto")
    args = parser.parse_args()
    # Sin esto, un fallo de Gemini haría que indices_por_tema siguiera solo con palabras y la calibración saldría mal
    generacion.embeber = lambda textos, consulta=False: con_reintentos(_embeber_original, textos, consulta=consulta)
    casos = json.loads(args.casos.read_text(encoding="utf-8"))
    base = args.casos.resolve().parent
    carpeta = base / "resultados"
    carpeta.mkdir(exist_ok=True)
    salida = carpeta / f"evaluacion_{datetime.datetime.now():%Y%m%d_%H%M}.json"
    resultados, error = [], None

    def guardar():
        # Después de cada documento: si Gemini corta (cuota), lo hecho no se pierde
        salida.write_text(json.dumps({
            "fecha": datetime.datetime.now().isoformat(timespec="seconds"), "modelo": generacion.MODELO,
            "umbral_tema": rag.UMBRAL_TEMA, "error": error, "documentos": resultados, "calibracion": calibrar(resultados),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    for caso in casos["documentos"]:
        if args.solo and args.solo not in caso["archivo"]:
            continue
        try:
            resultados.append(evaluar_documento(caso, base, not args.sin_generar, not args.sin_temas))
        except Exception as e:
            error = f"{caso['archivo']}: {type(e).__name__}: {str(e)[:300]}"
            print(f"ERROR: {error}")
            break
        finally:
            guardar()
    print(f"\n== Calibración del umbral de tema\n  {calibrar(resultados)}")
    print(f"\nResultados en {salida}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows (cp1252) no imprime todos los acentos
    main()
