"""Reintentos de las llamadas a Gemini: 503 pasajero sí, cuota agotada (429) no."""
import pytest
import tenacity
from google.genai import _api_client, errors

import generacion


def _llamada(fallas: list[int]):
    """Una llamada que falla con cada código de `fallas` (en orden) y luego responde "ok"."""
    intentos = []

    def llamar():
        intentos.append(1)
        if len(intentos) <= len(fallas):
            codigo = fallas[len(intentos) - 1]
            clase = errors.ServerError if codigo >= 500 else errors.ClientError
            raise clase(codigo, {"error": {"code": codigo, "message": "simulado", "status": "X"}})
        return "ok"
    return llamar, intentos


def _con_la_politica(funcion):
    """La misma política que usa el cliente de generacion, sin esperar de verdad."""
    argumentos = _api_client.retry_args(generacion.REINTENTOS_GEMINI.model_copy())
    argumentos["wait"] = tenacity.wait_none()
    return tenacity.Retrying(**argumentos)(funcion)


def test_el_cliente_usa_la_politica_de_reintentos():
    opciones = generacion._cliente._api_client._http_options.retry_options
    assert opciones is not None and opciones.attempts == 3 and 429 not in opciones.http_status_codes


def test_un_503_pasajero_se_reintenta():
    llamar, intentos = _llamada([503, 503])
    assert _con_la_politica(llamar) == "ok" and len(intentos) == 3


def test_si_sigue_fallando_se_rinde_al_tercer_intento():
    llamar, intentos = _llamada([503, 503, 503])
    with pytest.raises(errors.ServerError):
        _con_la_politica(llamar)
    assert len(intentos) == 3


def test_la_cuota_agotada_no_se_reintenta():
    llamar, intentos = _llamada([429])
    with pytest.raises(errors.ClientError):
        _con_la_politica(llamar)
    assert len(intentos) == 1
