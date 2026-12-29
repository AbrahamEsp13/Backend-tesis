"""6.11 Genera un par de claves VAPID para los avisos push (ver push.py). No toca la base de datos.

Uso: python generar_claves_push.py  -> copia las tres líneas al .env del backend.
Si cambias las claves, los dispositivos tienen que volver a activar los avisos.
"""
import base64

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec


def generar_claves() -> dict:
    """Clave pública (punto sin comprimir) y privada (32 bytes), en base64url sin relleno."""
    privada = ec.generate_private_key(ec.SECP256R1())
    publica = privada.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)

    def b64(datos: bytes) -> str:
        return base64.urlsafe_b64encode(datos).rstrip(b"=").decode()

    return {"VAPID_PUBLIC_KEY": b64(publica), "VAPID_PRIVATE_KEY": b64(privada.private_numbers().private_value.to_bytes(32, "big"))}


if __name__ == "__main__":
    # Sin acentos: la consola de Windows (cp1252) los muestra mal
    print("# Agrega estas lineas al .env del backend (no compartas la privada):")
    for nombre, valor in generar_claves().items():
        print(f"{nombre}={valor}")
    print("VAPID_CONTACTO=mailto:tu-correo@ejemplo.com")
