# eeg_ble_client.py

import asyncio
import numpy as np
from bleak import BleakClient, BleakScanner

# UUIDs y parámetros compartidos
EEG_SERVICE_UUID = "19b10000-e8f2-537e-4f6c-d104768a1214"
EEG_CHAR_RAW_UUID = "19b10001-e8f2-537e-4f6c-d104768a1214"
DEVICE_NAME = "nRF52840_EEG_TEST"

SAMPLES_PER_PACKET = 25
PACKET_BYTES = 4 + 2 * SAMPLES_PER_PACKET   # 4 bytes timestamp + 25 * 2 bytes
FS = 250.0  # Hz, igual que adc.setConvRate(ADS1115_250_SPS)


def make_notification_handler(data_callback):
    """
    Devuelve una función handler(sender, data) que:
    - Decodifica timestamp + muestras.
    - Calcula t_abs aproximado para cada muestra.
    - Llama al callback de usuario: data_callback(t_abs, samples, t0_us, dt_packets_s)

    data_callback:
        def data_callback(t_abs: np.ndarray, samples: np.ndarray,
                          t0_us: int, dt_packets_s: float | None) -> None
    """
    last_t0_us = {
        "val": None}  # usar dict para permitir escritura desde el closure
    t0_global = {"val": None}

    def handler(sender: int, data: bytearray):
        # 1) Tamaño del paquete
        if len(data) != PACKET_BYTES:
            print(
                f"⚠ Tamaño de paquete inesperado: {len(data)} bytes (esperado {PACKET_BYTES})")
            return

        # 2) Timestamp t0 (uint32 us)
        t0_us = np.frombuffer(data[0:4], dtype="<u4")[0]

        # 3) Muestras
        samples = np.frombuffer(data[4:], dtype="<i2")
        if samples.size != SAMPLES_PER_PACKET:
            print(
                f"⚠ Muestras recibidas {samples.size} (esperado {SAMPLES_PER_PACKET})")
            return

        # 4) Tiempos relativos dentro del paquete (usando Fs teórico)
        dt = 1.0 / FS
        t_rel = np.arange(SAMPLES_PER_PACKET) * dt
        t_abs = t0_us * 1e-6 + t_rel  # en segundos

        # Origen de tiempo global (para que los tiempos sean pequeños)
        if t0_global["val"] is None:
            t0_global["val"] = t_abs[0]
        t_abs_rel = t_abs - t0_global["val"]

        # Diferencia entre paquetes (para diagnóstico)
        dt_packets_s = None
        if last_t0_us["val"] is not None:
            dt_packets_s = (t0_us - last_t0_us["val"]) * 1e-6

        last_t0_us["val"] = t0_us

        # 5) Llamar al callback de usuario con los datos ya decodificados
        data_callback(t_abs_rel, samples, t0_us, dt_packets_s)

    return handler


async def run_eeg_client(data_callback):
    """
    Escanea, conecta al dispositivo, configura notificaciones y
    mantiene la conexión activa. Llama a data_callback por cada paquete recibido.

    data_callback(t_abs, samples, t0_us, dt_packets_s)
    """
    print("Escaneando dispositivos BLE...")
    devices = await BleakScanner.discover(timeout=6.0)

    target = next((d for d in devices if d.name == DEVICE_NAME), None)

    if not target:
        print(f"❌ No se encontró dispositivo con nombre '{DEVICE_NAME}'")
        print("Dispositivos detectados:")
        for d in devices:
            print(" -", repr(d.name), d.address)
        return

    print(f"Intentando conectar a {target.name} ({target.address})...")

    try:
        async with BleakClient(target.address, timeout=20.0) as client:
            print("✅ Conectado.")

            await asyncio.sleep(1.0)
            services = client.services

            if services is None:
                print("⚠ client.services es None (no se obtuvieron servicios GATT)")
                return

            print("Servicios GATT disponibles:")
            for service in services:
                print(f"  [Service] {service.uuid}")
                for char in service.characteristics:
                    print(f"    [Char] {char.uuid}  props={char.properties}")

            has_eeg_char = False
            for service in services:
                for char in service.characteristics:
                    if char.uuid.lower() == EEG_CHAR_RAW_UUID.lower():
                        has_eeg_char = True

            if not has_eeg_char:
                print(
                    f"❌ No se encontró la característica {EEG_CHAR_RAW_UUID} en los servicios GATT.")
                return

            # Crear handler a partir del callback de usuario
            handler = make_notification_handler(data_callback)

            print(
                f"\nSuscribiéndose a notificaciones en {EEG_CHAR_RAW_UUID}...")
            await client.start_notify(EEG_CHAR_RAW_UUID, handler)

            print(
                "\nConectado y recibiendo datos EEG... (Ctrl+C / cerrar GUI para salir)\n")

            # Mantenerse vivo hasta que se cancele desde fuera
            await asyncio.get_running_loop().create_future()

    except asyncio.TimeoutError:
        print("❌ Timeout al conectar.")
    except Exception as e:
        print("❌ Error general en conexión BLE:", e)
