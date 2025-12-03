#
#   En esta versión se agregan interacciones con el usuario en el panel de gráficos como:
#  Selector de banda según tipo de onda cerebral
#  Activador del filtro notch para eliminar la señal de 50 Hz
#  Grabación de segmentos a CSV (modo histórico y modo prospectivo)
#
import asyncio
import numpy as np
import csv
import time

from scipy.signal import iirnotch, lfilter, butter, filtfilt
from PyQt5.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QComboBox, QSpinBox, QLabel
)
from pyqtgraph.Qt import QtCore
import pyqtgraph as pg
from qasync import QEventLoop

from eeg_ble_client import run_eeg_client, SAMPLES_PER_PACKET, FS

# ================== Escalamiento de la señal ===================
RANGE_ADS = 256        # Rango programado en la PGA de +-4096mV
GananciaAFE = 97600/109  # Ganancia obtenida de forma empirica
# Recortar la FFT al rango deseado
f_min = 0.5
f_max = 55.0

# ================== Buffers para graficar =====================
FFT_WINDOW_SEC = 2.0   # segundos de ventana para FFT
UPDATE_FFT_MS = 100    # refresco FFT en ms
buffer_size = max(2000, int(FFT_WINDOW_SEC * FS))  # con FS = 250 Hz

data_buffer = np.zeros(buffer_size, dtype=np.float32)      # valores RAW ADC
filtered_buffer = np.zeros(buffer_size, dtype=np.float32)  # valores filtrados
# tiempo relativo en s
time_buffer = np.zeros(buffer_size, dtype=np.float64)

curve = None
curve_time = None
curve_fft = None
curve_band = None

# ================== Parámetros para el filtro Notch ==================
F_NOTCH = 50.0
Q_NOTCH = 1.0  # ancho de la muesca; puedes ajustar

w0 = F_NOTCH / (FS / 2.0)   # frecuencia normalizada
b_notch, a_notch = iirnotch(w0, Q_NOTCH)
notch_enabled = True

# ================== Parámetros del filtro pasa-bajo ==================
FC = 250.0
RC = 1.0 / (2.0 * np.pi * FC)
DT = 1.0 / FS
alpha = DT / (RC + DT)

filter_state = None  # Estado del filtro (último valor filtrado)

# ================ Definición de bandas de frecuencia ================
BANDS = {
    # "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0)  # opcional
}
band_names = list(BANDS.keys())

# ================ Filtro pasa banda por banda =======================


def design_bandpass(low, high, fs, order=4):
    nyq = fs / 2.0
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return b, a


band_filters = {}
for name, (f_low, f_high) in BANDS.items():
    band_filters[name] = design_bandpass(f_low, f_high, FS)

# Selector de banda temporal
selected_band = "alpha"

# ================ Estado de grabación (Etapa 6) =====================
# Modo prospectivo: grabar "próximos N s"
recording_active = False
record_target_samples = 0
recorded_samples = []   # se rellena con float32

# Referencia al botón de grabación para actualizar el texto desde callbacks
record_button = None


def save_historical_segment(duration_s):
    """
    Guarda inmediatamente un segmento histórico desde los buffers:
    últimos 'duration_s' segundos de 'filtered_buffer' y 'time_buffer'.
    """
    global filtered_buffer, time_buffer

    n_req = int(duration_s * FS)
    n_avail = len(filtered_buffer)
    n = min(n_req, n_avail)

    if n <= 0:
        print("No hay suficientes muestras para guardar segmento histórico.")
        return

    segment = filtered_buffer[-n:]
    t_segment = time_buffer[-n:]

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"eeg_historico_{timestamp}.csv"

    try:
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t_s", "value"])
            for ti, vi in zip(t_segment, segment):
                writer.writerow([ti, vi])
        print(f"Segmento histórico guardado en {filename} "
              f"({duration_s} s, {n} muestras).")
    except Exception as e:
        print(f"Error al guardar segmento histórico: {e}")


def finalize_prospective_record():
    """
    Finaliza la grabación prospectiva: guarda CSV con los primeros
    'record_target_samples' de 'recorded_samples' y resetea el estado.
    """
    global recording_active, recorded_samples, record_target_samples, record_button

    if not recording_active or record_target_samples <= 0:
        return

    n = record_target_samples
    if len(recorded_samples) < n:
        # No debería ocurrir si se llama sólo cuando len >= n
        n = len(recorded_samples)

    data = np.array(recorded_samples[:n], dtype=np.float32)
    dur_s = n / FS
    t = np.linspace(0, dur_s, n, endpoint=False)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"eeg_prospectivo_{timestamp}.csv"

    try:
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t_s", "value"])
            for ti, vi in zip(t, data):
                writer.writerow([ti, vi])
        print(f"Segmento prospectivo guardado en {filename} "
              f"({dur_s:.2f} s, {n} muestras).")
    except Exception as e:
        print(f"Error al guardar segmento prospectivo: {e}")

    # Reset estado
    recording_active = False
    recorded_samples = []
    record_target_samples = 0

    # Actualizar texto del botón si existe
    if record_button is not None:
        record_button.setText("Grabar / Guardar")


########################################################################################
########################################################################################

def data_callback(t_abs_rel, samples, t0_us, dt_packets_s):
    """
    Esta función la llama eeg_ble_client.run_eeg_client() por cada paquete.
    """
    global data_buffer, filtered_buffer, time_buffer, filter_state
    global recording_active, record_target_samples, recorded_samples

    # 1) Diagnóstico por consola (opcional)
    if dt_packets_s is None:
        print(f"t0 = {t0_us} us (primer paquete)")
    else:
        expected_s = SAMPLES_PER_PACKET / FS
        print(
            f"t0 = {t0_us} us | Δt_paquetes = {dt_packets_s:.4f} s "
            f"(esperado ≈ {expected_s:.4f} s)"
        )
    print("  primeras 3 muestras (RAW):", samples[:3])

    # 2) Escalamiento y filtro pasa-bajo de primer orden
    samples_float = samples.astype(
        np.float32) * (RANGE_ADS / 32768.0) / GananciaAFE
    n = samples_float.size
    filtered_new = np.zeros_like(samples_float)

    for i in range(n):
        x = samples_float[i]
        if filter_state is None:
            filter_state = x
        else:
            filter_state = filter_state + alpha * (x - filter_state)
        filtered_new[i] = filter_state

    # --- Grabación prospectiva: acumular muestras nuevas ---
    if recording_active and record_target_samples > 0:
        recorded_samples.extend(samples_float.tolist())
        if len(recorded_samples) >= record_target_samples:
            # Ya se juntaron suficientes muestras -> guardar y resetear
            finalize_prospective_record()

    # 3) Actualizar buffers circulares (RAW y filtrado)
    if n >= buffer_size:
        data_buffer[:] = samples_float[-buffer_size:]
        filtered_buffer[:] = filtered_new[-buffer_size:]
        time_buffer[:] = t_abs_rel[-buffer_size:]
    else:
        data_buffer[:-n] = data_buffer[n:]
        data_buffer[-n:] = samples_float

        filtered_buffer[:-n] = filtered_buffer[n:]
        filtered_buffer[-n:] = filtered_new

        time_buffer[:-n] = time_buffer[n:]
        time_buffer[-n:] = t_abs_rel


async def main_async():
    global curve, curve_time, curve_fft, curve_band, record_button

    main_widget = QWidget()
    main_layout = QHBoxLayout(main_widget)

    # Panel de gráficos
    win = pg.GraphicsLayoutWidget()
    main_layout.addWidget(win, stretch=3)

    # Panel lateral de controles
    control_panel = QWidget()
    control_layout = QVBoxLayout(control_panel)

    # Combo para bandas
    band_combo = QComboBox()
    band_combo.addItems(band_names)
    control_layout.addWidget(QLabel("Banda temporal"))
    control_layout.addWidget(band_combo)

    # Botón notch
    notch_button = QPushButton(
        "Notch 50 Hz: ON" if notch_enabled else "Notch 50 Hz: OFF")
    control_layout.addWidget(notch_button)

    # ----- Controles de grabación (Etapa 6) -----
    control_layout.addWidget(QLabel("Duración grabación (s)"))
    record_duration_spin = QSpinBox()
    record_duration_spin.setRange(1, 600)
    record_duration_spin.setValue(5)
    control_layout.addWidget(record_duration_spin)

    control_layout.addWidget(QLabel("Modo de grabación"))
    mode_combo = QComboBox()
    mode_combo.addItems(["Histórico", "Prospectivo"])
    control_layout.addWidget(mode_combo)

    record_button = QPushButton("Grabar / Guardar")
    control_layout.addWidget(record_button)

    # Espaciador
    control_layout.addStretch()
    main_layout.addWidget(control_panel, stretch=1)

    # Mostrar ventana principal
    main_widget.setWindowTitle("nRF52840_EEG")
    main_widget.resize(1200, 700)
    main_widget.show()

    # --------- Definición de gráficos ---------

    # Fila 0: Señal temporal completa
    p_time = win.addPlot(row=0, col=0, colspan=3, title="Medición directa")
    p_time.setLabel('left', "Voltaje (mV)")
    p_time.setLabel('bottom', "Tiempo (s)")
    curve_time = p_time.plot(time_buffer, filtered_buffer)

    # Fila 1: Señal por banda
    p_band = win.addPlot(row=1, col=0, colspan=3, title="Señal por banda")
    p_band.setLabel('left', "Voltaje (mV)")
    p_band.setLabel('bottom', "Tiempo (s)")
    curve_band = p_band.plot()

    # Fila 2, Col 0,1: FFT
    p_fft = win.addPlot(row=2, col=0, colspan=2, title="Espectro (FFT)")
    p_fft.setLabel('left', "Magnitud")
    p_fft.setLabel('bottom', "Frecuencia (Hz)")
    p_fft.setXRange(0.15, 40.0)
    curve_fft = p_fft.plot()

    # Fila 2, col 2: Potencia por banda (barras)
    p_bar = win.addPlot(row=2, col=2, colspan=1, title="Potencia por banda")
    p_bar.getAxis('bottom').setTicks([list(enumerate(band_names))])
    x_pos = np.arange(len(band_names))
    bar_item = pg.BarGraphItem(x=x_pos, height=np.zeros_like(x_pos), width=0.6)
    p_bar.addItem(bar_item)

    # --------- Timers para gráficos ---------

    def update_time_plot():
        if curve_time is not None:
            y = filtered_buffer.copy()
            if notch_enabled:
                y = lfilter(b_notch, a_notch, y)
            curve_time.setData(time_buffer, y)

            # Señal banda seleccionada
            b_bp, a_bp = band_filters[selected_band]
            z_band = filtfilt(b_bp, a_bp, y)
            curve_band.setData(time_buffer, z_band)

    timer_time = QtCore.QTimer()
    timer_time.timeout.connect(update_time_plot)
    timer_time.start(40)  # ms

    # Timer para FFT y barras
    n_fft = int(FFT_WINDOW_SEC * FS)
    freqs = np.fft.rfftfreq(n_fft, d=1.0/FS)

    def update_fft_plot():
        if n_fft > buffer_size:
            return  # aún no hay suficientes muestras

        if notch_enabled:
            y = filtered_buffer.copy()
            y = lfilter(b_notch, a_notch, y)
            segment = y[-n_fft:]
        else:
            segment = filtered_buffer[-n_fft:]

        window = np.hanning(n_fft)
        segment_win = segment * window
        fft_vals = np.fft.rfft(segment_win)
        mag = np.abs(fft_vals)

        # Recorte de frecuencia
        idx = np.where((freqs >= f_min) & (freqs <= f_max))[0]
        curve_fft.setData(freqs[idx], mag[idx])

        # Potencia por banda
        band_powers = []
        for name in band_names:
            f_low, f_high = BANDS[name]
            F_dx = np.where((freqs >= f_low) & (freqs <= f_high))[0]
            if F_dx.size == 0:
                band_powers.append(0.0)
            else:
                band_powers.append(np.sum(mag[F_dx]**2))

        band_powers = np.array(band_powers)
        bar_item.setOpts(height=band_powers)

    timer_fft = QtCore.QTimer()
    timer_fft.timeout.connect(update_fft_plot)
    timer_fft.start(UPDATE_FFT_MS)

    # --------- Callbacks de controles ---------

    def on_band_changed(text):
        global selected_band
        selected_band = text

    band_combo.currentTextChanged.connect(on_band_changed)

    def on_notch_toggled():
        global notch_enabled
        notch_enabled = not notch_enabled
        state = "ON" if notch_enabled else "OFF"
        notch_button.setText(f"Notch 50 Hz: {state}")

    notch_button.clicked.connect(on_notch_toggled)

    def on_record_clicked():
        """
        Si modo = Histórico -> guardar inmediatamente últimos N s.
        Si modo = Prospectivo -> empezar / cancelar grabación de próximos N s.
        """
        global recording_active, record_target_samples, recorded_samples

        mode = mode_combo.currentText()
        dur_s = record_duration_spin.value()

        if mode == "Histórico":
            save_historical_segment(dur_s)
            return

        # Modo prospectivo
        if recording_active:
            # Permitir cancelar grabación
            recording_active = False
            record_target_samples = 0
            recorded_samples = []
            record_button.setText("Grabar / Guardar")
            print("Grabación prospectiva cancelada.")
        else:
            recording_active = True
            recorded_samples = []
            record_target_samples = int(dur_s * FS)
            record_button.setText(f"Grabando {dur_s} s...")
            print(f"Iniciando grabación prospectiva de {dur_s} s "
                  f"({record_target_samples} muestras).")

    record_button.clicked.connect(on_record_clicked)

    # ===== Lanzar cliente BLE en una tarea asíncrona =====
    asyncio.create_task(run_eeg_client(data_callback))

    # Mantener el loop vivo mientras la app esté abierta
    try:
        while True:
            await asyncio.sleep(1.0)
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    app = QApplication([])
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)
    with loop:
        loop.run_until_complete(main_async())
