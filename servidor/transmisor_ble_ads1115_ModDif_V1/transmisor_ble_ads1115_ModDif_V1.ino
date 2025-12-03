#include <Wire.h>
#include <ADS1115_WE.h>
#include <bluefruit.h>

// ================== UUIDs personalizadas mínimas ==================
#define UUID_SERVICE_EEG   "19b10000-e8f2-537e-4f6c-d104768a1214"
#define UUID_CHAR_EEG_RAW  "19b10001-e8f2-537e-4f6c-d104768a1214"

BLEService        eegService(UUID_SERVICE_EEG);
BLECharacteristic eegCharRaw(UUID_CHAR_EEG_RAW);

// ADS1115
#define I2C_ADDRESS 0x48
ADS1115_WE adc(I2C_ADDRESS);

// Muestreo y buffer
const uint8_t  SAMPLES_PER_PACKET = 25;
int16_t        sampleBuffer[SAMPLES_PER_PACKET];

// 4 bytes de timestamp + 25 * 2 bytes de muestras = 54 bytes
const uint8_t  PACKET_BYTES = 4 + SAMPLES_PER_PACKET * 2;
uint8_t        packetBuffer[PACKET_BYTES];

uint8_t        sampleIndex = 0;
uint32_t       t0_packet_us = 0;   // timestamp del primer sample del paquete

void setup() {
  // 1) Inicializar BLE
  Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);
  Bluefruit.begin();
  Bluefruit.setTxPower(4);
  Bluefruit.setName("nRF52840_EEG_TEST");

  // 2) Servicio + característica
  eegService.begin();

  eegCharRaw.setProperties(CHR_PROPS_NOTIFY | CHR_PROPS_READ);
  eegCharRaw.setPermission(SECMODE_OPEN, SECMODE_NO_ACCESS);
  eegCharRaw.setFixedLen(PACKET_BYTES);   // 54 bytes
  eegCharRaw.begin();

  // 3) Advertising
  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  // Bluefruit.Advertising.addTxPower();
  Bluefruit.Advertising.addService(eegService);
  Bluefruit.ScanResponse.addName();

  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.setInterval(32, 244);
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.start(0);

  // ===================== Inicialización ADS1115 =====================
  Wire.begin();
  if (!adc.init()) {
    while (1) { delay(100); }
  }

  adc.setVoltageRange_mV(ADS1115_RANGE_0256);
                    //  * ADS1115_RANGE_6144  ->  +/- 6144 mV
                    //  * ADS1115_RANGE_4096  ->  +/- 4096 mV
                    //  * ADS1115_RANGE_2048  ->  +/- 2048 mV (default)
                    //  * ADS1115_RANGE_1024  ->  +/- 1024 mV
                    //  * ADS1115_RANGE_0512  ->  +/- 512 mV
                    //  * ADS1115_RANGE_0256  ->  +/- 256 mV
  adc.setConvRate(ADS1115_250_SPS);  // 250 muestras por segundo
  adc.setMeasureMode(ADS1115_CONTINUOUS);
  adc.setCompareChannels(ADS1115_COMP_0_1);
  delay(500);
}

void loop() {
  if (!adc.isBusy()) {  // Nueva conversión lista a 250 SPS
    int16_t raw = adc.getRawResult();

    // Guardar en buffer
    if (sampleIndex == 0) {
      // timestamp del primer sample del paquete, en microsegundos
      t0_packet_us = micros();
    }

    sampleBuffer[sampleIndex] = raw;
    sampleIndex++;

    // ===================== ENVÍO POR BLE EN PAQUETES =====================
    if (sampleIndex >= SAMPLES_PER_PACKET) {

      // 1) Empaquetar timestamp t0_packet_us (uint32 little-endian)
      uint32_t t = t0_packet_us;
      packetBuffer[0] = (uint8_t)(t & 0xFF);
      packetBuffer[1] = (uint8_t)((t >> 8) & 0xFF);
      packetBuffer[2] = (uint8_t)((t >> 16) & 0xFF);
      packetBuffer[3] = (uint8_t)((t >> 24) & 0xFF);

      // 2) Empaquetar las 25 muestras int16 en little-endian
      uint8_t offset = 4;
      for (uint8_t i = 0; i < SAMPLES_PER_PACKET; i++) {
        int16_t val = sampleBuffer[i];
        packetBuffer[offset + 2 * i]     = (uint8_t)(val & 0xFF);        // LSB
        packetBuffer[offset + 2 * i + 1] = (uint8_t)((val >> 8) & 0xFF); // MSB
      }

      // 3) Enviar por BLE
      if (eegCharRaw.notifyEnabled()) {
        eegCharRaw.notify(packetBuffer, PACKET_BYTES);
      }

      sampleIndex = 0;
    }
  }
  delayMicroseconds(2850);
}
