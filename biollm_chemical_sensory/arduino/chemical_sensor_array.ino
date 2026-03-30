/*
 * BioLLM Chemical Sensor Array — Arduino Nano (ATmega328P)
 * 
 * Reads 5 gas sensors (smell) and 3 liquid sensors (taste),
 * sends normalized readings over serial at 10 Hz for the
 * Python ChemicalSensorBridge to pick up and route to CL1.
 *
 * Final 8-Channel Layout:
 *   A0 — MQ-135 (air quality: NH3, NOx, benzene, CO2) [orange cap]
 *   A1 — MQ-3   (alcohol / ethanol vapor)
 *   A2 — MQ-2   (smoke, methane, LPG)
 *   A3 — MQ-9   (CO / combustible gases) [swap MQ-7 if needed]
 *   A4 — pH sensor module (PH-4502C analog out, pin "Po")
 *   A5 — TDS sensor module (yellow signal wire)
 *   A6 — Turbidity sensor (yellow signal wire)
 *   A7 — MQ-8   (hydrogen)
 *
 * Power: MQ sensor heaters draw ~150mA each. With 5 sensors
 * that's 750mA — use the external 5V MB102 breadboard PSU.
 * Arduino powered via USB-C for data, sensors via MB102.
 *
 * Serial output format (JSON, 10 Hz):
 *   {"mq135":0.42,"mq3":0.87,"mq2":0.11,"mq9":0.05,"ph":0.63,"tds":0.29,"turb":0.15,"mq8":0.22,"intensity":0.36,"ms":12345}
 *
 * All values normalized 0.0–1.0 (0V–5V mapped to 0.0–1.0).
 * "intensity" is the RMS of all 8 channels (computed, no physical pin).
 */

// === Pin assignments (UPDATED for final layout) ===
const int PIN_MQ135   = A0;  // Orange cap — air quality / VOCs
const int PIN_MQ3     = A1;  // Alcohol / ethanol
const int PIN_MQ2     = A2;  // Smoke / combustibles
const int PIN_MQ9     = A3;  // CO / combustible gases
const int PIN_PH      = A4;  // pH sensor (PH-4502C Po pin)
const int PIN_TDS     = A5;  // TDS sensor (yellow wire)
const int PIN_TURB    = A6;  // Turbidity sensor (yellow wire)
const int PIN_MQ8     = A7;  // Hydrogen

const int NUM_SENSORS = 8;

// Sensor names for reference (matches JSON output order)
// 0=mq135, 1=mq3, 2=mq2, 3=mq9, 4=ph, 5=tds, 6=turb, 7=mq8

// === Sampling config ===
const unsigned long SAMPLE_INTERVAL_MS = 100;  // 10 Hz output rate
const int OVERSAMPLE_COUNT = 8;                // Average 8 raw reads per output

// === Smoothing (exponential moving average) ===
const float EMA_ALPHA = 0.3;  // 0.0 = no update, 1.0 = no smoothing
float smoothed[NUM_SENSORS] = {0};
bool first_read = true;

// === Calibration offsets (adjust after burn-in) ===
// These are subtracted from raw normalized values.
// Set them to the sensor readings in clean air / distilled water.
float baseline[NUM_SENSORS] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

// === Timing ===
unsigned long last_sample_ms = 0;
unsigned long boot_ms = 0;

// === Status LED ===
const int LED_PIN = 13;
bool led_state = false;


void setup() {
  Serial.begin(115200);
  while (!Serial) { ; }  // Wait for serial on native USB boards
  
  pinMode(LED_PIN, OUTPUT);
  
  // Set analog reference to DEFAULT (5V for ATmega328P)
  analogReference(DEFAULT);
  
  // Warm-up notice
  Serial.println("{\"status\":\"booting\",\"msg\":\"MQ sensors need 24-48h burn-in for stable readings\"}");
  
  boot_ms = millis();
  
  // Take a few throwaway reads to stabilize ADC
  for (int i = 0; i < 20; i++) {
    analogRead(PIN_MQ135);
    analogRead(PIN_MQ3);
    analogRead(PIN_MQ2);
    analogRead(PIN_MQ9);
    analogRead(PIN_PH);
    analogRead(PIN_TDS);
    analogRead(PIN_TURB);
    analogRead(PIN_MQ8);
    delay(10);
  }
  
  Serial.println("{\"status\":\"ready\",\"channels\":8,\"rate_hz\":10}");
}


float readOversampled(int pin) {
  long sum = 0;
  for (int i = 0; i < OVERSAMPLE_COUNT; i++) {
    sum += analogRead(pin);
    delayMicroseconds(100);
  }
  // Normalize to 0.0–1.0
  return (float)sum / (float)(OVERSAMPLE_COUNT * 1023);
}


void loop() {
  unsigned long now = millis();
  
  if (now - last_sample_ms < SAMPLE_INTERVAL_MS) {
    return;
  }
  last_sample_ms = now;
  
  // Toggle LED to show we're alive
  led_state = !led_state;
  digitalWrite(LED_PIN, led_state ? HIGH : LOW);
  
  // Read all sensors (oversampled + normalized)
  float raw[NUM_SENSORS];
  raw[0] = readOversampled(PIN_MQ135);
  raw[1] = readOversampled(PIN_MQ3);
  raw[2] = readOversampled(PIN_MQ2);
  raw[3] = readOversampled(PIN_MQ9);
  raw[4] = readOversampled(PIN_PH);
  raw[5] = readOversampled(PIN_TDS);
  raw[6] = readOversampled(PIN_TURB);
  raw[7] = readOversampled(PIN_MQ8);
  
  // Subtract baseline calibration
  for (int i = 0; i < NUM_SENSORS; i++) {
    raw[i] = max(0.0, raw[i] - baseline[i]);
    raw[i] = min(1.0, raw[i]);  // Clamp to [0, 1]
  }
  
  // Exponential moving average smoothing
  if (first_read) {
    for (int i = 0; i < NUM_SENSORS; i++) {
      smoothed[i] = raw[i];
    }
    first_read = false;
  } else {
    for (int i = 0; i < NUM_SENSORS; i++) {
      smoothed[i] = EMA_ALPHA * raw[i] + (1.0 - EMA_ALPHA) * smoothed[i];
    }
  }
  
  // Compute RMS intensity across all channels
  float sum_sq = 0.0;
  for (int i = 0; i < NUM_SENSORS; i++) {
    sum_sq += smoothed[i] * smoothed[i];
  }
  float intensity = sqrt(sum_sq / NUM_SENSORS);
  
  // Output JSON
  Serial.print("{\"mq135\":");
  Serial.print(smoothed[0], 4);
  Serial.print(",\"mq3\":");
  Serial.print(smoothed[1], 4);
  Serial.print(",\"mq2\":");
  Serial.print(smoothed[2], 4);
  Serial.print(",\"mq9\":");
  Serial.print(smoothed[3], 4);
  Serial.print(",\"ph\":");
  Serial.print(smoothed[4], 4);
  Serial.print(",\"tds\":");
  Serial.print(smoothed[5], 4);
  Serial.print(",\"turb\":");
  Serial.print(smoothed[6], 4);
  Serial.print(",\"mq8\":");
  Serial.print(smoothed[7], 4);
  Serial.print(",\"intensity\":");
  Serial.print(intensity, 4);
  Serial.print(",\"ms\":");
  Serial.print(now - boot_ms);
  Serial.println("}");
}


// === Serial command handler ===
// Send "CAL\n" over serial to capture current readings as baseline.
// Send "RST\n" to reset baselines to zero.
void serialEvent() {
  if (Serial.available() >= 3) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    
    if (cmd == "CAL") {
      // Set current smoothed values as baseline
      for (int i = 0; i < NUM_SENSORS; i++) {
        baseline[i] = smoothed[i];
      }
      Serial.println("{\"status\":\"calibrated\",\"msg\":\"baselines captured\"}");
    }
    else if (cmd == "RST") {
      for (int i = 0; i < NUM_SENSORS; i++) {
        baseline[i] = 0.0;
      }
      Serial.println("{\"status\":\"reset\",\"msg\":\"baselines cleared\"}");
    }
  }
}
