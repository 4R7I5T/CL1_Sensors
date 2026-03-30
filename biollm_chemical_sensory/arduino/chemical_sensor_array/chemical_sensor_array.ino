/*
 * BioLLM Chemical Sensor Array — Arduino Nano (ATmega328P)
 *
 * 2 MQ gas sensors for the wine & vanilla consciousness paradigm.
 * Sends normalized readings over serial at 10 Hz as JSON.
 *
 * Pin Layout:
 *   A2 — MQ-3   (alcohol / ethanol vapor)
 *   A3 — MQ-135  (air quality: VOCs, esters, vanillin)
 *
 * Power: MQ heaters on MB102 breadboard PSU (5V, ~300mA for 2 sensors).
 *        Arduino on USB for data. Share GND between MB102 and Arduino.
 *
 * Serial output (JSON, 10 Hz):
 *   {"mq3":0.87,"mq135":0.42,"intensity":0.36,"ms":12345}
 *
 * Commands:
 *   CAL  — capture current readings as clean-air baseline
 *   RST  — clear baselines to zero
 */

const int PIN_MQ3   = A2;  // Alcohol / ethanol
const int PIN_MQ135 = A3;  // VOCs / aromatics

const int NUM_SENSORS = 2;
const int pins[NUM_SENSORS] = {PIN_MQ3, PIN_MQ135};

// Sampling
const unsigned long SAMPLE_INTERVAL_MS = 100;  // 10 Hz
const int OVERSAMPLE = 8;

// Smoothing (EMA)
const float EMA_ALPHA = 0.3;
float smoothed[NUM_SENSORS] = {0};
float baseline[NUM_SENSORS] = {0};
bool first_read = true;

unsigned long last_sample = 0;
unsigned long boot_ms = 0;

const int LED_PIN = 13;
bool led_on = false;


void setup() {
  Serial.begin(115200);
  while (!Serial) { ; }
  pinMode(LED_PIN, OUTPUT);
  analogReference(DEFAULT);

  for (int i = 0; i < 20; i++) {
    analogRead(PIN_MQ3);
    analogRead(PIN_MQ135);
    delay(10);
  }

  boot_ms = millis();
  Serial.println("{\"status\":\"ready\",\"sensors\":[\"mq3\",\"mq135\"],\"pins\":[\"A2\",\"A3\"],\"rate_hz\":10}");
}


float readPin(int pin) {
  long sum = 0;
  for (int i = 0; i < OVERSAMPLE; i++) {
    sum += analogRead(pin);
    delayMicroseconds(100);
  }
  return (float)sum / (float)(OVERSAMPLE * 1023);
}


void loop() {
  unsigned long now = millis();
  if (now - last_sample < SAMPLE_INTERVAL_MS) return;
  last_sample = now;

  led_on = !led_on;
  digitalWrite(LED_PIN, led_on);

  for (int i = 0; i < NUM_SENSORS; i++) {
    float raw = readPin(pins[i]);
    raw = max(0.0, min(1.0, raw - baseline[i]));
    if (first_read) {
      smoothed[i] = raw;
    } else {
      smoothed[i] = EMA_ALPHA * raw + (1.0 - EMA_ALPHA) * smoothed[i];
    }
  }
  first_read = false;

  float sq = 0;
  for (int i = 0; i < NUM_SENSORS; i++) sq += smoothed[i] * smoothed[i];
  float intensity = sqrt(sq / NUM_SENSORS);

  Serial.print("{\"mq3\":");
  Serial.print(smoothed[0], 4);
  Serial.print(",\"mq135\":");
  Serial.print(smoothed[1], 4);
  Serial.print(",\"intensity\":");
  Serial.print(intensity, 4);
  Serial.print(",\"ms\":");
  Serial.print(now - boot_ms);
  Serial.println("}");
}


void serialEvent() {
  if (Serial.available() >= 3) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd == "CAL") {
      for (int i = 0; i < NUM_SENSORS; i++) baseline[i] = smoothed[i];
      Serial.println("{\"status\":\"calibrated\"}");
    }
    else if (cmd == "RST") {
      for (int i = 0; i < NUM_SENSORS; i++) baseline[i] = 0.0;
      Serial.println("{\"status\":\"reset\"}");
    }
  }
}
