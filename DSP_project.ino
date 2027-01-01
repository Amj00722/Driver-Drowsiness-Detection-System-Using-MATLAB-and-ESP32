// ============================================================
// ESP32-WROOM-32 DROWSINESS ALERT
// MATLAB → USB Serial → ESP32 → GPIO 2 LED
// ============================================================

#define LED_PIN 2

void setup()
{
  // Start serial communication with MATLAB
  Serial.begin(115200);

  // Set onboard LED as output
  pinMode(LED_PIN, OUTPUT);

  // Start with LED OFF
  digitalWrite(LED_PIN, LOW);

  delay(1000);

  Serial.println("ESP32 READY");
}

void loop()
{
  // Check whether MATLAB sent a command
  if (Serial.available() > 0)
  {
    char command = Serial.read();

    // --------------------------------------------------------
    // D = DROWSY
    // --------------------------------------------------------
    if (command == 'D')
    {
      digitalWrite(LED_PIN, HIGH);

      Serial.println("DROWSY - LED ON");
    }

    // --------------------------------------------------------
    // N = NORMAL
    // --------------------------------------------------------
    else if (command == 'N')
    {
      digitalWrite(LED_PIN, LOW);

      Serial.println("NORMAL - LED OFF");
    }
  }
}