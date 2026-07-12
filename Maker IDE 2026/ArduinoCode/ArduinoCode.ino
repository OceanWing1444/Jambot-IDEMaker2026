// Receives generated melody notes from Jambot.py over USB Serial.
// Protocol:
//   ON <midi_note> <velocity>
//   OFF <midi_note>
//   ALL_OFF
//
// Relay logic:
//   HIGH = OFF
//   LOW  = ON

const long BAUD_RATE = 115200;

const byte FIRST_MIDI_NOTE = 60;  // C4
const byte NOTE_COUNT = 12;       // C4 through B4

// MIDI note mapping:
// 60 C  -> pin 8
// 61 C# -> pin 9
// 62 D  -> pin 7
// 63 D# -> pin 10
// 64 E  -> pin 6
// 65 F  -> pin 5
// 66 F# -> pin 11
// 67 G  -> pin 4
// 68 G# -> pin 12
// 69 A  -> pin 3
// 70 A# -> pin 13
// 71 B  -> pin 2

const byte SOLENOID_PINS[NOTE_COUNT] = {
  8,   // C4
  9,   // C#4
  7,   // D4
  10,  // D#4
  6,   // E4
  5,   // F4
  11,  // F#4
  4,   // G4
  12,  // G#4
  3,   // A4
  13,  // A#4
  2    // B4
};

const unsigned long MAX_NOTE_ON_MS = 3000;

bool noteActive[NOTE_COUNT];
unsigned long noteOnAt[NOTE_COUNT];

void relayOn(byte pin) {
  digitalWrite(pin, LOW);   // active-low relay ON
}

void relayOff(byte pin) {
  digitalWrite(pin, HIGH);  // active-low relay OFF
}

void allOff() {
  for (byte i = 0; i < NOTE_COUNT; i++) {
    relayOff(SOLENOID_PINS[i]);
    noteActive[i] = false;
    noteOnAt[i] = 0;
  }
}

bool noteToIndex(int midiNote, byte &index) {
  if (midiNote < FIRST_MIDI_NOTE) {
    return false;
  }

  int rawIndex = midiNote - FIRST_MIDI_NOTE;

  if (rawIndex >= NOTE_COUNT) {
    return false;
  }

  index = (byte)rawIndex;
  return true;
}

void setNote(int midiNote, bool on) {
  byte index;

  if (!noteToIndex(midiNote, index)) {
    Serial.print("IGNORED ");
    Serial.println(midiNote);
    return;
  }

  if (on) {
    relayOn(SOLENOID_PINS[index]);
  } else {
    relayOff(SOLENOID_PINS[index]);
  }

  noteActive[index] = on;
  noteOnAt[index] = on ? millis() : 0;

  Serial.print(on ? "OK ON " : "OK OFF ");
  Serial.println(midiNote);
}

void handleLine(char *line) {
  if (strcmp(line, "ALL_OFF") == 0) {
    allOff();
    Serial.println("OK ALL_OFF");
    return;
  }

  int note = -1;
  int velocity = 0;

  if (sscanf(line, "ON %d %d", &note, &velocity) == 2) {
    setNote(note, velocity > 0);
    return;
  }

  if (sscanf(line, "OFF %d", &note) == 1) {
    setNote(note, false);
    return;
  }

  Serial.print("BAD ");
  Serial.println(line);
}

void readSerialCommands() {
  static char line[40];

  if (!Serial.available()) {
    return;
  }

  size_t length = Serial.readBytesUntil('\n', line, sizeof(line) - 1);
  line[length] = '\0';

  while (length > 0 && (line[length - 1] == '\r' || line[length - 1] == ' ')) {
    line[length - 1] = '\0';
    length--;
  }

  if (length > 0) {
    handleLine(line);
  }
}

void enforceFailsafe() {
  unsigned long now = millis();

  for (byte i = 0; i < NOTE_COUNT; i++) {
    if (noteActive[i] && now - noteOnAt[i] > MAX_NOTE_ON_MS) {
      relayOff(SOLENOID_PINS[i]);
      noteActive[i] = false;
      noteOnAt[i] = 0;

      Serial.print("FAILSAFE OFF ");
      Serial.println(FIRST_MIDI_NOTE + i);
    }
  }
}

void setup() {
  Serial.begin(BAUD_RATE);
  Serial.setTimeout(2);

  for (byte i = 0; i < NOTE_COUNT; i++) {
    pinMode(SOLENOID_PINS[i], OUTPUT);
    relayOff(SOLENOID_PINS[i]);
  }

  allOff();
  Serial.println("READY");
}

void loop() {
  readSerialCommands();
  enforceFailsafe();
}