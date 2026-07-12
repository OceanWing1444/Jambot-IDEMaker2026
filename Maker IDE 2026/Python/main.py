
from __future__ import annotations

import logging
import math
import os
import random
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field

import mido
import pynput

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SILENCE_THRESHOLD = 2.5
BEAT_DURATION = 0.5
STACCATO_GAP = 0.1
NUM_BEATS = 4
OUTPUT_SETTLE_SECONDS = 0.8
SOLENOID_LOW = 60
SOLENOID_HIGH = 71

MIN_SOLENOID_PULSE = float(os.environ.get("MIN_SOLENOID_PULSE", "0.15"))
MAX_SOLENOID_PULSE = float(os.environ.get("MAX_SOLENOID_PULSE", "0.50"))
SOLENOID_RECOVERY_GAP = float(os.environ.get("SOLENOID_RECOVERY_GAP", "0.08"))

ARDUINO_SERIAL_PORT = os.environ.get("ARDUINO_SERIAL_PORT", "COM3")
ARDUINO_BAUD_RATE = int(os.environ.get("ARDUINO_BAUD_RATE", "115200"))
ARDUINO_READY_DELAY = 2.0

MAJOR_TRIAD_INTERVALS = (0, 4, 7)

NOTE_NAMES = [
    "C", "C#/Db", "D", "D#/Eb", "E", "F",
    "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B",
]

PROGRESSION_LENGTH = int(os.environ.get("PROGRESSION_LENGTH", str(NUM_BEATS)))
MARKOV_TEMPERATURE = float(os.environ.get("MARKOV_TEMPERATURE", "1.0"))
KEY_CONSTRAIN = os.environ.get("KEY_CONSTRAIN", "true").lower() in ("1", "true", "yes")
BLEND_OBSERVED_WEIGHT = float(os.environ.get("BLEND_OBSERVED_WEIGHT", "2.0"))
FOLLOW_INPUT_TIMING = os.environ.get("FOLLOW_INPUT_TIMING", "true").lower() in (
    "1",
    "true",
    "yes",
)

SOLENOID_MIN_CYCLE = MIN_SOLENOID_PULSE + SOLENOID_RECOVERY_GAP
MIN_CHORD_IOI = max(
    float(os.environ.get("MIN_CHORD_IOI", "0.18")), SOLENOID_MIN_CYCLE
)
MAX_CHORD_IOI = float(os.environ.get("MAX_CHORD_IOI", "1.20"))
DEFAULT_NOTE_DURATION = float(os.environ.get("DEFAULT_NOTE_DURATION", "0.30"))

RESPONSE_MODE = os.environ.get("RESPONSE_MODE", "melody").strip().lower()
MELODY_END_ON_TONIC_CHORD = os.environ.get("MELODY_CADENCE", "true").lower() in (
    "1",
    "true",
    "yes",
)

IMPROV_FOLLOW = float(os.environ.get("IMPROV_FOLLOW", "5.0"))
IMPROV_TEMPERATURE = float(os.environ.get("IMPROV_TEMPERATURE", "0.85"))
IMPROV_NOVELTY = float(os.environ.get("IMPROV_NOVELTY", "0.0"))


def note_name(midi_note: int) -> str:
    return NOTE_NAMES[midi_note % 12]


def midi_note_name(midi_note: int) -> str:
    octave = (midi_note // 12) - 1
    return f"{note_name(midi_note)}{octave}"


def _heuristic_root(phrase: list[int]) -> int:
    return max(set(phrase), key=phrase.count)


@dataclass
class NoteEvent:
    note: int
    onset: float
    duration: float = 0.0


@dataclass
class PhraseTiming:
    iois: list[float] = field(default_factory=list)
    durations: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    tempo_bpm: float = 0.0

    @property
    def has_timing(self) -> bool:
        return bool(self.iois)

    @classmethod
    def from_events(cls, events: list[NoteEvent]) -> "PhraseTiming":
        if not events:
            return cls()

        onsets = [e.onset for e in events]
        iois = [b - a for a, b in zip(onsets, onsets[1:]) if b - a > 1e-4]

        durations = [
            e.duration if e.duration > 1e-4 else DEFAULT_NOTE_DURATION
            for e in events
        ]
        median_dur = statistics.median(durations) if durations else DEFAULT_NOTE_DURATION
        median_dur = max(median_dur, 1e-3)
        weights = [max(0.4, min(d / median_dur, 3.0)) for d in durations]

        median_ioi = statistics.median(iois) if iois else 0.0
        tempo_bpm = 60.0 / median_ioi if median_ioi > 1e-4 else 0.0

        return cls(iois=iois, durations=durations, weights=weights, tempo_bpm=tempo_bpm)


class MarkovChordGenerator:

    DIATONIC_DEGREES = (0, 2, 4, 5, 7, 9, 11)
    BASE_WEIGHT = {0: 3.0, 2: 1.2, 4: 0.6, 5: 2.5, 7: 2.5, 9: 1.5, 11: 0.4}

    PRIOR = {
        0: {5: 2.0, 7: 2.0, 9: 1.5, 2: 1.5, 4: 0.8},
        2: {7: 3.0, 5: 1.0, 11: 1.0},
        4: {9: 2.0, 5: 1.0},
        5: {7: 3.0, 0: 1.5, 2: 1.0},
        7: {0: 3.0, 9: 1.5, 5: 0.5},
        9: {2: 2.0, 5: 1.5, 7: 1.0},
        11: {0: 3.0},
    }

    MAJOR_PROFILE = (
        6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
        2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
    )

    @staticmethod
    def _resolve_weights(phrase: list[int], weights: list[float] | None) -> list[float]:
        if weights and len(weights) == len(phrase):
            return weights
        return [1.0] * len(phrase)

    def detect_key(self, phrase: list[int], weights: list[float] | None = None) -> int:
        if not phrase:
            return 0
        if len(set(n % 12 for n in phrase)) < 2:
            return _heuristic_root(phrase) % 12

        weights = self._resolve_weights(phrase, weights)
        histogram = [0.0] * 12
        for note, weight in zip(phrase, weights):
            histogram[note % 12] += weight

        def score(tonic: int) -> float:
            return sum(
                histogram[(tonic + i) % 12] * self.MAJOR_PROFILE[i]
                for i in range(12)
            )

        return max(range(12), key=score)

    def _degree_choices(self) -> list[int]:
        if KEY_CONSTRAIN:
            return list(self.DIATONIC_DEGREES)
        return list(range(12))

    def _note_to_degree(self, pitch_class_rel: int, choices: list[int]) -> int:
        harmonizing = [
            deg
            for deg in choices
            if pitch_class_rel % 12 in (deg % 12, (deg + 4) % 12, (deg + 7) % 12)
        ]
        if harmonizing:
            return max(harmonizing, key=lambda d: self.BASE_WEIGHT.get(d, 0.5))

        def circular_distance(deg: int) -> int:
            diff = (pitch_class_rel - deg) % 12
            return min(diff, 12 - diff)

        return min(choices, key=circular_distance)

    def _observed_transitions(
        self,
        phrase: list[int],
        tonic: int,
        choices: list[int],
        weights: list[float] | None = None,
    ) -> dict[int, dict[int, float]]:
        weights = self._resolve_weights(phrase, weights)
        degrees = [self._note_to_degree((n - tonic) % 12, choices) for n in phrase]
        transitions: dict[int, dict[int, float]] = {}
        for (prev, nxt), (w_prev, w_next) in zip(
            zip(degrees, degrees[1:]), zip(weights, weights[1:])
        ):
            if prev == nxt:
                continue
            transitions.setdefault(prev, {})
            transitions[prev][nxt] = transitions[prev].get(nxt, 0.0) + 0.5 * (
                w_prev + w_next
            )
        return transitions

    def _next_distribution(
        self,
        current: int,
        observed: dict[int, dict[int, float]],
        choices: list[int],
    ) -> dict[int, float]:
        weights: dict[int, float] = {}
        for deg, weight in self.PRIOR.get(current, {}).items():
            if deg in choices:
                weights[deg] = weights.get(deg, 0.0) + weight
        for deg, count in observed.get(current, {}).items():
            if deg in choices:
                weights[deg] = weights.get(deg, 0.0) + BLEND_OBSERVED_WEIGHT * count

        for deg in choices:
            weights[deg] = weights.get(deg, 0.0) + 0.25 * self.BASE_WEIGHT.get(deg, 0.3)

        return weights

    @staticmethod
    def _weighted_choice(weights: dict[int, float]) -> int:
        temperature = max(MARKOV_TEMPERATURE, 0.01)
        adjusted = {deg: w ** (1.0 / temperature) for deg, w in weights.items() if w > 0}
        total = sum(adjusted.values())
        if total <= 0:
            return random.choice(list(weights) or [0])
        threshold = random.uniform(0, total)
        cumulative = 0.0
        for deg, weight in adjusted.items():
            cumulative += weight
            if cumulative >= threshold:
                return deg
        return next(iter(adjusted))

    def generate_progression(
        self,
        phrase: list[int],
        length: int,
        weights: list[float] | None = None,
    ) -> list[int]:
        tonic = self.detect_key(phrase, weights)
        choices = self._degree_choices()
        observed = self._observed_transitions(phrase, tonic, choices, weights)

        if phrase:
            current = self._note_to_degree((phrase[-1] - tonic) % 12, choices)
        else:
            current = 0

        log.info(
            "Detected key: %s major. Continuing from degree %+d.",
            note_name(tonic),
            current,
        )

        roots: list[int] = []
        for _ in range(max(1, length)):
            distribution = self._next_distribution(current, observed, choices)
            current = self._weighted_choice(distribution)
            roots.append(SOLENOID_LOW + (tonic + current) % 12)
        return roots


class MelodyAnswerGenerator:

    MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)

    def __init__(self, key_model: MarkovChordGenerator):
        self._key_model = key_model

    @staticmethod
    def _fold(note: int) -> int:
        return SOLENOID_LOW + (note % 12)

    def _scale_notes(self, tonic: int) -> list[int]:
        return sorted({SOLENOID_LOW + ((tonic + d) % 12) for d in self.MAJOR_SCALE})

    @staticmethod
    def _snap(note: int, scale_notes: list[int]) -> int:
        return min(scale_notes, key=lambda s: (abs(s - note), s))

    def _resolving_sequence(self, folded: list[int], tonic: int) -> list[int]:
        scale_notes = self._scale_notes(tonic)
        snapped = [self._snap(n, scale_notes) for n in folded]

        tonic_note = SOLENOID_LOW + (tonic % 12)
        if tonic_note not in scale_notes:
            tonic_note = self._snap(tonic_note, scale_notes)
        tonic_idx = scale_notes.index(tonic_note)
        last_idx = scale_notes.index(snapped[-1])
        shift = tonic_idx - last_idx

        sequence: list[int] = []
        for note in snapped:
            idx = scale_notes.index(note)
            shifted = (idx + shift) % len(scale_notes)
            sequence.append(scale_notes[shifted])
        return sequence

    def generate(
        self,
        phrase: list[int],
        length: int,
        weights: list[float] | None = None,
    ) -> list[int]:
        tonic = self._key_model.detect_key(phrase, weights)
        tonic_note = SOLENOID_LOW + (tonic % 12)

        if not phrase:
            return [tonic_note] * max(1, length)

        echo = [self._fold(n) for n in phrase]
        answer = self._resolving_sequence(echo, tonic)
        melody = echo + answer

        log.info(
            "Rhyming answer in %s major: echo (%d) + resolving variation (%d).",
            note_name(tonic),
            len(echo),
            len(answer),
        )

        target = max(1, length)
        if len(melody) < target:
            base = list(melody)
            i = 0
            while len(melody) < target:
                melody.append(base[i % len(base)])
                i += 1
        melody = melody[:target]
        melody[-1] = tonic_note
        return melody


class ImprovMelodyGenerator:

    MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
    CHORD_TONE_DEGREES = (0, 2, 4)
    LEADING_TONE_DEGREE = 6

    def __init__(self, key_model: MarkovChordGenerator):
        self._key_model = key_model

    def _scale_notes(self, tonic: int) -> list[int]:
        return [SOLENOID_LOW + ((tonic + d) % 12) for d in self.MAJOR_SCALE]

    @staticmethod
    def _nearest_degree(note: int, scale_notes: list[int]) -> int:
        folded = SOLENOID_LOW + (note % 12)
        return min(range(len(scale_notes)), key=lambda d: abs(scale_notes[d] - folded))

    def _transition_weight(
        self,
        cur_deg: int,
        next_deg: int,
        scale_notes: list[int],
        observed: dict[int, dict[int, float]],
        input_pc_counts: dict[int, float],
    ) -> float:
        semitones = abs(scale_notes[next_deg] - scale_notes[cur_deg])
        weight = math.exp(-((semitones - 2) ** 2) / 8.0) + 0.12

        if next_deg == cur_deg:
            weight *= 0.4
        if next_deg in self.CHORD_TONE_DEGREES:
            weight *= 1.4
        if cur_deg == self.LEADING_TONE_DEGREE and next_deg == 0:
            weight *= 2.0

        followed = observed.get(cur_deg, {}).get(next_deg, 0.0)
        weight *= 1.0 + IMPROV_FOLLOW * followed

        if IMPROV_NOVELTY > 0.0:
            pitch_class = scale_notes[next_deg] % 12
            weight /= 1.0 + IMPROV_NOVELTY * input_pc_counts.get(pitch_class, 0.0)
        return max(weight, 1e-4)

    @staticmethod
    def _weighted_choice(weights: dict[int, float]) -> int:
        temperature = max(IMPROV_TEMPERATURE, 0.01)
        adjusted = {d: w ** (1.0 / temperature) for d, w in weights.items() if w > 0}
        total = sum(adjusted.values())
        if total <= 0:
            return random.choice(list(weights) or [0])
        threshold = random.uniform(0, total)
        cumulative = 0.0
        for deg, weight in adjusted.items():
            cumulative += weight
            if cumulative >= threshold:
                return deg
        return next(iter(adjusted))

    def generate(
        self,
        phrase: list[int],
        length: int,
        weights: list[float] | None = None,
    ) -> list[int]:
        tonic = self._key_model.detect_key(phrase, weights)
        scale_notes = self._scale_notes(tonic)
        tonic_note = SOLENOID_LOW + (tonic % 12)
        target = max(1, length)

        if not phrase:
            return [tonic_note] * target

        resolved = weights if (weights and len(weights) == len(phrase)) else [1.0] * len(phrase)

        input_degrees = [self._nearest_degree(n, scale_notes) for n in phrase]
        observed_raw: dict[int, dict[int, float]] = {}
        for (a, b), (wa, wb) in zip(
            zip(input_degrees, input_degrees[1:]), zip(resolved, resolved[1:])
        ):
            observed_raw.setdefault(a, {})
            observed_raw[a][b] = observed_raw[a].get(b, 0.0) + 0.5 * (wa + wb)
        observed: dict[int, dict[int, float]] = {}
        for src, targets in observed_raw.items():
            total = sum(targets.values()) or 1.0
            observed[src] = {dst: cnt / total for dst, cnt in targets.items()}

        input_pc_counts: dict[int, float] = {}
        for note, wt in zip(phrase, resolved):
            input_pc_counts[note % 12] = input_pc_counts.get(note % 12, 0.0) + wt

        current = input_degrees[0]
        melody = [scale_notes[current]]
        for _ in range(target - 1):
            distribution = {
                deg: self._transition_weight(
                    current, deg, scale_notes, observed, input_pc_counts
                )
                for deg in range(len(scale_notes))
            }
            current = self._weighted_choice(distribution)
            melody.append(scale_notes[current])

        melody[-1] = tonic_note

        log.info(
            "Rhyming improv in %s major (follow=%.1f, temp=%.1f, novelty=%.1f).",
            note_name(tonic),
            IMPROV_FOLLOW,
            IMPROV_TEMPERATURE,
            IMPROV_NOVELTY,
        )
        return melody


class ArduinoOutput:
    def __init__(self, port_name: str):
        if serial is None:
            raise RuntimeError(
                "pyserial is not installed. Install it with: "
                "..\\MakerIDE-venv\\Scripts\\python.exe -m pip install pyserial"
            )

        self.port_name = port_name
        self._lock = threading.Lock()
        self._sounding_notes: set[int] = set()
        self._serial = serial.Serial(port_name, ARDUINO_BAUD_RATE, timeout=1)

        time.sleep(ARDUINO_READY_DELAY)
        self.all_off()
        log.info("Arduino connected on %s at %d baud.", port_name, ARDUINO_BAUD_RATE)

    def send_command(self, command: str) -> None:
        with self._lock:
            try:
                self._serial.write((command + "\n").encode("ascii"))
                self._serial.flush()
            except serial.SerialException as exc:
                log.error("[ARDUINO] Serial write failed while sending %r: %s", command, exc)

    def note_on(self, note: int, velocity: int) -> None:
        if not (SOLENOID_LOW <= note <= SOLENOID_HIGH):
            log.info("[SKIP] %s outside Arduino range", midi_note_name(note))
            return

        velocity = max(1, min(int(velocity), 127))
        log.info("[ARDUINO] ON %d %d (%s)", note, velocity, midi_note_name(note))
        self.send_command(f"ON {int(note)} {velocity}")
        self._sounding_notes.add(note)

    def note_off(self, note: int) -> None:
        if note not in self._sounding_notes:
            return

        log.info("[ARDUINO] OFF %d (%s)", note, midi_note_name(note))
        self.send_command(f"OFF {int(note)}")
        self._sounding_notes.discard(note)

    def all_off(self) -> None:
        self.send_command("ALL_OFF")
        self._sounding_notes.clear()

    def close(self) -> None:
        try:
            self.all_off()
        finally:
            self._serial.close()


class Accompanist:
    def __init__(self, input_port: mido.ports.BaseInput, arduino: ArduinoOutput):
        self.input_port = input_port
        self.arduino = arduino

        self._lock = threading.Lock()
        self._recorded_events: list[NoteEvent] = []
        self._active_notes: dict[int, NoteEvent] = {}
        self._last_input_time = time.time()
        self._stop_event = threading.Event()
        self._response_active = False
        self._ignore_input_until = 0.0
        self.chord_generator = MarkovChordGenerator()
        self.melody_generator = MelodyAnswerGenerator(self.chord_generator)
        self.improv_generator = ImprovMelodyGenerator(self.chord_generator)


    def _begin_response_window(self) -> None:
        with self._lock:
            self._response_active = True
            self._recorded_events = []
            self._active_notes = {}

    def _end_response_window(self) -> None:
        with self._lock:
            self._recorded_events = []
            self._active_notes = {}
            self._last_input_time = time.time()
            self._ignore_input_until = time.time() + OUTPUT_SETTLE_SECONDS
            self._response_active = False

    def _should_ignore_input(self) -> bool:
        with self._lock:
            return self._response_active or time.time() < self._ignore_input_until

    def _drain_pending_input(self) -> None:
        drained = 0
        for msg in self.input_port.iter_pending():
            if msg.type in ("note_on", "note_off"):
                drained += 1
        if drained:
            log.info("[INPUT] Drained %d echoed MIDI messages after Arduino output.", drained)

    def _note_on(self, note: int, when: float) -> None:
        with self._lock:
            event = NoteEvent(note=note, onset=when)
            self._recorded_events.append(event)
            self._active_notes[note] = event
            self._last_input_time = when

    def _note_off(self, note: int, when: float) -> None:
        with self._lock:
            event = self._active_notes.pop(note, None)
            if event is not None and event.duration <= 0.0:
                event.duration = max(0.0, when - event.onset)
            self._last_input_time = when

    def _touch_activity(self) -> None:
        with self._lock:
            self._last_input_time = time.time()

    def _take_phrase_if_ready(self) -> list[NoteEvent] | None:
        with self._lock:
            if self._recorded_events and (time.time() - self._last_input_time >= SILENCE_THRESHOLD):
                events, self._recorded_events = self._recorded_events, []
                self._active_notes = {}
                return events
        return None


    def midi_input_listener(self) -> None:
        log.info("Listening. Play your melody line on the piano...")
        try:
            while not self._stop_event.is_set():
                for msg in self.input_port.iter_pending():
                    if msg.type in ("note_on", "note_off"):
                        if self._should_ignore_input():
                            if msg.type == "note_on" and msg.velocity > 0:
                                log.info("[INPUT ignored] %s from Arduino response", midi_note_name(msg.note))
                            continue

                        now = time.time()
                        if msg.type == "note_on" and msg.velocity > 0:
                            self._note_on(msg.note, now)
                            log.info("[INPUT] %s", midi_note_name(msg.note))
                        else:
                            self._note_off(msg.note, now)
                time.sleep(0.01)
        except Exception:
            log.exception("MIDI input listener crashed")
            self._stop_event.set()

    def monitoring_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(0.1)
            events = self._take_phrase_if_ready()
            if events:
                self._touch_activity()
                self.build_arduino_accompaniment(events)


    @staticmethod
    def _unique_notes(notes: list[int]) -> list[int]:
        seen: set[int] = set()
        unique: list[int] = []
        for note in notes:
            if note not in seen:
                unique.append(note)
                seen.add(note)
        return unique

    @staticmethod
    def _note_for_pitch_class(pitch_class: int, reference: int) -> int | None:
        candidates = [
            note
            for note in range(SOLENOID_LOW, SOLENOID_HIGH + 1)
            if note % 12 == pitch_class % 12
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda note: abs(note - reference))

    def _voice_chord_for_arduino(self, root_note: int) -> list[int]:
        reference = max(SOLENOID_LOW, min(root_note, SOLENOID_HIGH))
        notes: list[int] = []

        for interval in MAJOR_TRIAD_INTERVALS:
            note = self._note_for_pitch_class(root_note + interval, reference)
            if note is not None:
                notes.append(note)

        return self._unique_notes(notes)

    def _chord_schedule(self, timing: PhraseTiming, beat: int) -> tuple[float, float]:
        if not (FOLLOW_INPUT_TIMING and timing.has_timing):
            hold = max(MIN_SOLENOID_PULSE, min(BEAT_DURATION, MAX_SOLENOID_PULSE))
            return hold, max(STACCATO_GAP, SOLENOID_RECOVERY_GAP)

        ioi = timing.iois[beat % len(timing.iois)]
        ioi = max(MIN_CHORD_IOI, min(ioi, MAX_CHORD_IOI))

        note_dur = timing.durations[beat % len(timing.durations)] if timing.durations else ioi
        hold = max(MIN_SOLENOID_PULSE, min(note_dur, MAX_SOLENOID_PULSE))
        gap = max(STACCATO_GAP, SOLENOID_RECOVERY_GAP, ioi - hold)
        return hold, gap

    def _melody_to_steps(self, melody: list[int]) -> list[list[int]]:
        steps = [[note] for note in melody]
        if steps and MELODY_END_ON_TONIC_CHORD:
            steps[-1] = self._voice_chord_for_arduino(melody[-1])
        log.info("Answer melody: %s", " ".join(midi_note_name(n) for n in melody))
        return steps

    def _build_chord_steps(
        self, phrase: list[int], length: int, weights: list[float] | None
    ) -> list[list[int]]:
        roots = self.chord_generator.generate_progression(phrase, length, weights)
        chords = [self._voice_chord_for_arduino(root) for root in roots]
        chords = [chord for chord in chords if chord]
        log.info(
            "Generated progression: %s",
            " -> ".join(note_name(root) for root in roots),
        )
        return chords

    def build_arduino_accompaniment(self, events: list[NoteEvent]) -> None:
        phrase = [event.note for event in events]
        timing = PhraseTiming.from_events(events)
        log.info(
            "Building %s response from %d recorded notes...",
            RESPONSE_MODE,
            len(phrase),
        )
        self._begin_response_window()

        try:
            length = max(PROGRESSION_LENGTH, 2 * len(phrase))

            if RESPONSE_MODE == "chords":
                steps = self._build_chord_steps(phrase, length, timing.weights)
            elif RESPONSE_MODE == "melody":
                melody = self.melody_generator.generate(phrase, length, timing.weights)
                steps = self._melody_to_steps(melody)
            else:
                melody = self.improv_generator.generate(phrase, length, timing.weights)
                steps = self._melody_to_steps(melody)

            if not steps:
                log.warning("No playable Arduino notes for generated response.")
                return

            if FOLLOW_INPUT_TIMING and timing.has_timing:
                median_ioi = statistics.median(timing.iois)
                log.info(
                    "Input tempo ~%.0f BPM (median note distance %.2fs). "
                    "Following input timing.",
                    timing.tempo_bpm,
                    median_ioi,
                )
                if median_ioi < SOLENOID_MIN_CYCLE:
                    log.warning(
                        "Input is faster than the solenoid can fully actuate "
                        "(%.2fs < %.2fs cycle). Capping playback to ~%.0f notes/s "
                        "so every strike lands.",
                        median_ioi,
                        SOLENOID_MIN_CYCLE,
                        1.0 / SOLENOID_MIN_CYCLE,
                    )
            else:
                log.info("No usable input timing; using fixed beat grid.")

            for beat, notes in enumerate(steps):
                if self._stop_event.is_set():
                    break

                hold, gap = self._chord_schedule(timing, beat)
                log.info(
                    "[STEP] %d/%d  %s  (hold %.2fs, gap %.2fs)",
                    beat + 1,
                    len(steps),
                    ", ".join(midi_note_name(note) for note in notes),
                    hold,
                    gap,
                )
                self._notes_on(notes, [80] * len(notes))
                time.sleep(hold)
                self._notes_off(notes)
                time.sleep(gap)
        finally:
            self.arduino.all_off()
            self._drain_pending_input()
            self._end_response_window()
            log.info("[INPUT] Listening resumed.")


    def _notes_on(self, notes: list[int], velocities: list[int]) -> None:
        for note, vel in zip(notes, velocities):
            self.arduino.note_on(note, vel)

    def _notes_off(self, notes: list[int]) -> None:
        for note in notes:
            self.arduino.note_off(note)

    def panic_all_notes_off(self) -> None:
        try:
            self.arduino.all_off()
        except Exception:
            log.exception("Failed to send ALL_OFF to Arduino.")

    def stop(self) -> None:
        self._stop_event.set()


def _select_index(prompt: str, names: list[str]) -> int:
    while True:
        try:
            idx = int(input(prompt))
            if 0 <= idx < len(names):
                return idx
            print(f"Please enter a number between 0 and {len(names) - 1}.")
        except ValueError:
            print("Please enter a valid number.")


def get_midi_input_port() -> str:
    input_names = mido.get_input_names()
    if not input_names:
        print("Error: No MIDI input devices detected. Plug in your piano.")
        sys.exit(1)

    print("\n--- Available MIDI Input Devices ---")
    for i, name in enumerate(input_names):
        print(f"[{i}] {name}")
    in_idx = _select_index("Select your Piano Input Index: ", input_names)
    return input_names[in_idx]


def get_arduino_port() -> str:
    if list_ports is None:
        print("Error: pyserial is not installed.")
        print("Install it with: ..\\MakerIDE-venv\\Scripts\\python.exe -m pip install pyserial")
        sys.exit(1)

    ports = list(list_ports.comports())
    port_names = [port.device for port in ports]

    if ARDUINO_SERIAL_PORT in port_names:
        log.info("Using configured Arduino serial port: %s", ARDUINO_SERIAL_PORT)
        return ARDUINO_SERIAL_PORT

    if len(ports) == 1:
        log.info("Using only detected serial port for Arduino: %s", ports[0].device)
        return ports[0].device

    if not ports:
        log.warning(
            "No serial ports detected. Trying configured Arduino port %s anyway.",
            ARDUINO_SERIAL_PORT,
        )
        return ARDUINO_SERIAL_PORT

    print("\n--- Available Serial Devices ---")
    for i, port in enumerate(ports):
        print(f"[{i}] {port.device} - {port.description}")
    idx = _select_index("Select your Arduino Serial Index: ", port_names)
    return ports[idx].device


def main() -> None:
    log.info(
        "[ENGINE] Jammer active in '%s' mode "
        "(min length=%d, temperature=%.2f, key-constrain=%s, follow-timing=%s).",
        RESPONSE_MODE,
        PROGRESSION_LENGTH,
        MARKOV_TEMPERATURE,
        KEY_CONSTRAIN,
        FOLLOW_INPUT_TIMING,
    )

    in_name = get_midi_input_port()
    arduino_name = get_arduino_port()

    try:
        input_port = mido.open_input(in_name)
    except Exception as exc:
        print(f"Failed to open MIDI input port: {exc}")
        sys.exit(1)

    try:
        arduino = ArduinoOutput(arduino_name)
    except Exception as exc:
        input_port.close()
        print(f"Failed to open Arduino serial port: {exc}")
        sys.exit(1)

    accompanist = Accompanist(input_port, arduino)

    def on_press(key):
        try:
            if key.char == "q":
                print("\n[System] Stopping engine...")
                accompanist.stop()
                return False
        except AttributeError:
            pass
        return None

    threads = [
        threading.Thread(target=accompanist.midi_input_listener, daemon=True),
        threading.Thread(target=accompanist.monitoring_loop, daemon=True),
    ]
    for thread in threads:
        thread.start()

    print("System active. Press 'q' to stop.")
    try:
        with pynput.keyboard.Listener(on_press=on_press) as listener:
            listener.join()
    finally:
        accompanist.stop()
        for thread in threads:
            thread.join(timeout=1)
        accompanist.panic_all_notes_off()
        input_port.close()
        arduino.close()


if __name__ == "__main__":
    main()
