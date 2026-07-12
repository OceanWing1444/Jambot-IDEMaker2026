# Jambot — IDE Maker 2026

Jambot is a piano-playing robot created for the finals of the IDE Maker 2026 robotics competition.

It listens to a melody played by a human, generates a musical continuation, and physically performs the response on an electronic keyboard. The project explores human–robot co-creation and how AI and robotics can support musical improvisation and participation.

## Team

- Anish
- Sanjith
- Brian

## How It Works

1. A user plays a melody on an electronic keyboard.
2. The Python program receives the played notes and timing information through MIDI.
3. The program analyzes the input and generates a continuation melody.
4. The generated notes are sent to an Arduino UNO through serial communication.
5. The Arduino activates relay modules.
6. The relays power solenoids that press the corresponding piano keys.

## Software Structure

The software is divided into three main stages:

- **Input** — receives MIDI notes from the user
- **Melody generation** — analyzes the phrase and creates a musical continuation
- **Output** — sends generated notes to the Arduino for physical playback

## Hardware

- Electronic keyboard
- 12 × 5 N solenoids
- 12 × relay modules
- Arduino UNO R3
- Laptop used as the main processor
- 24 V power supply for the solenoids
- LEGO Technic components
- Steel mounting panel
- Custom 3D-printed parts

## Installation

### Requirements

- Python 3.14
- MIDI-compatible keyboard
- Arduino UNO
- Visual Studio C++ Build Tools may be required to compile `python-rtmidi`

### Setup

Clone the repository:

```powershell
git clone https://github.com/OceanWing1444/Jambot-IDEMaker2026.git
cd Jambot-IDEMaker2026