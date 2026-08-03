"""Session + voice configuration and the vowel formant table.

These dataclasses are the single place to tweak a render. Nothing in the core
generator or synth hardcodes musical constants -- they read from here. The shapes
(flat tuples, small dicts) mirror what would become C structs / lookup tables.
"""

import json
import os
from dataclasses import dataclass, field, fields as _dc_fields

# ---------------------------------------------------------------------------
# Vowel formant table.
# Each vowel maps to FIVE formants (F1..F5), each a (freq_hz, bandwidth_hz).
# These feed a *cascade* (series) of all-pole resonators in synth.formant_cascade
# -- the physically correct vocal-tract model, which produces a smooth vowel
# spectral envelope rather than the phase-cancelling nulls of a parallel bandpass
# sum. Bandwidth (not Q) is the natural formant control: real formants are wide
# (F1 ~60-90 Hz, higher formants wider), which reads as a throat, not a whistle.
# F4/F5 (~3.4-4.5 kHz, shared across vowels) add the top-octave "air" a real voice
# has. In a cascade the source's -6..-12 dB/oct tilt makes F1 dominate naturally,
# so no per-formant gain column is needed. Same flat shape as a C table:
#   static const Formant EE[5] = {{270,60},{2290,100},...};
# ---------------------------------------------------------------------------
VOWEL_FORMANTS = {
    # freq (Hz),  bandwidth (Hz)
    "ee": [
        (270.0, 60.0),    # F1: low -> "close" front vowel
        (2290.0, 100.0),  # F2: high -> the "ee" brightness
        (3010.0, 140.0),  # F3
        (3500.0, 180.0),  # F4: air
        (4500.0, 240.0),  # F5: air
    ],
    "oh": [
        (570.0, 80.0),
        (840.0, 90.0),
        (2410.0, 130.0),
        (3300.0, 180.0),
        (4500.0, 240.0),
    ],
    "oo": [
        (300.0, 70.0),
        (870.0, 90.0),
        (2240.0, 130.0),
        (3300.0, 180.0),
        (4500.0, 240.0),
    ],
    # Male "ee" (as in "me") for the opera warm-up voice. Same vowel as "ee" but
    # voiced by a longer (male) vocal tract, so the formants sit lower and chestier
    # than the bright default "ee". The F3 near ~2.9 kHz sits in the opera
    # "singer's formant" band -- the ringing resonance that lets a trained voice
    # project; its narrow bandwidth keeps that ring focused.
    "ee_m": [
        (270.0, 60.0),    # F1: low, focused
        (1990.0, 90.0),   # F2: lower than female "ee" -> reads as male
        (2900.0, 120.0),  # F3: singer's-formant ring, narrow -> focused
        (3400.0, 170.0),  # F4
        (4500.0, 240.0),  # F5
    ],
    # Male "ah" (as in "father"), the open vowel Latin chant lives on ("Ky-ri-e",
    # "Glo-ri-a"). Long male vocal tract, so F1/F2 sit low and close together, which
    # reads as a warm, dark, chesty open vowel rather than a bright shout. A hint of
    # narrow F3 in the singer's-formant band gives it just enough ring to carry.
    "ah_m": [
        (650.0, 80.0),    # F1: open -> the "ah" jaw-drop, but low (male, warm)
        (1080.0, 90.0),   # F2: low & near F1 -> dark/rounded, not a bright "aa"
        (2600.0, 120.0),  # F3: a touch of singer's-formant ring so it projects
        (3300.0, 180.0),  # F4: air
        (4500.0, 240.0),  # F5: air
    ],
    # Basso-profondo "ah": the same open vowel voiced by a *big* (long) vocal tract,
    # so every formant sits much lower than "ah_m" -- that downshift is what makes a
    # deep voice read as deep instead of just a low buzz under a bright mid color.
    # The focused F3 "ring" is removed (widened right out): that ring is exactly the
    # brightness you hear when you drop the pitch, so killing it leaves a dark,
    # throaty, chest-resonant tone. All bandwidths are wide = throat, not whistle.
    "ah_bass": [
        (420.0, 90.0),    # F1: low & open -> deep, rounded
        (820.0, 110.0),   # F2: low and close to F1 -> very dark/covered
        (2400.0, 220.0),  # F3: wide, no focused ring -> throaty, not bright
        (3000.0, 240.0),  # F4
        (3800.0, 280.0),  # F5
    ],
}


# ---------------------------------------------------------------------------
# Consonant onset table -- the "articulation" that makes a note read as a sung
# *syllable* instead of a held organ tone. Each consonant is a brief starting
# vocal-tract shape the formants glide *out of* into the vowel (over cfg.artic_time),
# plus an onset gain (how closed/quiet the mouth is during the consonant: a nasal
# hum is quiet, a lateral "l" more open). Frequencies are the same five F1..F5
# slots as the vowels so the glide is a straight per-formant interpolation.
# m/n = nasal hums, l = lateral, d = a quick voiced onset. Ports as another
# static const table.
# ---------------------------------------------------------------------------
CONSONANTS = {
    #        [F1,    F2,     F3,     F4,     F5   ],  onset_gain
    "m": ([280.0, 900.0, 2200.0, 3400.0, 4500.0], 0.30),   # lips closed hum
    "n": ([280.0, 1500.0, 2600.0, 3400.0, 4500.0], 0.32),  # tongue-tip hum
    "l": ([360.0, 1300.0, 2700.0, 3400.0, 4500.0], 0.55),  # lateral, more open
    "d": ([300.0, 1800.0, 2700.0, 3400.0, 4500.0], 0.40),  # quick voiced onset
}

# Default diphthong partner a vowel drifts toward when a note glides (e.g. "ee"
# eases toward "oh", giving the "ee-oh" movement a real singer has). Used only
# when a voice enables glide_chance and leaves glide_vowel blank.
DIPHTHONG_PARTNER = {"ee": "oh", "oh": "oo", "oo": "oh", "ee_m": "oh",
                     "ah_m": "oh", "ah_bass": "oo"}


# ---------------------------------------------------------------------------
# Percussion "mouth" colors -- the beatbox voice.
# Same (freq, Q, gain) formant shape as the vowels, but tuned to color *noise*
# (and a kick's body) into vocal-sounding drum hits rather than sung vowels, so
# the beat still reads as coming from a mouth. Kept out of VOWEL_FORMANTS so the
# sung voices' vowel menu stays clean; the percussion synth reads this directly.
# Ports to C as another static const Formant[3] table.
# ---------------------------------------------------------------------------
PERC_FORMANTS = {
    # freq (Hz),   Q,    gain
    "kick": [                       # closed-lips "b" boom: low, rounded
        (150.0, 2.0, 1.00),
        (450.0, 3.0, 0.35),
        (900.0, 5.0, 0.12),
    ],
    "snare": [                      # "psh"/"eh" burst: bright mid body
        (500.0, 2.5, 0.70),
        (1650.0, 3.0, 1.00),
        (2900.0, 4.0, 0.65),
    ],
    "hat": [                        # "ts" fricative: airy top end
        (5200.0, 3.0, 0.70),
        (8200.0, 4.0, 1.00),
        (11500.0, 5.0, 0.55),
    ],
    "openhat": [                    # "tss" -- an open hat: a touch lower/looser
        (4600.0, 2.5, 0.70),
        (7400.0, 3.0, 1.00),
        (10500.0, 4.0, 0.60),
    ],
    "clap": [                       # "pf" hand-clap: noisy mid band
        (1000.0, 2.0, 0.80),
        (1750.0, 2.5, 1.00),
        (2700.0, 3.0, 0.60),
    ],
    "rim": [                        # "tk" rim/side-stick: short, bright click
        (1800.0, 3.0, 0.60),
        (2700.0, 3.5, 1.00),
        (3600.0, 4.0, 0.70),
    ],
    "tom": [                        # "dm" tom: low-mid rounded body
        (250.0, 2.0, 1.00),
        (520.0, 3.0, 0.40),
        (950.0, 4.0, 0.12),
    ],
}

# Nominal MIDI notes per hit so they still plot on the piano roll and so the
# generator and synth agree on pitch (GM drum map). Shared by both -- the tom
# fills encode a descending pitch as an offset from PERC_MIDI["tom"].
PERC_MIDI = {
    "kick": 36, "snare": 38, "hat": 42, "openhat": 46,
    "clap": 39, "rim": 37, "tom": 45,
}


@dataclass
class SessionConstitution:
    """Shared 'constitution' all three voices derive from, so they stay in tune.

    Broadcast equivalent: (key, scale, tempo, seed, bars) is what a lead doll
    would send over ESP-NOW; every doll reconstructs the same session from it.
    """

    key: str = "C"
    scale: str = "dorian"
    tempo: int = 60           # BPM (ambient default: slow, 40-90)
    seed: int = 42
    bars: int = 16
    beats_per_bar: int = 4
    sample_rate: int = 44100
    # --- arrangement (shared harmonic structure all voices read) ---
    phrase_bars: int = 4      # bars per phrase; cadence lands on the last bar
    chord_bars: int = 2       # harmonic rhythm: hold each chord this many bars
    # Chord progression: "generative" is the weighted Markov walk (endless, never
    # repeats); any other key of arrangement.PROGRESSIONS is a fixed, looping pop
    # progression (I-V-vi-IV etc.) -- the repetition is what makes it feel catchy.
    progression: str = "generative"
    # Baseline of the 0..1 energy contour. Higher = a steadier, more driven feel
    # (less breathing down to a hush); the poppy preset raises this.
    energy_floor: float = 0.35

    @property
    def sec_per_beat(self) -> float:
        return 60.0 / self.tempo

    @property
    def sec_per_bar(self) -> float:
        return self.sec_per_beat * self.beats_per_bar

    @property
    def total_seconds(self) -> float:
        return self.sec_per_bar * self.bars


@dataclass
class VoiceConfig:
    """Per-voice knobs. `octave` is the register offset in octaves from C4."""

    name: str
    vowel: str
    octave: int              # register offset (+ = higher)
    density: float           # 0..1 probability a slot plays vs rests
    # Which generation algorithm drives this voice. `name` is a free-form label
    # (editable, shown in the UI); `role` is what the generator dispatches on, so
    # renaming a voice or adding new ones never changes how notes are produced.
    # One of the keys in generator._GENERATORS: melody | harmony | drone | beat.
    role: str = "melody"
    # allowed random-walk steps in scale degrees
    walk_steps: tuple = (-2, -1, 1, 2)
    # How far (in octaves) the walk may roam below / above its home register before
    # it reflects back. 1.0 each = the classic two-octave ambit (one octave down,
    # one up) centered on the base. Shrink one side to pin the voice to a register:
    # e.g. walk_down=0 keeps a voice from ever descending below its home octave --
    # used by the cat, whose small-animal character lives entirely in the high
    # register (drop it an octave and the fixed formants read as a person, not a
    # cat), so it must not walk down into the lower octave.
    walk_down: float = 1.0
    walk_up: float = 1.0
    # where the walk begins, in scale degrees relative to the base register
    # (0 = base root). Just biases the starting pitch; the walk wanders from there.
    start_degree: int = 0
    # drone-only: pool of scale degrees to sustain, and how often it changes
    degree_pool: tuple = (0, 4)
    change_bars_min: int = 8
    change_bars_max: int = 16
    # envelope (seconds). Ambient: fast-ish attack, long exponential decay.
    attack: float = 0.02
    decay: float = 2.5
    # note length as a fraction of a beat's grid slot (before decay tail)
    note_frac: float = 0.9
    amp: float = 0.9
    # Where this voice sits in the auto-leveled mix, in decibels. The mixer first
    # matches every voice to the same loudness (by RMS), then applies this offset:
    # 0 = matched with the others, +3 = a touch louder, -3 = a touch quieter. Use
    # this (not `amp`) to balance a voice in the mix -- `amp` is cancelled out by
    # the loudness match, but shows through on solo renders.
    mix_level_db: float = 0.0

    # --- arrangement response (how this voice reads the shared structure) ---
    # Probability a note on a strong beat snaps to the current chord's tones.
    # Weak beats/subdivisions stay as walked (passing tones). Cadence bars force
    # this higher so voices converge. Drone follows the root directly (see below).
    chord_lock: float = 0.6
    # Per-beat density multipliers (metric accent): index by beat-in-bar, wrapping.
    # Strong beats (1 and 3) favored so a pulse emerges from the flat grid.
    beat_accent: tuple = (1.3, 0.7, 1.1, 0.6)
    # Probability a beat splits into two eighth notes (scaled by energy).
    subdivide: float = 0.25
    # Motif development: a short cell of scale-degree deltas the voice restates
    # and varies for `motif_bars` before regenerating -- repetition-with-variation.
    motif_len: int = 4
    motif_bars: int = 2
    # How strongly density/amplitude/register track the 0..1 energy contour.
    energy_response: float = 0.6
    # Call-and-response: the voice thins out on phrases whose parity != this.
    # 0 or 1 to trade phrases with another voice; -1 to always play (drone).
    answer_parity: int = -1
    # Pentatonic mask (melody/harmony voices): when True the free walk is snapped
    # to the major scale's pentatonic subset (scales.PENTATONIC_MASK), skipping the
    # 4th and leading tone so passing tones stay safe and singable. Strong-beat
    # chord snapping still lands on any triad tone. Only meaningful with a 7-note
    # scale like "major". No effect on drone/beat roles.
    pentatonic: bool = False

    # --- "voice-likeness" controls (all cheap / fixed-point portable) ---
    # Vibrato: a sine LFO on pitch, eased in after a delay (singers don't start
    # a note with vibrato -- it blooms a moment in). depth is in semitones.
    vibrato_hz: float = 5.5
    vibrato_semitones: float = 0.35
    vibrato_delay: float = 0.35      # seconds before vibrato starts
    vibrato_ramp: float = 0.6        # seconds to ease vibrato to full depth
    # Tremolo: amplitude wobble coupled to the vibrato LFO (0..1 of full swing).
    tremolo: float = 0.12
    # Pitch scoop: glide up into the target pitch at the note onset.
    scoop_semitones: float = 0.4
    scoop_time: float = 0.07         # time-constant of the scoop (seconds)
    # Jitter/shimmer: tiny per-note random detune (cents) and amplitude (fraction).
    jitter_cents: float = 12.0
    shimmer: float = 0.06
    # Aspiration/breath: vowel-colored noise mixed into the source (0..1).
    breath: float = 0.06
    # Glottal spectral tilt: one-pole lowpass cutoff (Hz). With the glottal-pulse
    # source this is a gentle brightness trim (the source already rolls off
    # correctly), not the anti-buzz band-aid it was for the raw sawtooth. 0 = off.
    tilt_hz: float = 3600.0
    # Glottal source "voice quality": the open quotient of the glottal pulse --
    # the fraction of each cycle the glottis is open. Low (~0.4) = a pressed, edgy,
    # bright tone; high (~0.85) = a soft, breathy, mellow tone. This is the shape
    # of the vocal-fold pulse itself, the biggest lever on vocal *character*.
    open_quotient: float = 0.6
    # Unison detune: sum this many slightly detuned copies of the glottal source, so
    # one voice thickens into a small section singing the same line in unison (the
    # copies beat against each other = a natural chorus/choir shimmer). 1 = a single
    # voice (the original, untouched path). detune_cents is the total pitch spread
    # across the copies -- a few cents reads as a tight section, ~15-25 as a looser,
    # wider choir. Cheap: just N glottal oscillators summed (keep N small, 2-3).
    detune_voices: int = 1
    detune_cents: float = 12.0
    # Sub-body: mix a clean low sine at the note's own fundamental *underneath* the
    # voice (bypassing the formants, so it stays pure and deep rather than colored
    # bright). This is the "feel it in your chest" weight -- it reinforces the felt
    # low fundamental a small formant-shaped voice otherwise lacks. 0 = off; ~0.2-0.4
    # is a solid chest without booming. One extra sine oscillator, so ESP32-cheap.
    sub: float = 0.0

    # --- articulation: consonant onsets + vowel glides (makes it sound *sung*) ---
    # Probability a note begins with a soft consonant onset (m/n/l/d) that the
    # formants open out of into the vowel -- the single strongest "it's singing"
    # cue. 0 = pure sustained vowels (organ-like); higher = more syllabic.
    consonant_chance: float = 0.45
    # Pool of consonant onsets to pick from (keys of config.CONSONANTS).
    consonants: tuple = ("m", "n", "l", "d")
    # Seconds for the mouth to open from the consonant/onset into the vowel (also
    # the vowel-attack transition time when there's no consonant).
    artic_time: float = 0.06
    # Seconds the consonant onset mouth-shape is HELD closed before it starts
    # opening into the vowel. 0 = the onset immediately slides into the vowel (a
    # smooth approximant -- an "m" glides open so fast it reads as a "w"). Give it
    # a brief hold and the lips actually sit shut on the nasal murmur first, so the
    # onset reads as a true stop ("m"/"n"/"d") before releasing. Only affects notes
    # that get a consonant onset; the held span stays at the onset's quiet gain.
    onset_hold: float = 0.0
    # Probability the vowel drifts toward a second vowel across the note (a
    # diphthong, e.g. "ee"->"oh"). Adds slow formant motion within a held note.
    glide_chance: float = 0.25
    # Target vowel for that drift; "" = use config.DIPHTHONG_PARTNER[vowel].
    glide_vowel: str = ""

    # --- percussion / beatbox voice (only used when percussion=True) ---
    # When set, this voice ignores pitch/vowel/vibrato entirely and is rendered
    # as vocal-sounding drum hits (kick/snare/hat) laid on the beat grid.
    percussion: bool = False
    beat_steps: int = 16             # rhythmic slots per bar (16 = sixteenth notes)
    swing: float = 0.12              # push offbeat slots later, as a fraction of a slot
    # --- groove variation & humanization (what keeps it from sounding looped) ---
    variation: float = 0.3           # per-bar chance to re-pick each drum's pattern variant
    ghost_chance: float = 0.6        # scales the ghost-note / offbeat probabilities (0..1+)
    humanize_ms: float = 6.0         # random micro-timing jitter per hit (ms)
    humanize_vel: float = 0.18       # random per-hit velocity variation (fraction)
    # --- drum fills: an occasional bar ends with a random roll/tom run ---
    fill_chance: float = 0.18        # base chance a bar ends in a fill (scaled by energy;
                                     # forced high on cadence bars)
    # kick ("b"): a short pitched thump that drops in pitch, plus a lip-release click.
    click: float = 0.5               # amount of the noisy lip-release transient
    kick_hz: float = 105.0           # kick body start pitch
    kick_hz_end: float = 45.0        # pitch it falls to
    kick_pitch_tau: float = 0.03     # kick pitch-drop time constant (s)
    kick_decay: float = 0.16         # kick amplitude decay (s)
    # snare ("psh"): colored noise over a short tonal body.
    snare_tone_hz: float = 190.0     # tonal body under the snare noise
    snare_noise: float = 0.85        # noise vs tone balance (1 = all noise)
    snare_decay: float = 0.11        # snare amplitude decay (s)
    # Plosive attack: a sharp tongue/lip "p/t/k" transient snapped onto the FRONT
    # of the fricative hits (hat/openhat/snare/rim) and the voiced tom. This is the
    # hard mouth-consonant a human beatboxer punches out -- the "pt" in "ptss" and
    # the "t"/"k" in "tsk" -- that a drum machine's smooth noise burst lacks. 0 =
    # the old smooth attack; ~0.6-0.9 = crisp, spat-out consonants. A short (~2 ms)
    # broadband click, so it's ESP32-cheap (one noise burst + exp decay).
    plosive: float = 0.0
    # hat ("ts") / open hat ("tss") / clap ("pf") / rim ("tk") / tom ("dm").
    hat_decay: float = 0.045         # closed-hat amplitude decay (s)
    openhat_decay: float = 0.22      # open-hat amplitude decay (s)
    clap_decay: float = 0.09         # clap tail decay (s)
    rim_decay: float = 0.03          # rim/side-stick decay (s)
    tom_hz: float = 150.0            # tom body pitch (fills detune this per hit)
    tom_decay: float = 0.20          # tom amplitude decay (s)
    # Voiced tom: when set to a vowel name (a key of VOWEL_FORMANTS, e.g. "oo"/"oh"),
    # the tom roll is *sung* -- a harmonic-rich buzz at the tom pitch run through
    # that vowel's formant cascade with a "d" mouth-onset, so the fill reads as a
    # beatboxer going "da-da-da" / "oooo" instead of a bare drum sine. "" = the old
    # plain pitched-sine tom. Reuses the sung voices' formant cascade, so it stays
    # ESP32-cheap (a small harmonic stack + the existing resonator series).
    tom_vowel: str = ""
    # loudness of the tom drumroll (the descending fill). toms are a pitched sine
    # sitting in the same low-mid band as the drone/harmony pads, so they mask
    # easily; push this up to make the roll cut through. 1.0 = the old level.
    tom_level: float = 2.4


def default_voices() -> dict:
    """The three established dolls: melody=ee upper, harmony=oh mid, drone=oo low."""
    return {
        "melody": VoiceConfig(
            name="melody", role="melody", vowel="ee", octave=1, density=0.55,
            walk_steps=(-2, -1, 1, 2), attack=0.06, decay=1.8, note_frac=0.8,
            vibrato_hz=5.7, vibrato_semitones=0.4, scoop_semitones=0.5,
            # a present, articulate lead: fairly pressed tone with frequent soft
            # consonant onsets ("la"/"na"/"dee") and occasional diphthong drift
            open_quotient=0.5, consonant_chance=0.55, artic_time=0.05, glide_chance=0.35,
            # lead line: loosely chord-locked (room to roam), lively subdivisions,
            # develops the longest motifs, and answers on odd phrases
            chord_lock=0.5, subdivide=0.4, motif_len=4, motif_bars=2,
            energy_response=0.7, answer_parity=1,
        ),
        "harmony": VoiceConfig(
            name="harmony", role="harmony", vowel="oh", octave=0, density=0.35, start_degree=2,
            attack=0.08, decay=2.5, note_frac=0.9,
            vibrato_hz=5.2, vibrato_semitones=0.3,
            # inner voice: rounder/softer tone, gentler articulation than the lead
            open_quotient=0.62, consonant_chance=0.3, glide_chance=0.2,
            # inner voice: tightly chord-locked, calmer rhythm, answers on even
            # phrases so it fills the melody's rests (call-and-response)
            chord_lock=0.75, subdivide=0.1, motif_len=3, motif_bars=2,
            energy_response=0.5, answer_parity=0,
        ),
        "drone": VoiceConfig(
            name="drone", role="drone", vowel="oo", octave=-1, density=1.0,
            degree_pool=(0, 3, 4), change_bars_min=8, change_bars_max=16,
            attack=0.4, decay=6.0, note_frac=1.0, amp=0.7,
            # a drone breathes slowly: gentle, slow vibrato, no scoop, more air
            vibrato_hz=4.6, vibrato_semitones=0.18, vibrato_delay=0.8,
            vibrato_ramp=1.5, scoop_semitones=0.0, tremolo=0.08, breath=0.09,
            # sustained pad: pure legato held vowels (no consonants), soft/breathy
            # tone, and only a slow vowel drift for gentle movement
            open_quotient=0.78, consonant_chance=0.0, glide_chance=0.15, artic_time=0.2,
            # foundation: tracks the chord root directly, never subdivides or
            # rests, and always sounds (answer_parity=-1)
            chord_lock=1.0, subdivide=0.0, energy_response=0.25, answer_parity=-1,
        ),
        "opera": VoiceConfig(
            # A male opera singer practicing: slow, deliberate "meeee" lines with
            # big blooming vibrato and an expressive swoop into each note. Uses the
            # melody algorithm (a foreground solo line); the operatic character is
            # all timbre + vibrato + register, not a special note pattern.
            name="opera", role="melody", vowel="ee_m", octave=0, density=0.4,
            walk_steps=(-2, -1, 1, 2), start_degree=0,
            # gentle vocal onset, long sustain on the held note, notes sung legato
            attack=0.10, decay=3.0, note_frac=0.95, amp=0.9,
            # operatic vibrato: wide, and blooms in a moment after the note settles
            vibrato_hz=5.5, vibrato_semitones=0.6, vibrato_delay=0.5, vibrato_ramp=0.9,
            tremolo=0.15,
            # expressive portamento swoop up into each pitch
            scoop_semitones=0.6, scoop_time=0.10,
            # mostly full-voiced with a touch of air; warm/chesty tone (lower tilt).
            # pressed glottal tone for operatic "ring"; soft "m"/"n" onsets ("meee")
            breath=0.05, shimmer=0.05, jitter_cents=10.0, tilt_hz=3200.0,
            open_quotient=0.45, consonant_chance=0.3, consonants=("m", "n"),
            artic_time=0.08, glide_chance=0.2,
            # deliberate: fairly chord-locked, calm rhythm, some motif repetition,
            # and always sounds (a soloist practicing, not trading phrases)
            chord_lock=0.7, subdivide=0.15, motif_len=4, motif_bars=2,
            energy_response=0.6, answer_parity=-1,
        ),
        "beat": VoiceConfig(
            name="beat", role="beat", vowel="oo", octave=0, density=1.0,
            # a beatboxer: unpitched vocal drum hits on the grid. vowel/octave are
            # inert here (percussion path). decay=0 keeps the piano-roll blocks tight.
            percussion=True, amp=0.85, decay=0.0,
            # tracks the energy contour (busier hats/ghost notes on swells) and,
            # like the drone, always plays (answer_parity=-1)
            energy_response=0.55, answer_parity=-1,
        ),
    }


# ---------------------------------------------------------------------------
# Presets: named bundles of session + voice settings the GUI can apply in one
# click, so a whole "mood" is selectable without hand-tweaking every knob.
# ---------------------------------------------------------------------------
def poppy_voices() -> dict:
    """The default dolls retuned for an upbeat, child-friendly pop sound.

    Built on default_voices(): melody + harmony free-walk over the *pentatonic*
    subset of the major scale (safe, singable), and the beat voice is enabled with
    a steadier, driving groove (a four-on-the-floor kick lives in generator's kick
    variants). Timbre/vibrato are left alone -- this preset is about the notes."""
    voices = {name: default_voices()[name] for name in ("melody", "harmony", "drone", "beat")}
    voices["melody"].pentatonic = True
    voices["harmony"].pentatonic = True
    # a tighter, more locked-in lead for a pop hook (less wandering than ambient)
    voices["melody"].chord_lock = 0.6
    # drive the groove a little harder and thicken the offbeat hats
    voices["beat"].variation = 0.25
    voices["beat"].fill_chance = 0.12
    return voices


# Session-level overrides for the poppy preset (major triads, a looping pop
# progression, a lift in tempo, and a raised energy floor for a driven feel).
POPPY_SESSION = {
    "scale": "major",
    "progression": "axis",   # I-V-vi-IV
    "tempo": 128,
    "energy_floor": 0.55,
}


def _chant_voice(choir: bool) -> "VoiceConfig":
    """A Gregorian-style chanter that sits in the drone's low foundation slot.

    Deliberately built on the *melody* algorithm, not the drone one: the drone
    role holds a single note for many bars, which would fire our syllable onset
    only once every ~8 bars (a held "mmmaah" pad). Chanting is a syllable roughly
    per beat, so we want a slow, sparse, low melodic *line* -- one note = one sung
    syllable (m/n/l onset opening into a warm male "ah"). It's tightly chord-locked
    so it stays modal/consonant, nearly vibrato-free (plainchant is flat), and
    always sings (answer_parity=-1) so it fills the low bed the drone used to.

    choir=True thickens the single chanter into a small section singing in unison
    (a few detuned voices) with a touch more air and spread -- a monastery choir.
    """
    return VoiceConfig(
        name="chant", role="melody", vowel="ah_m", octave=-1,
        walk_steps=(-2, -1, 1, 2), start_degree=0,
        # slow, low, deliberate: long notes sung legato, gentle onset, warm level
        density=0.3, note_frac=0.95, attack=0.12, decay=2.2, amp=0.8,
        # nearly flat plainchant pitch: a bare human waver, no swoop, lands squarely
        vibrato_hz=4.5, vibrato_semitones=0.07, vibrato_delay=0.9, vibrato_ramp=1.6,
        scoop_semitones=0.0, tremolo=0.05,
        # warm, slightly-ringing male tone that sings syllables (m/n/l) legato with
        # low air and only a faint vowel drift
        open_quotient=0.55, breath=0.11 if choir else 0.07,
        consonant_chance=0.8, consonants=("m", "n", "l"),
        artic_time=0.14, glide_chance=0.12,
        # solo = one clean voice; choir = a few detuned voices in unison, a little
        # more per-voice life so the section spreads instead of sounding cloned
        detune_voices=3 if choir else 1, detune_cents=16.0,
        shimmer=0.09 if choir else 0.05, jitter_cents=16.0 if choir else 8.0,
        # stays modal/consonant, calm rhythm, a repeating refrain, always sounds
        chord_lock=0.85, subdivide=0.1, motif_len=4, motif_bars=2,
        energy_response=0.3, answer_parity=-1,
    )


def chant_solo_voices() -> dict:
    """A lone Gregorian chanter in place of the drone: a warm, low male "ah" singing
    slow Latin-like syllables, nearly vibrato-free, filling the foundation. The
    melody, harmony and beat are the usual dolls."""
    voices = {name: default_voices()[name] for name in ("melody", "harmony", "beat")}
    voices["chant"] = _chant_voice(choir=False)
    return voices


def chant_choir_voices() -> dict:
    """Like chant_solo but the chanter is thickened into a small section singing in
    unison (a few detuned voices), airier and wider -- a monastery choir under the
    mix. Same melody/harmony/beat."""
    voices = {name: default_voices()[name] for name in ("melody", "harmony", "beat")}
    voices["chant"] = _chant_voice(choir=True)
    return voices


def _bass_chant_voice(choir: bool = False) -> "VoiceConfig":
    """A basso-profondo chanter -- the deep, chest-felt version of the chanter.

    Three things make it read as *deep* rather than a bright line dropped low:
    the "ah_bass" vowel (all formants shifted down, the bright ring removed), a
    hard top-end rolloff (low tilt_hz) so no brightness survives, and a strong
    `sub` sine reinforcing the felt low fundamental. It sits an octave below the
    other chanter, and moves in small steps with long sustained notes so the low
    register stays smooth instead of choppy.

    choir=True thickens it into a small section of deep voices singing in unison (a
    few detuned copies, a touch more air/spread) -- a wall of low monastery voices.
    The detune is kept tight because slow beating gets muddy this low.
    """
    return VoiceConfig(
        name="chant-bass-choir" if choir else "chant-bass",
        role="melody", vowel="ah_bass", octave=-2,
        # small steps + sparse, fully-sustained notes = a smooth deep line, not a
        # choppy low walk
        walk_steps=(-1, 1), start_degree=0,
        density=0.22, note_frac=1.0, attack=0.18, decay=3.0, amp=0.95,
        # nearly flat, slow, no swoop -- a still, deep drone-chant
        vibrato_hz=4.2, vibrato_semitones=0.05, vibrato_delay=1.0, vibrato_ramp=1.8,
        scoop_semitones=0.0, tremolo=0.04,
        # dark & chesty: low tilt kills brightness, moderate body, gentle syllables,
        # and a strong sub for the weight you feel in your chest
        open_quotient=0.55, tilt_hz=1500.0, breath=0.09 if choir else 0.05, sub=0.35,
        consonant_chance=0.6, consonants=("m", "n", "l"),
        artic_time=0.18, glide_chance=0.08,
        # solo = one clean deep voice; choir = a few tightly-detuned voices in unison
        detune_voices=3 if choir else 1, detune_cents=8.0,
        shimmer=0.07 if choir else 0.04, jitter_cents=12.0 if choir else 7.0,
        # rock-solid on the chord, always sounding, a repeating refrain
        chord_lock=0.9, subdivide=0.0, motif_len=4, motif_bars=2,
        energy_response=0.25, answer_parity=-1,
    )


def chant_bass_voices() -> dict:
    """A deep, chest-felt basso-profondo chanter in the drone's slot -- darker and a
    full octave lower than chant_solo, with real sub weight. melody/harmony/beat as
    usual."""
    voices = {name: default_voices()[name] for name in ("melody", "harmony", "beat")}
    voices["chant"] = _bass_chant_voice(choir=False)
    return voices


def chant_bass_choir_voices() -> dict:
    """The bass chanter thickened into a section of deep voices singing in unison --
    a wall of low monastery voices. melody/harmony/beat as usual."""
    voices = {name: default_voices()[name] for name in ("melody", "harmony", "beat")}
    voices["chant"] = _bass_chant_voice(choir=True)
    return voices


# ---------------------------------------------------------------------------
# On-disk voice library (voices/*.json). The GUI reads/writes these; this loader
# lets the CLI testbed audition a saved voice too. Kept here (not in the GUI) so
# it works without the GUI's dependencies. This is host-side tooling only -- the
# firmware ships baked-in VoiceConfigs, not JSON.
# ---------------------------------------------------------------------------
VOICES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")


def voice_from_dict(d: dict) -> "VoiceConfig":
    """Rebuild a VoiceConfig from a plain (JSON) dict, coercing each field to its
    declared type. Missing fields fall back to the dataclass defaults, so partial
    or older JSON still loads."""
    cfg = VoiceConfig(
        name=str(d.get("name", "voice")),
        vowel=str(d.get("vowel", "oo")),
        octave=int(d.get("octave", 0)),
        density=float(d.get("density", 0.4)),
    )
    for f in _dc_fields(VoiceConfig):
        if f.name in ("name", "vowel", "octave", "density") or f.name not in d:
            continue
        cur, val = getattr(cfg, f.name), d[f.name]
        if isinstance(cur, tuple):
            setattr(cfg, f.name, tuple(val))
        elif isinstance(cur, bool):
            setattr(cfg, f.name, bool(val))
        elif isinstance(cur, int):
            setattr(cfg, f.name, int(val))
        elif isinstance(cur, float):
            setattr(cfg, f.name, float(val))
        else:
            setattr(cfg, f.name, val)
    return cfg


def load_library_voice(name: str) -> "VoiceConfig":
    """Load voices/<name>.json (name is the filename stem) into a VoiceConfig."""
    path = os.path.join(VOICES_DIR, f"{name}.json")
    with open(path, "r") as fh:
        return voice_from_dict(json.load(fh))
