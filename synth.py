"""DSP / synthesis -- numpy only. No scipy, no librosa.

The signal chain per SUNG note is:
    glottal-pulse oscillator -> (tilt) -> (breath) -> formant cascade -> ADSR -> buf

The source is a Rosenberg glottal-pulse derivative -- a physical model of the puff
of air the vocal folds release each cycle -- so it has the right spectral shape
natively and an `open_quotient` "voice quality" knob (pressed <-> breathy). The
formant stage is a *cascade* (series) of all-pole resonators, the physically
correct vocal-tract model, whose center frequencies move over the note to
articulate a soft consonant onset (m/n/l/d) and an optional vowel glide -- the
formant *motion* is what makes it read as singing rather than a filtered organ.
The percussion voice keeps the older parallel bandpass path (formant_filter),
which is the right tool for coloring noise into mouth-made drum hits.

The biquad coefficient math is written out by hand (RBJ audio-EQ cookbook /
Klatt resonator) so it ports almost line-for-line to fixed-point C on the ESP32.
Everything works at a fixed sample rate and avoids anything that needs
arbitrary-precision floats.
"""

import math

import numpy as np

from config import (CONSONANTS, DIPHTHONG_PARTNER, PERC_FORMANTS, PERC_MIDI,
                    VOWEL_FORMANTS, SessionConstitution, VoiceConfig)
from scales import midi_to_hz

# The two recursive filters below (one-pole and biquad) are the whole render
# cost: each is a per-sample feedback loop that can't be vectorized in numpy.
# We JIT them with numba when it's available -- the loop body is left exactly as
# it would be in C, so it still ports line-for-line to the ESP32. Without numba
# the same functions run as plain Python (correct, just slow); the desktop
# testbed installs numba (see requirements.txt) to make renders near-instant.
try:
    from numba import njit
except ImportError:  # pragma: no cover - fallback keeps pure-numpy behaviour
    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        return wrap(args[0]) if args and callable(args[0]) else wrap


@njit(cache=True)
def _one_pole_lp_kernel(x, a, b):
    y = np.empty_like(x)
    yp = 0.0
    for n in range(x.shape[0]):
        yp = b * x[n] + a * yp
        y[n] = yp
    return y


@njit(cache=True)
def _biquad_kernel(x, b0, b1, b2, a1, a2):
    y = np.empty_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for n in range(x.shape[0]):
        xn = x[n]
        yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[n] = yn
        x2, x1 = x1, xn
        y2, y1 = y1, yn
    return y


@njit(cache=True)
def _reson_tv_kernel(x, b0, a1, a2):
    """Time-varying all-pole (two-pole) resonator: y = b0*x - a1*y1 - a2*y2.

    Same feedback recurrence as _biquad_kernel but with *per-sample* coefficient
    arrays, so a formant's center frequency can glide over the note (consonant ->
    vowel articulation, diphthong drift). No feed-forward zeros -> a pure resonator,
    which is what a vocal-tract cavity is. On the MCU this is the same multiply-add
    loop, just reading the coefficient from a small ramp table each sample.
    """
    y = np.empty_like(x)
    y1 = y2 = 0.0
    for n in range(x.shape[0]):
        yn = b0[n] * x[n] - a1[n] * y1 - a2[n] * y2
        y[n] = yn
        y2 = y1
        y1 = yn
    return y


# ---------------------------------------------------------------------------
# Oscillator
# ---------------------------------------------------------------------------
def sawtooth(freq: float, n: int, sr: int) -> np.ndarray:
    """Naive phase-accumulator sawtooth in [-1, 1].

    Uses an explicit per-sample phase increment (like a fixed-point phase
    accumulator would on the MCU), not a closed-form vectorized trick, so the
    structure matches the C port.
    """
    inc = freq / sr                       # cycles per sample
    phase = (np.arange(n, dtype=np.float64) * inc) % 1.0
    return 2.0 * phase - 1.0              # ramp 0..1 -> -1..1


def sawtooth_fm(freq_inst: np.ndarray, sr: int) -> np.ndarray:
    """Sawtooth whose frequency varies per sample (for vibrato/scoop/jitter).

    `freq_inst[n]` is the instantaneous frequency in Hz. Phase is the running
    sum of per-sample increments -- exactly a fixed-point phase accumulator on
    the MCU, where the increment register is updated each sample from the LFO.
    """
    inc = freq_inst / sr
    phase = np.cumsum(inc) % 1.0
    return 2.0 * phase - 1.0


def glottal_fm(freq_inst: np.ndarray, sr: int, open_quotient: float = 0.6) -> np.ndarray:
    """Rosenberg glottal-pulse *derivative* source, one pulse per cycle.

    Replaces the raw sawtooth as the excitation. A real voice is driven by the
    puff of air the vocal folds release each cycle -- a smooth open phase then a
    fast snap shut. We generate the *derivative* of that flow (the true excitation,
    once lip radiation is folded in): a gentle positive hump during opening and a
    sharp negative spike at closure. That spike is what excites the formants and
    gives a voiced buzz; the smooth shape means far less aliasing than a hard
    sawtooth ramp, and it has the right ~-6..-12 dB/oct rolloff without needing the
    tilt band-aid.

    `open_quotient` (Oq) is the fraction of each cycle the glottis is open -- the
    "voice quality" knob. Small Oq -> narrow, edgy, pressed (bright, more high
    harmonics); large Oq -> wide, soft, breathy (mellow). Phase is the same
    per-sample accumulator as sawtooth_fm, so vibrato/scoop/jitter carry through.
    """
    inc = freq_inst / sr
    phase = np.cumsum(inc) % 1.0            # 0..1 within each glottal cycle
    oq = min(max(open_quotient, 0.3), 0.9)
    tp = oq * 0.66                          # end of the opening (rising) phase
    te = oq                                 # closure instant (end of open phase)
    tn = te - tp                            # closing duration (the fast snap)

    d = np.zeros_like(phase)
    opening = phase < tp
    closing = (phase >= tp) & (phase < te)
    # derivative of 0.5*(1-cos(pi*p/tp)) on the opening ramp
    d[opening] = (math.pi / tp) * 0.5 * np.sin(math.pi * phase[opening] / tp)
    # derivative of cos(pi*(p-tp)/(2*tn)) on the closing snap (peaks negative at te)
    d[closing] = -(math.pi / (2.0 * tn)) * np.sin(math.pi * (phase[closing] - tp) / (2.0 * tn))
    # normalize by the closure-spike magnitude so level stays stable across Oq
    return d / (math.pi / (2.0 * tn))


def one_pole_lp(x: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    """One-pole lowpass:  y[n] = b*x[n] + a*y[n-1].

    Approximates the glottal source's ~-12 dB/oct rolloff so the raw sawtooth
    stops sounding buzzy/reedy. Trivial to port (one multiply-add per sample).
    """
    a = math.exp(-2.0 * math.pi * cutoff / sr)
    b = 1.0 - a
    return _one_pole_lp_kernel(x, a, b)


# ---------------------------------------------------------------------------
# Biquad bandpass -- RBJ cookbook, coefficients explicit
# ---------------------------------------------------------------------------
class Biquad:
    """Single bandpass biquad (constant 0 dB peak gain variant of RBJ BPF).

    Direct Form I. The process() loop is intentionally a plain sample loop so it
    reads like the C you'd write:  y = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2;
    """

    def __init__(self, f0: float, q: float, sr: int):
        w0 = 2.0 * math.pi * f0 / sr
        cos_w0 = math.cos(w0)
        sin_w0 = math.sin(w0)
        alpha = sin_w0 / (2.0 * q)

        # Bandpass, constant 0 dB peak gain (RBJ):
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha

        # Normalize by a0 so a0 == 1 (as we'd bake in for the MCU).
        self.b0 = b0 / a0
        self.b1 = b1 / a0
        self.b2 = b2 / a0
        self.a1 = a1 / a0
        self.a2 = a2 / a0

    def process(self, x: np.ndarray) -> np.ndarray:
        return _biquad_kernel(x, self.b0, self.b1, self.b2, self.a1, self.a2)


def formant_filter(x: np.ndarray, formants, sr: int) -> np.ndarray:
    """Parallel bandpass biquads, gain-weighted and summed (percussion path).

    `formants` is an explicit list of (freq, Q, gain) -- the percussion voice's
    "mouth colors" (PERC_FORMANTS), which color *noise* into drum hits. Parallel
    bandpass is the right tool there; the sung voices use the formant *cascade*
    below instead.
    """
    out = np.zeros_like(x)
    for freq, q, gain in formants:
        bq = Biquad(freq, q, sr)
        out += gain * bq.process(x)
    return out


# ---------------------------------------------------------------------------
# Formant cascade + articulation -- the sung-voice vocal-tract model.
# A series of all-pole resonators (Klatt style, unity DC gain) whose center
# frequencies MOVE over the note to articulate a soft consonant onset and an
# optional vowel glide. The motion is the main thing that makes it read as sung.
# ---------------------------------------------------------------------------
# Cascaded resonators ring loud at F1; this trims the stage back into headroom.
# Tuned by ear on the testbed -- mix()/master_vol handle final level.
_CASCADE_GAIN = 0.16


def _formant_freqs(spec):
    """(freqs, bws) float arrays from a VOWEL_FORMANTS entry of (freq, bw) pairs."""
    freqs = np.array([f for f, _ in spec], dtype=np.float64)
    bws = np.array([b for _, b in spec], dtype=np.float64)
    return freqs, bws


def _articulation(n: int, sr: int, cfg: VoiceConfig, rng):
    """Per-formant center-freq trajectories + an onset amplitude envelope.

    Keyframes across the note: [consonant onset] -> sustain vowel (reached at
    `artic_time`) -> diphthong target (reached at note end). Each formant center
    is interpolated straight through those keyframes, so the cascade's resonances
    sweep like a mouth opening from a consonant into a vowel and drifting on. The
    consonant also starts quieter (a closed mouth), which the returned amplitude
    envelope opens up. All choices are drawn from the seeded per-note `rng`, so
    renders stay reproducible without touching the generator.
    """
    a_freqs, bws = _formant_freqs(VOWEL_FORMANTS[cfg.vowel])

    # diphthong: does this note drift toward a second vowel by its end?
    if cfg.glide_chance > 0.0 and rng.random() < cfg.glide_chance:
        vb = cfg.glide_vowel or DIPHTHONG_PARTNER.get(cfg.vowel, cfg.vowel)
        b_freqs, _ = _formant_freqs(VOWEL_FORMANTS.get(vb, VOWEL_FORMANTS[cfg.vowel]))
    else:
        b_freqs = a_freqs

    # consonant onset: a brief starting mouth-shape the formants open out of
    onset_freqs = a_freqs
    onset_gain = 1.0
    if cfg.consonant_chance > 0.0 and cfg.consonants and rng.random() < cfg.consonant_chance:
        cons = cfg.consonants[int(rng.integers(len(cfg.consonants)))]
        spec = CONSONANTS.get(cons)
        if spec is not None:
            onset_freqs = np.array(spec[0], dtype=np.float64)
            onset_gain = spec[1]

    t = np.arange(n, dtype=np.float64) / sr
    dur = max(float(t[-1]), 1e-6)
    # hold the onset mouth-shape shut for onset_hold, THEN open over artic_time --
    # the held nasal murmur is what makes an "m" read as a stop and not a "w" glide.
    hold = min(cfg.onset_hold, dur)
    at = min(cfg.artic_time, max(dur - hold, 1e-6))
    r1 = np.clip((t - hold) / max(at, 1e-6), 0.0, 1.0)          # onset -> vowel_a
    r2 = np.clip((t - hold - at) / max(dur - hold - at, 1e-6), 0.0, 1.0)  # vowel_a -> vowel_b

    freq_tracks = []
    for i in range(len(a_freqs)):
        seg = onset_freqs[i] + (a_freqs[i] - onset_freqs[i]) * r1
        freq_tracks.append(seg + (b_freqs[i] - a_freqs[i]) * r2)

    artic_amp = onset_gain + (1.0 - onset_gain) * r1
    return freq_tracks, bws, artic_amp


def formant_cascade(x: np.ndarray, freq_tracks, bws, sr: int) -> np.ndarray:
    """Cascade of time-varying all-pole resonators -> the vocal-tract response.

    One Klatt resonator per formant (y = A*x + B*y1 + C*y2, unity gain at DC),
    run in series. The center frequency is a per-sample track (from _articulation);
    the bandwidth is constant per formant. Coefficients derive by hand so the loop
    ports straight to C.
    """
    out = x
    for freqs, bw in zip(freq_tracks, bws):
        r = math.exp(-math.pi * bw / sr)          # pole radius (scalar per formant)
        c = r * r                                 # a2 = r^2  (C = -r^2)
        theta = (2.0 * math.pi / sr) * freqs      # per-sample pole angle
        b_coef = 2.0 * r * np.cos(theta)          # Klatt B
        a1 = -b_coef
        a2 = np.full_like(b_coef, c)
        b0 = 1.0 - b_coef + c                      # A = 1 - B - C
        out = _reson_tv_kernel(out, b0, a1, a2)
    return _CASCADE_GAIN * out


# ---------------------------------------------------------------------------
# Envelope
# ---------------------------------------------------------------------------
def adsr_envelope(n: int, sr: int, attack: float, decay: float) -> np.ndarray:
    """Fast-ish linear attack then exponential decay over the note's length.

    Simplified ADSR: attack ramp to 1.0, then exp decay with time-constant `decay`.
    """
    env = np.empty(n, dtype=np.float64)
    a = min(int(attack * sr), n)
    if a > 0:
        env[:a] = np.linspace(0.0, 1.0, a, endpoint=False)
    # exponential decay for the remainder
    d = n - a
    if d > 0:
        t = np.arange(d, dtype=np.float64) / sr
        env[a:] = np.exp(-t / max(decay, 1e-4))
    return env


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _total_samples(events, const: SessionConstitution) -> int:
    end = const.total_seconds
    for ev in events:
        end = max(end, ev.start + ev.duration)
    return int(math.ceil(end * const.sample_rate)) + 1


def _pitch_and_amp_mod(n: int, sr: int, cfg: VoiceConfig, rng):
    """Per-sample pitch offset (semitones) and amplitude modulation for a note.

    Combines vibrato (delayed, eased-in sine LFO), a pitch scoop into the note,
    a constant per-note jitter detune, and a coupled tremolo. All deterministic
    given the seeded per-note `rng`, so renders stay reproducible.
    """
    t = np.arange(n, dtype=np.float64) / sr
    # vibrato eases in: 0 before `delay`, ramping to 1 over `ramp` seconds
    onset = np.clip((t - cfg.vibrato_delay) / max(cfg.vibrato_ramp, 1e-4), 0.0, 1.0)
    lfo = np.sin(2.0 * math.pi * cfg.vibrato_hz * t)
    vibrato = cfg.vibrato_semitones * onset * lfo
    # scoop: start flat below the pitch and glide up (decaying offset)
    scoop = -cfg.scoop_semitones * np.exp(-t / max(cfg.scoop_time, 1e-4))
    # jitter: one small random detune per note (a few cents), constant over it
    jitter = (cfg.jitter_cents / 100.0) * rng.standard_normal()
    semis = vibrato + scoop + jitter
    # tremolo rides the same LFO (amplitude dips/rises with the vibrato)
    tremolo = 1.0 + cfg.tremolo * onset * lfo
    return semis, tremolo


# ---------------------------------------------------------------------------
# Percussion (beatbox) synthesis -- vocal-sounding drum hits.
# Each hit is a short noise/tone burst shaped by a "mouth" formant color
# (PERC_FORMANTS) so kick/snare/hat read as coming from a mouth, not a drum
# machine. Same cheap primitives as the sung voices (sine, noise, biquads,
# exp env), so it ports to the ESP32 the same way.
# ---------------------------------------------------------------------------
def _plosive_front(n: int, sr: int, cfg: VoiceConfig, rng) -> np.ndarray:
    """A sharp tongue/lip "p/t/k" transient for the front of a fricative hit.

    A human beatboxer spits each "ts"/"psh" out with a hard consonant burst; a
    drum machine's smooth noise decay doesn't have it. This is that burst: a very
    short (~2 ms) broadband noise spike, scaled by cfg.plosive. One noise buffer
    and one exp decay -- ESP32-cheap. Returns zeros when plosive is off.
    """
    if cfg.plosive <= 0.0:
        return np.zeros(n, dtype=np.float64)
    t = np.arange(n, dtype=np.float64) / sr
    return cfg.plosive * rng.standard_normal(n) * np.exp(-t / 0.002)


def _perc_kick(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A "b": short pitched thump dropping in pitch, plus a lip-release click."""
    t = np.arange(n, dtype=np.float64) / sr
    f = cfg.kick_hz_end + (cfg.kick_hz - cfg.kick_hz_end) * np.exp(-t / max(cfg.kick_pitch_tau, 1e-4))
    body = np.sin(2.0 * math.pi * np.cumsum(f) / sr)
    # the plosive lip-release: a very short colored-noise transient at the front
    click = formant_filter(rng.standard_normal(n), PERC_FORMANTS["kick"], sr)
    click *= np.exp(-t / 0.008)
    env = adsr_envelope(n, sr, 0.002, cfg.kick_decay)
    return (body + cfg.click * click) * env


def _perc_snare(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A "psh": colored breath noise over a brief tonal body."""
    t = np.arange(n, dtype=np.float64) / sr
    body = formant_filter(rng.standard_normal(n), PERC_FORMANTS["snare"], sr)
    tone = np.sin(2.0 * math.pi * cfg.snare_tone_hz * t)
    src = cfg.snare_noise * body + (1.0 - cfg.snare_noise) * tone
    env = adsr_envelope(n, sr, 0.002, cfg.snare_decay)
    return src * env + _plosive_front(n, sr, cfg, rng)


def _perc_hat(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A "ts": a very short airy fricative burst."""
    body = formant_filter(rng.standard_normal(n), PERC_FORMANTS["hat"], sr)
    env = adsr_envelope(n, sr, 0.001, cfg.hat_decay)
    return body * env + _plosive_front(n, sr, cfg, rng)


def _perc_openhat(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A "tss": like the hat but left open, so it rings longer."""
    body = formant_filter(rng.standard_normal(n), PERC_FORMANTS["openhat"], sr)
    env = adsr_envelope(n, sr, 0.001, cfg.openhat_decay)
    return body * env + _plosive_front(n, sr, cfg, rng)


def _perc_clap(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A "pf" hand-clap: a few fast noise transients then a short tail."""
    t = np.arange(n, dtype=np.float64) / sr
    body = formant_filter(rng.standard_normal(n), PERC_FORMANTS["clap"], sr)
    env = np.zeros(n, dtype=np.float64)
    for d in (0.0, 0.008, 0.016):        # three quick claps
        env += np.exp(-(t - d) / 0.006) * (t >= d)
    env += 0.6 * np.exp(-t / max(cfg.clap_decay, 1e-4))   # settling tail
    peak = env.max()
    if peak > 0.0:
        env /= peak
    return body * env


def _perc_rim(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A "tk" rim/side-stick: a short, bright click."""
    body = formant_filter(rng.standard_normal(n), PERC_FORMANTS["rim"], sr)
    env = adsr_envelope(n, sr, 0.0005, cfg.rim_decay)
    return body * env + _plosive_front(n, sr, cfg, rng)


def _voiced_tom(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A *sung* tom -- "da-da-da" / "oooo" -- for the beatboxer's roll.

    Instead of a bare drum sine, build a harmonic-rich buzz at the tom pitch (a
    cheap glottal-ish stack, ~1/k harmonics) and run it through the chosen vowel's
    formant cascade, sweeping from a "d" mouth-shape into the vowel over the first
    ~30 ms. That opening consonant + vowel color is what makes it read as a mouth
    saying "da" rather than a tuned drum. Reuses the sung-voice cascade, so it's
    the same ESP32-cheap primitives (harmonic sum + resonator series).
    """
    t = np.arange(n, dtype=np.float64) / sr
    base = cfg.tom_hz * 2.0 ** ((ev.midi - PERC_MIDI["tom"]) / 12.0)
    # a gentle pitch settle, like a voice landing on the note (less than the drum's)
    f = 0.9 * base + 0.1 * base * np.exp(-t / 0.06)
    phase = 2.0 * math.pi * np.cumsum(f) / sr
    # harmonic stack the formants can sculpt (cap harmonics below Nyquist)
    kmax = max(1, min(12, int((sr * 0.45) / max(base, 1e-6))))
    src = np.zeros(n, dtype=np.float64)
    for k in range(1, kmax + 1):
        src += np.sin(k * phase) / k
    # "d" onset opening into the vowel over ~30 ms (the mouth of "da")
    vfreqs, bws = _formant_freqs(VOWEL_FORMANTS.get(cfg.tom_vowel, VOWEL_FORMANTS["oo"]))
    dfreqs = np.array(CONSONANTS["d"][0], dtype=np.float64)
    r = np.clip(t / 0.03, 0.0, 1.0)
    tracks = [dfreqs[i] + (vfreqs[i] - dfreqs[i]) * r for i in range(len(vfreqs))]
    voiced = formant_cascade(src, tracks, bws, sr)
    env = adsr_envelope(n, sr, 0.004, cfg.tom_decay)
    return (voiced + _plosive_front(n, sr, cfg, rng)) * env * cfg.tom_level


def _perc_tom(n: int, sr: int, cfg: VoiceConfig, rng, ev) -> np.ndarray:
    """A "dm" tom: a pitched body that drops a little; fills detune it per hit.

    With cfg.tom_vowel set, the tom is instead *voiced* into a "da"/"oooo" (see
    _voiced_tom) so the roll sounds like a beatboxer humming the fill."""
    if cfg.tom_vowel:
        return _voiced_tom(n, sr, cfg, rng, ev)
    t = np.arange(n, dtype=np.float64) / sr
    # pitch encoded as a semitone offset from PERC_MIDI["tom"] (descending fills)
    base = cfg.tom_hz * 2.0 ** ((ev.midi - PERC_MIDI["tom"]) / 12.0)
    f = 0.7 * base + 0.3 * base * np.exp(-t / 0.05)
    body = np.sin(2.0 * math.pi * np.cumsum(f) / sr)
    click = formant_filter(rng.standard_normal(n), PERC_FORMANTS["tom"], sr)
    click *= np.exp(-t / 0.006)
    env = adsr_envelope(n, sr, 0.002, cfg.tom_decay)
    # the click is a broadband attack transient; the pads mask the sustained sine
    # body but not this brief front, so leaning on it lets the roll punch through.
    return (body + 0.8 * click) * env * cfg.tom_level


_PERC_RENDER = {
    "kick": _perc_kick, "snare": _perc_snare, "hat": _perc_hat,
    "openhat": _perc_openhat, "clap": _perc_clap, "rim": _perc_rim, "tom": _perc_tom,
}

# Per-hit output gains so the sounds sit in balance (noise-through-formant comes
# out quieter than a raw sine body); tuned by ear on the testbed.
_PERC_GAIN = {
    "kick": 1.0, "snare": 3.2, "hat": 2.6, "openhat": 2.4,
    "clap": 2.8, "rim": 3.0, "tom": 1.3,
}


def render_percussion(events, const: SessionConstitution, cfg: VoiceConfig) -> np.ndarray:
    """Render the beatbox voice's NoteEvents (each tagged with a `sound`)."""
    sr = const.sample_rate
    buf = np.zeros(_total_samples(events, const), dtype=np.float64)
    for ev in events:
        n = int(ev.duration * sr)
        if n <= 0:
            continue
        sound = ev.sound or "kick"
        render = _PERC_RENDER.get(sound)
        if render is None:
            continue
        # deterministic per-hit RNG (seed from sound + onset) so the colored
        # noise is reproducible, matching the sung voices' seeding discipline
        rng = np.random.default_rng((hash(sound) & 0xFFFF) ^ int(ev.start * 1000.0))
        velocity = getattr(ev, "velocity", 1.0)
        hit = cfg.amp * velocity * _PERC_GAIN.get(sound, 1.0) * render(n, sr, cfg, rng, ev)
        start = int(ev.start * sr)
        buf[start:start + n] += hit
    # soft-limit: noise bursts have a high crest factor, so raw transient peaks
    # run past 1.0 while the body sits near ~0.1. tanh is ~linear there (loudness
    # and the kick/snare/hat balance are preserved) but folds the tips back under
    # 1.0 so solo renders don't clip and the beat doesn't hog mix normalization --
    # and the gentle saturation suits a mouth-made beat.
    return np.tanh(buf)


def render_events(events, const: SessionConstitution, cfg: VoiceConfig) -> np.ndarray:
    """Render one voice's NoteEvents to a float buffer."""
    if getattr(cfg, "percussion", False):
        return render_percussion(events, const, cfg)
    sr = const.sample_rate
    buf = np.zeros(_total_samples(events, const), dtype=np.float64)
    for ev in events:
        n = int(ev.duration * sr)
        if n <= 0:
            continue
        # per-note deterministic RNG (seed from pitch+onset) for jitter/breath
        rng = np.random.default_rng((ev.midi << 20) ^ int(ev.start * 1000.0))
        freq = midi_to_hz(ev.midi)
        env = adsr_envelope(n, sr, cfg.attack, cfg.decay)

        # pitch modulation -> instantaneous frequency -> glottal-pulse source
        semis, tremolo = _pitch_and_amp_mod(n, sr, cfg, rng)
        freq_inst = freq * np.exp2(semis / 12.0)
        # unison: sum a few slightly detuned copies of the glottal source so one
        # voice reads as a small section singing in unison (they drift in and out
        # of phase = a natural chorus). detune_voices=1 keeps the single-source
        # path byte-identical for every existing voice. Ports to C as a short loop.
        nv = max(1, int(cfg.detune_voices))
        if nv == 1:
            source = glottal_fm(freq_inst, sr, cfg.open_quotient)
        else:
            source = np.zeros(n, dtype=np.float64)
            for i in range(nv):
                # spread copies evenly across [-detune_cents, +detune_cents]
                frac = i / (nv - 1) * 2.0 - 1.0
                detune = np.exp2(cfg.detune_cents * frac / 1200.0)
                source = source + glottal_fm(freq_inst * detune, sr, cfg.open_quotient)
            source = source / nv
        # gentle brightness trim (the glottal source already rolls off correctly,
        # so this is a tone tweak, not the anti-buzz band-aid it was for the saw)
        if cfg.tilt_hz > 0.0:
            source = one_pole_lp(source, cfg.tilt_hz, sr)
        # aspiration: breath noise added to the source, so the cascade colors it too
        if cfg.breath > 0.0:
            source = source + cfg.breath * rng.standard_normal(n)

        # articulate: moving formants (soft consonant onset + optional vowel glide)
        freq_tracks, bws, artic_amp = _articulation(n, sr, cfg, rng)
        shaped = formant_cascade(source, freq_tracks, bws, sr) * artic_amp
        # sub-body: a clean low sine at the note's own (pitch-modulated) fundamental,
        # added *under* the formant-shaped voice so it stays pure/deep -- the chest
        # weight. Follows the same articulation envelope so it fades in with the note.
        if cfg.sub > 0.0:
            sub_phase = np.cumsum(freq_inst / sr)
            shaped = shaped + cfg.sub * np.sin(2.0 * math.pi * sub_phase) * artic_amp
        # per-note amplitude shimmer + coupled tremolo, scaled by the note's
        # velocity so the arrangement's energy contour is audible as swells
        shimmer = 1.0 + cfg.shimmer * rng.standard_normal()
        velocity = getattr(ev, "velocity", 1.0)
        note = cfg.amp * velocity * shimmer * shaped * env * tremolo
        start = int(ev.start * sr)
        buf[start:start + n] += note
    return buf


def _active_rms(b, thresh: float = 1e-4) -> float:
    """RMS over the samples that are actually sounding (louder than `thresh`),
    ignoring the silence between notes/hits. That gap-blind measure is what tracks
    perceived loudness: a sparse punchy beat and a sustained pad can share a peak
    but read very differently, and averaging in their silences would hide that."""
    a = np.abs(b)
    m = a > thresh
    if not np.any(m):
        return 0.0
    return float(np.sqrt(np.mean(b[m] ** 2)))


def mix(buffers, gains_db=None, target_rms: float = 0.12) -> np.ndarray:
    """Sum voices at *matched loudness*, then peak-limit to avoid clipping.

    Each track is scaled so its active RMS (see _active_rms) hits a common target,
    so every voice sits at the same perceived level regardless of its peak/crest
    character -- a punchy beat no longer swamps a sustained pad just because it has
    sharper transients. This replaces per-voice `amp` guesswork for balancing.

    `gains_db` optionally offsets individual voices in dB for taste (parallel to
    `buffers`, +3 = that voice a touch louder than matched); None = all matched.
    The final target level is arbitrary because we peak-limit at the end -- only the
    ratios between voices matter, and those come from the RMS match + gains_db.

    ESP32 note: the RMS pass is offline (needs the whole track), but the *result*
    is just one constant gain per voice -- bake those on the device; no runtime RMS.
    """
    length = max((b.shape[0] for b in buffers), default=0)
    out = np.zeros(length, dtype=np.float64)
    for i, b in enumerate(buffers):
        r = _active_rms(b)
        g = target_rms / r if r > 1e-6 else 1.0   # silent track -> leave as-is
        if gains_db is not None and i < len(gains_db) and gains_db[i] is not None:
            g *= 10.0 ** (gains_db[i] / 20.0)
        out[:b.shape[0]] += g * b
    peak = np.max(np.abs(out)) if out.size else 0.0
    if peak > 1.0:
        out /= peak
    return out
