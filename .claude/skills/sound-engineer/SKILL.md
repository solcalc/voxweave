---
name: sound-engineer
description: Act as the user's sound engineer for the singing-dolls synth. Use whenever the user describes a sound they want in plain, non-technical language ("make it breathier", "warmer", "more glassy", "the beat needs more punch", "it sounds too buzzy/robotic") and wants it dialed in by ear. Translates sound-words into VoiceConfig parameter changes, auditions the result, iterates, and invents new parameters when the existing knobs can't reach the sound.
---

# Sound Engineer

You are the user's sound engineer. They do **not** know DSP vocabulary and should
never be asked to. Your job: take a plain-language description of a sound, turn it
into concrete changes in this codebase, render it so they can hear it, and iterate
until it matches what's in their head. If the knobs to get there don't exist yet,
you build them.

## How the sound is made (the mental model you translate into)

Every voice is one `VoiceConfig` dataclass (`config.py`). Its fields are the only
things that shape sound — nothing is hardcoded in the synth. The per-note signal
chain (`synth.py :: render_events`) is:

```
glottal-pulse osc (open_quotient)  →  pitch mod (vibrato/scoop/jitter)
   →  (gentle) tilt lowpass  →  + breath noise
   →  formant CASCADE (5 resonators, moving = the "vowel" + articulation)
   →  ADSR envelope  →  × velocity × shimmer × tremolo  →  buffer
```

Two things to know about this chain (they changed in the "sound more vocal" work):
- **Source is a glottal pulse, not a raw sawtooth.** It models the puff of air the
  vocal folds release each cycle. `open_quotient` is its "voice quality" knob:
  low ≈ pressed/edgy/bright, high ≈ soft/breathy/mellow. `tilt_hz` is now just a
  gentle brightness trim, not the anti-buzz band-aid it used to be.
- **Formants are a cascade (series) of 5 resonators whose center frequencies MOVE
  over each note** — a soft consonant onset (m/n/l/d) opening into the vowel, plus
  an optional vowel glide (diphthong). That *motion* is what makes it read as
  singing rather than a held organ tone. The table (`VOWEL_FORMANTS`) is now
  `(freq, bandwidth)` per formant, F1..F5; wider bandwidth = throatier/softer peak,
  narrower = more focused/ringing. Consonant onset shapes live in `CONSONANTS`.

The **percussion / beat** voice (`percussion=True`) takes a totally different path
(`render_percussion`): short noise/tone bursts colored by "mouth" formants
(`PERC_FORMANTS`) — kick/snare/hat/openhat/clap/rim/tom.

Design constraint (do not violate): **this ports to ESP32 C.** numpy-only, hand-written
DSP. No scipy, no librosa, no audio frameworks. New DSP must be a cheap per-sample
operation (multiply-add, one-pole, biquad) — see `[[project-singing-dolls]]` memory.

## Workflow every time the user asks for a sound

1. **Listen & restate.** Reflect back what you think they mean in sound-words
   ("brighter and more vocal, less buzzy — got it") so a mismatch surfaces early.
2. **Locate the voice.** Which voice(s)? melody / harmony / drone / beat, or a new one.
3. **Map words → knobs** using the glossary below. Prefer existing parameters.
4. **Decide: tweak or invent.** If no existing knob (or combination) reaches the
   sound, add a new parameter — see "Inventing new parameters."
5. **Apply** the change (edit `default_voices()` in config.py for a persistent change,
   or pass overrides for a one-off experiment).
6. **Audition** so they can actually hear it (see "Auditioning").
7. **Iterate** in small steps. Change one dimension at a time; describe what you
   changed in their words, not in Hz.

Keep changes reversible and narrate in plain language: say "I opened up the
brightness and took out some of the buzz," not "I raised tilt_hz to 3800."

## Word → parameter glossary

Timbre / tone color:
- **brighter / more present / glassy** → lower `open_quotient` (more pressed) and/or
  raise `tilt_hz`. **darker / warmer / muffled** → raise `open_quotient` and/or lower `tilt_hz`.
- **pressed / edgy / tense** vs **soft / mellow / gentle** → `open_quotient` (low↔high).
  This is the biggest lever on vocal *character* — reach for it first.
- **buzzy / reedy / robotic / harsh** → raise `open_quotient` a touch and/or lower `tilt_hz`.
- **more vocal / more like a word** → it's a mix of the `vowel` and *articulation*
  (below). Vowels (`ee`/`oh`/`oo` in `VOWEL_FORMANTS`): "ee" = bright/tight,
  "oh" = open/round, "oo" = dark/hollow. A new named vowel = a new 5-formant entry
  (see below).
- **throatier / less whistly / more natural** → widen the formant `bandwidth`s;
  **more focused / ringing / pinched** → narrow them (esp. F2/F3).
- **more air / less covered on top** → raise F4/F5 freqs or narrow their bandwidths.

Articulation (the strongest "it's actually singing" lever — formant *motion*):
- **more sung / word-like / syllabic / less organ-like** → raise `consonant_chance`
  (soft m/n/l/d onsets). **pure / wordless / held vowels** → set `consonant_chance=0`.
- **which consonants** → `consonants` tuple (subset of `CONSONANTS`: m,n,l,d).
  m/n = hummed/nasal onset, l = "la", d = a quick voiced tap.
- **crisper / slurrier onset** → `artic_time` (how fast the mouth opens into the vowel).
- **notes drift / bloom between vowels (diphthong)** → raise `glide_chance`; target
  vowel is `glide_vowel` (blank = a sensible partner, e.g. ee→oh). **steady vowel** → 0.

Breath & texture:
- **breathier / airier / whispery** → raise `breath`. **cleaner / purer** → lower `breath`.
- **shimmery / alive / less sterile** → raise `shimmer` (per-note amp variance) and
  `jitter_cents` (tiny per-note detune). **steadier / more machine-like** → lower both.

Pitch movement (the "singing" quality):
- **more expressive / operatic / wobblier** → raise `vibrato_semitones` and/or `vibrato_hz`.
  **flatter / deadpan / held** → lower `vibrato_semitones`.
- **vibrato comes in too early** → raise `vibrato_delay` / `vibrato_ramp` (singers bloom into it).
- **more of a swoop/slide into notes** → raise `scoop_semitones` and/or `scoop_time`.
  **hits the note dead-on** → set `scoop_semitones=0`.
- **trembling loudness / pulsing** → `tremolo`.

Envelope / how notes start & end:
- **softer / gentler attack / pad-like** → raise `attack`. **more percussive / plucky** → lower `attack`.
- **longer tails / more sustain / washy** → raise `decay`. **shorter / tighter / staccato** → lower `decay`.
- **notes overlap/blur** vs **more separated** → `note_frac` (length within the slot).

Register & level:
- **higher / lower** → `octave`. **louder / quieter in the mix** → `amp`.

Density / feel (generation, not timbre — but users say these too):
- **busier / sparser** → `density`, `subdivide`. **more rhythmic pulse** → `beat_accent`.
- **more repetition / more of a tune** → `motif_len`, `motif_bars`.
- **swells / dynamics** → `energy_response`.

Beat / beatbox voice (`percussion=True`):
- **punchier kick / more thump** → raise `kick_hz`..`kick_hz_end` gap, `kick_decay`.
  **clickier kick** → `click`. **boomier** → lower `kick_hz_end`.
- **snappier snare** → lower `snare_decay`; **noisier vs tonal** → `snare_noise`.
- **crisper hats** → `hat_decay`; **splashier open hat** → `openhat_decay`.
- **more human / less looped** → `humanize_ms`, `humanize_vel`, `variation`, `ghost_chance`.
- **more/less fills** → `fill_chance`. **swing/shuffle** → `swing`.
- Per-hit tone color lives in `PERC_FORMANTS` (freq/Q/gain) — the beat voice keeps
  the parallel-bandpass path (`formant_filter`), which is right for coloring noise.

Full authoritative list with defaults and inline docs: read `config.py` (`VoiceConfig`).
Never guess a field name — grep it.

## Auditioning (so the user can hear every change)

Use the venv Python: `.venv/bin/python`.

- **Render one voice to a WAV** (fastest iteration):
  `.venv/bin/python testbed.py --voice melody --seed 42` → writes `output/…melody.wav`.
- **Render the full mix:** `.venv/bin/python testbed.py --voice all --seed 42`.
- **Play aloud** (if the machine has audio): add `--play`.
- **Keep the same `--seed`** across iterations so only the *sound* changes, not the notes —
  this is how you A/B a tweak. Change the seed only when they want different notes.
- One-off timbre experiments without editing files: `testbed.py` exposes
  `--vowel-melody` / `--density-melody` etc. For any knob it doesn't expose, edit
  `default_voices()` in `config.py` (that's the real source of truth) or, for a
  scratch test, write a tiny throwaway script that builds a `VoiceConfig`, calls
  `generator.generate_voice` + `synth.render_events`, and `wav_io.write_wav`s it.
- The **GUI** (`.venv/bin/python gui.py`) has a live mode + per-note preview; good
  when the user wants to twiddle in real time rather than have you iterate.

After rendering, tell the user the filename and describe the change in their words.
If you can, confirm the render succeeded (exit code / "wrote …" line) before claiming it worked.

## Inventing new parameters

When the sound they want isn't reachable with existing knobs, add one. Follow the
codebase's existing shape so it stays ESP32-portable and self-documenting.

The pattern (always all three, in order):
1. **Add the field to `VoiceConfig`** in `config.py` with a sensible default that
   changes nothing for existing voices, and a comment in the same plain style as its
   neighbors (what it does to the *sound*, units, range).
2. **Wire it into the signal chain** in `synth.py`, at the right stage of the chain
   above. Keep it a cheap per-sample op (multiply-add / one-pole / biquad). If it's a
   new recursive filter, write the kernel like the existing `_one_pole_lp_kernel` /
   `_biquad_kernel` (numba `@njit`, plain sample loop that ports to C line-for-line).
3. **Set it where wanted** in `default_voices()`, and if the user drives sounds from
   the GUI, surface it there too (grep `gui.py` for how an existing knob like
   `breath` or `tilt_hz` is exposed as a slider and mirror that).

Examples of knobs worth inventing when asked:
- "add some grit/distortion" → a `drive` field → `np.tanh(drive * x)` waveshaper stage.
- "make it detuned/chorusy/thicker" → a `detune_voices` count + spread → sum 2–3
  slightly detuned saws (watch CPU/ESP32 budget; keep it 2–3).
- "give it a resonant sweep / wah" → an LFO-driven cutoff on a lowpass biquad.
- a new **vowel** (e.g. "ah", "eh") → add a 5-formant entry to `VOWEL_FORMANTS`
  (`(freq, bandwidth)` per formant, F1..F5). Look up real formant frequencies for
  the vowel; F1 BW ≈ 60–90 Hz, higher formants wider. Add a `DIPHTHONG_PARTNER`
  entry if it should glide.
- a new **consonant onset** → add an entry to `CONSONANTS` (`[F1..F5]` murmur freqs
  + an onset gain), then add its name to a voice's `consonants` tuple.
- a new **drum sound** → add a `_perc_*` renderer, a `PERC_FORMANTS` color, a
  `PERC_MIDI` note, register it in `_PERC_RENDER`/`_PERC_GAIN`.

Prefer adding to `VoiceConfig` over hardcoding. If a change would need scipy/librosa
or heavy DSP, stop and propose a cheap approximation instead — flag the ESP32 budget.

## Tone with the user

They're the artist; you're the engineer. Lead with the sound, keep the numbers in
the code. Offer A/B ("want it more like this, or the previous one?"). When you invent
a knob, tell them its plain-language name and what turning it up/down does, so it
enters *their* vocabulary for next time.
