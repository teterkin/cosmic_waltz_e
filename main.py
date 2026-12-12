import argparse
import bisect
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from scipy.io import wavfile
from scipy.signal import fftconvolve, lfilter

N_POINTS = 243
BPM = 162.0
FPS = 30
WIDTH = 1080
HEIGHT = 1080
SUPERSAMPLE = 2
MIN_VIEW = 8.0
AUDIO_TAIL_SEC = 3.0
SAMPLE_RATE = 44100
OUTPUT_FILE = "cosmic_waltz_e.mp4"
HD_WIDTH = 1920
HD_HEIGHT = 1080
HD_OUTPUT_FILE = "cosmic_waltz_e_hd.mp4"
AUDIO_FILE = "temp_audio.wav"
ROTATION_PERIOD_SEC = 30.0
CAMERA_MARGIN = 1.15
CAMERA_FLOOR_MARGIN = 1.10
CAMERA_SMOOTHING = 0.05
PULSE_TAU_SEC = 0.22
BASE_POINT_PX = 2.2
PULSE_POINT_PX = 11.0

BEAT_SEC = 60.0 / BPM
DURATION_SEC = N_POINTS * BEAT_SEC + AUDIO_TAIL_SEC
TOTAL_FRAMES = int(round(DURATION_SEC * FPS))

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
BASE_RADIUS = math.e

COLORS = {
    0: (0x00, 0xF0, 0xFF),
    1: (0xFF, 0x00, 0x7F),
    2: (0xFF, 0xD7, 0x00),
}
BACKGROUND = (0x07, 0x0B, 0x14)


def ternary_digits(n):
    if n == 0:
        return [0]
    digits = []
    while n:
        digits.append(n % 3)
        n //= 3
    return digits


def radius(n):
    return sum(d * BASE_RADIUS**k for k, d in enumerate(ternary_digits(n)))


def max_radius(limit):
    return max(radius(n) for n in range(limit))


def angle(n):
    return (n * GOLDEN_ANGLE) % (2.0 * math.pi)


def color_for_digit(digit):
    return COLORS[digit]


def gain_for_digit(digit):
    return 1.0 if digit == 0 else 0.55


CHORDS = {
    "I": (2, 6, 9),
    "V7": (9, 1, 4, 7),
    "IV": (7, 11, 2),
}
PROGRESSION = ("I", "V7", "V7", "I", "IV", "I", "V7", "I")
CHORD_OCTAVE = 4


def chord_for_bar(bar):
    return CHORDS[PROGRESSION[bar % len(PROGRESSION)]]


def midi_to_freq(pitch_class, octave):
    return 440.0 * 2.0 ** (((octave + 1) * 12 + pitch_class - 69) / 12.0)


def bar_chord(bar):
    return tuple(sorted(midi_to_freq(pc, CHORD_OCTAVE) for pc in chord_for_bar(bar)[:3]))


def digit_at(n, index):
    digits = ternary_digits(n)
    return digits[index] if index < len(digits) else 0


ADSR_ATTACK = 0.08
ADSR_DECAY = 0.15
ADSR_SUSTAIN = 0.6
ADSR_RELEASE = 0.25


HARMONICS = (1.0, 0.5, 0.3, 0.2)
CHORD_DURATION_SEC = 0.18
MELODY_VIBRATO_HZ = 5.0
MELODY_VIBRATO_DEPTH = 0.02
BASS_CUTOFF_HZ = 250.0


def adsr_envelope(
    length,
    attack=ADSR_ATTACK,
    decay=ADSR_DECAY,
    sustain=ADSR_SUSTAIN,
    release=ADSR_RELEASE,
):
    attack_len = max(1, int(length * attack))
    decay_len = max(1, int(length * decay))
    release_len = max(1, int(length * release))
    env = np.full(length, sustain, dtype=np.float64)
    head = min(attack_len, length)
    env[:head] = np.linspace(0.0, 1.0, head, endpoint=False)
    decay_end = min(head + decay_len, length)
    if decay_end > head:
        env[head:decay_end] = np.linspace(1.0, sustain, decay_end - head, endpoint=False)
    tail_start = max(0, length - release_len)
    if tail_start < length - 1:
        env[tail_start:] = np.linspace(env[tail_start], 0.0, length - tail_start)
    env[-1] = 0.0
    return env


def synth_voice(
    freq,
    gain,
    duration,
    attack=ADSR_ATTACK,
    decay=ADSR_DECAY,
    sustain=ADSR_SUSTAIN,
    release=ADSR_RELEASE,
    vibrato_hz=0.0,
    vibrato_depth=0.0,
    harmonics=HARMONICS,
    sample_rate=SAMPLE_RATE,
):
    length = int(round(duration * sample_rate))
    t = np.arange(length, dtype=np.float64) / sample_rate
    phase = 2.0 * np.pi * freq * t
    if vibrato_depth:
        phase += vibrato_depth * np.sin(2.0 * np.pi * vibrato_hz * t)
    tone = sum(weight * np.sin((index + 1) * phase) for index, weight in enumerate(harmonics))
    total_weight = sum(harmonics)
    env = adsr_envelope(length, attack, decay, sustain, release)
    return gain * tone / total_weight * env


def bass_voice(freq, gain, duration):
    return lowpass(synth_voice(freq, gain, duration, attack=0.05, decay=0.25, sustain=0.45, release=0.35), BASS_CUTOFF_HZ)


def chord_voice(freq, gain, duration=CHORD_DURATION_SEC):
    return synth_voice(
        freq,
        gain,
        duration,
        attack=0.004,
        decay=0.06,
        sustain=0.2,
        release=0.12,
        harmonics=(1.0, 0.35, 0.1, 0.05),
    )


def melody_voice(freq, gain, duration, vibrato_hz=MELODY_VIBRATO_HZ, vibrato_depth=MELODY_VIBRATO_DEPTH):
    return synth_voice(
        freq,
        gain,
        duration,
        attack=0.06,
        decay=0.1,
        sustain=0.7,
        release=0.25,
        vibrato_hz=vibrato_hz,
        vibrato_depth=vibrato_depth,
        harmonics=(1.0, 0.4, 0.2, 0.1),
    )


HALL_IR_SEC = 2.4
HALL_WET = 0.25
HALL_SEED = 7
BASS_GAIN = 0.9
CHORD_GAIN = 0.3
MELODY_GAIN = 0.5
ARPEGGIO_GAIN = 0.45
BASS_PAN = 0.0
MELODY_PAN = 0.15
CHORD_PANS = (-0.25, 0.0, 0.25)
BAR_SEC = 3.0 * BEAT_SEC


def bass_note(n):
    return midi_to_freq(chord_for_bar(n // 3)[0], 2)


def add_panned(buf, signal, start, pan):
    left, right = pan_gains(pan)
    end = min(start + len(signal), len(buf))
    if end <= start:
        return
    chunk = signal[: end - start]
    buf[start:end, 0] += chunk * left
    buf[start:end, 1] += chunk * right


def hall_impulse(seconds=HALL_IR_SEC, seed=HALL_SEED, sample_rate=SAMPLE_RATE):
    length = int(round(seconds * sample_rate))
    rng = np.random.default_rng(seed)
    decay = np.exp(-np.arange(length) / (0.35 * sample_rate))
    noise = rng.standard_normal((length, 2))
    impulse = noise * decay[:, None]
    impulse[0] = 1.0
    return impulse / np.abs(impulse).max()


def apply_hall(audio, wet=HALL_WET):
    impulse = hall_impulse()
    wet_channels = [
        fftconvolve(audio[:, channel], impulse[:, channel])[: len(audio)]
        for channel in range(2)
    ]
    return (1.0 - wet) * audio + wet * np.stack(wet_channels, axis=1)


def build_audio(with_reverb=True):
    total = int(round(DURATION_SEC * SAMPLE_RATE))
    buf = np.zeros((total, 2), dtype=np.float64)
    for n in range(N_POINTS):
        start = int(round(event_time(n) * SAMPLE_RATE))
        digit = digit_at(n, 0)
        gain = gain_for_digit(digit)
        add_panned(buf, melody_voice(melody_note(n), MELODY_GAIN * gain, BEAT_SEC), start, MELODY_PAN)
        if digit == 0:
            add_panned(buf, bass_voice(bass_note(n), BASS_GAIN * gain, BEAT_SEC), start, BASS_PAN)
        else:
            for index, freq in enumerate(bar_chord(n // 3)):
                add_panned(buf, chord_voice(freq, CHORD_GAIN * gain), start, CHORD_PANS[index])
        if is_climax(n):
            step = int(round(BAR_SEC / ARPEGGIO_NOTES * SAMPLE_RATE))
            for index, freq in enumerate(arpeggio_notes(n)):
                add_panned(buf, chord_voice(freq, ARPEGGIO_GAIN), start + index * step, -0.2 + 0.04 * index)
    if with_reverb:
        buf = apply_hall(buf)
    peak = np.abs(buf).max()
    if peak > 0.99:
        buf *= 0.99 / peak
    return buf


def write_wav(path, audio):
    wavfile.write(path, SAMPLE_RATE, np.int16(np.round(audio * 32767)))


RUBATO_EARLY = 0.13


def event_time(n):
    shift = RUBATO_EARLY * BEAT_SEC if digit_at(n, 0) == 1 else 0.0
    return n * BEAT_SEC - shift


def onset_frame(n):
    return int(round(event_time(n) * FPS))


def rotation(frame):
    return -2.0 * math.pi * frame / (ROTATION_PERIOD_SEC * FPS)


def camera_view_series(n_frames=TOTAL_FRAMES):
    view = MIN_VIEW
    running = 0.0
    next_point = 0
    series = []
    for frame in range(n_frames):
        while next_point < N_POINTS and onset_frame(next_point) <= frame:
            running = max(running, radius(next_point))
            next_point += 1
        target = max(MIN_VIEW, running * CAMERA_MARGIN)
        smoothed = view + (target - view) * CAMERA_SMOOTHING
        view = max(view, smoothed, running * CAMERA_FLOOR_MARGIN)
        series.append(view)
    return series


def project_point(n, view, spin):
    theta = angle(n) + spin
    r = radius(n)
    return r * math.cos(theta) / view, r * math.sin(theta) / view


def to_screen(x, y, width=WIDTH, height=HEIGHT):
    span = min(width, height)
    return width * 0.5 + x * span * 0.5, height * 0.5 - y * span * 0.5


def pulse_strength(age_sec):
    return math.exp(-max(0.0, age_sec) / PULSE_TAU_SEC)


def point_pixel_radius(age_sec, supersample=SUPERSAMPLE):
    strength = pulse_strength(age_sec)
    return (BASE_POINT_PX + (PULSE_POINT_PX - BASE_POINT_PX) * strength) * supersample


def point_alpha(age_sec):
    return int(round(255 * (0.75 + 0.25 * pulse_strength(age_sec))))


SPARK_COUNT = 48
SPARK_SEED_BASE = 1000
SPARK_SPEED_MIN = 0.55
SPARK_SPEED_MAX = 1.0
SPARK_SIZE_MIN_PX = 2.0
SPARK_SIZE_MAX_PX = 5.0
SPARK_COLORS = ((0xFF, 0xD7, 0x00), (0x00, 0xF0, 0xFF))

GLOW_ALPHA = 45
GLOW_RADIUS_FACTOR = 3.0
GLOW_DOWNSCALE = 4


TITLE_COLOR = (242, 247, 255)
SHADOW_COLOR = (0, 0, 0)
SHADOW_ALPHA = 110
TITLE_TOP_FRACTION = 0.72
HUD_COLOR = (159, 180, 200)
HUD_ALPHA = 140
HUD_MARGIN = 40
HUD_SUBSCRIPT_SIZE = 24


FOOTER_COLOR = (0x9F, 0xB4, 0xC8)
FOOTER_GAP_PX = 40


def draw_centered(draw, text, font, top, width, alpha, color=TITLE_COLOR):
    text_width = font.getlength(text)
    x = (width - text_width) / 2.0
    draw.text((x + 3, top + 3), text, font=font, fill=SHADOW_COLOR + (int(SHADOW_ALPHA * alpha),))
    draw.text((x, top), text, font=font, fill=color + (int(255 * alpha),))


def draw_titles(image, frame):
    time_sec = frame / FPS
    card = active_card(time_sec)
    alpha = card_alpha(time_sec)
    if card is None or alpha <= 0.0:
        return image
    draw = ImageDraw.Draw(image)
    width, height = image.size
    top = height * TITLE_TOP_FRACTION
    if card[2]:
        font = load_font(card[4])
        draw_centered(draw, card[2], font, top, width, alpha)
        top += card[4] * 1.35
    if card[3]:
        font = load_font(card[5])
        for line in wrap_text(card[3], font, TITLE_TEXT_WIDTH):
            draw_centered(draw, line, font, top, width, alpha)
            top += card[5] * 1.45
    if card[6]:
        top += FOOTER_GAP_PX
        draw_centered(draw, card[6], load_font(card[7]), top, width, alpha, FOOTER_COLOR)
    return image


def draw_hud(image, frame):
    time_sec = frame / FPS
    if not hud_visible(time_sec):
        return image
    prefix, digits, subscript, tail = hud_parts(hud_point(frame))
    draw = ImageDraw.Draw(image)
    font = load_font(36)
    sub_font = load_font(HUD_SUBSCRIPT_SIZE)
    width, height = image.size
    x = HUD_MARGIN
    baseline = height - HUD_MARGIN - 36
    for text, active_font, offset in (
        (prefix, font, 0),
        (digits, font, 0),
        (subscript, sub_font, 14),
        (tail, font, 0),
    ):
        draw.text((x + 2, baseline + offset + 2), text, font=active_font, fill=SHADOW_COLOR + (SHADOW_ALPHA,))
        draw.text((x, baseline + offset), text, font=active_font, fill=HUD_COLOR + (HUD_ALPHA,))
        x += active_font.getlength(text)
    return image


def render_frame(
    frame,
    view,
    spin,
    count,
    width=WIDTH,
    height=HEIGHT,
    supersample=SUPERSAMPLE,
    with_sparks=True,
    with_titles=True,
):
    size = (width * supersample, height * supersample)
    base = Image.new("RGB", size, BACKGROUND)
    sparks = Image.new("RGBA", size, (0, 0, 0, 0))
    sparks_draw = ImageDraw.Draw(sparks)
    if with_sparks:
        for x, y, size_px, color, alpha in reversed(sparks_at(frame)):
            spark_x, spark_y = to_screen(x, y, size[0], size[1])
            spark_radius = size_px * supersample
            sparks_draw.ellipse(
                [spark_x - spark_radius, spark_y - spark_radius, spark_x + spark_radius, spark_y + spark_radius],
                fill=color + (alpha,),
            )
    glow_size = (max(1, size[0] // GLOW_DOWNSCALE), max(1, size[1] // GLOW_DOWNSCALE))
    glow = Image.new("RGBA", glow_size, (0, 0, 0, 0))
    core = Image.new("RGBA", size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    core_draw = ImageDraw.Draw(core)
    for n in range(count):
        x, y = project_point(n, view, spin)
        sx, sy = to_screen(x, y, size[0], size[1])
        age = max(0.0, (frame - onset_frame(n)) / FPS)
        radius = point_pixel_radius(age, supersample)
        color = color_for_digit(digit_at(n, 0))
        glow_x = sx / GLOW_DOWNSCALE
        glow_y = sy / GLOW_DOWNSCALE
        glow_radius = radius / GLOW_DOWNSCALE * GLOW_RADIUS_FACTOR
        glow_draw.ellipse(
            [glow_x - glow_radius, glow_y - glow_radius, glow_x + glow_radius, glow_y + glow_radius],
            fill=color + (GLOW_ALPHA,),
        )
        core_draw.ellipse(
            [sx - radius, sy - radius, sx + radius, sy + radius],
            fill=color + (point_alpha(age),),
        )
    image = Image.alpha_composite(base.convert("RGBA"), sparks)
    image = Image.alpha_composite(image, glow.resize(size, Image.Resampling.BILINEAR))
    image = Image.alpha_composite(image, core)
    if with_titles:
        image = draw_titles(image, frame)
        image = draw_hud(image, frame)
    fade = fade_to_black(frame / FPS)
    if fade < 1.0:
        image = ImageEnhance.Brightness(image).enhance(max(0.0, fade))
    return image.convert("RGB")


ONSET_FRAMES = tuple(onset_frame(n) for n in range(N_POINTS))


def appeared_count(frame):
    return bisect.bisect_right(ONSET_FRAMES, frame)


def ensure_ffmpeg():
    path = shutil.which("ffmpeg")
    if path is None:
        raise SystemExit("ffmpeg not found in PATH: install ffmpeg or add it to PATH")
    return path


VIDEO_CRF = 18
AUDIO_BITRATE = "192k"


def video_command(output, audio, width=WIDTH, height=HEIGHT):
    return [
        ensure_ffmpeg(),
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(FPS),
        "-i", "-",
        "-i", audio,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(VIDEO_CRF),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", AUDIO_BITRATE,
        "-shortest",
        output,
    ]


PROGRESS_WIDTH = 30
PROGRESS_EVERY = 100


def progress_line(done, total, elapsed):
    filled = int(PROGRESS_WIDTH * done / total)
    bar = "#" * filled + "-" * (PROGRESS_WIDTH - filled)
    return f"[{bar}] {done}/{total} ({done / total * 100:5.1f}%) {elapsed:6.1f}s"


def generate(output=OUTPUT_FILE, audio_path=AUDIO_FILE, total_frames=TOTAL_FRAMES, width=WIDTH, height=HEIGHT):
    started = time.perf_counter()
    audio = build_audio()
    write_wav(audio_path, audio)
    views = camera_view_series(total_frames)
    process = subprocess.Popen(video_command(output, audio_path, width, height), stdin=subprocess.PIPE)
    try:
        for frame in range(total_frames):
            image = render_frame(frame, views[frame], rotation(frame), appeared_count(frame), width=width, height=height)
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            process.stdin.write(image.tobytes())
            if frame % PROGRESS_EVERY == 0 or frame == total_frames - 1:
                print(progress_line(frame + 1, total_frames, time.perf_counter() - started), flush=True)
        process.stdin.close()
    except BrokenPipeError:
        pass
    code = process.wait()
    if code != 0:
        raise SystemExit(f"ffmpeg exited with code {code}")
    return output


def main(argv=None):
    args = parse_args(argv)
    width, height, output = output_config(args.hd)
    generate(output=output, width=width, height=height)
    print(f"wrote {output}")




MELODY_OCTAVE = 5


CLIMAX_POINTS = (9, 27, 81, 162)
ARPEGGIO_NOTES = 10


def is_climax(n):
    return n in CLIMAX_POINTS


def octave_shift(n):
    return 1 if n > 0 and n % 9 == 0 else 0


def melody_octave(n):
    return MELODY_OCTAVE + octave_shift(n)


def arpeggio_notes(n):
    chord = sorted(chord_for_bar(n // 3))
    notes = []
    octave = CHORD_OCTAVE
    while len(notes) < ARPEGGIO_NOTES:
        for pitch_class in chord:
            notes.append(midi_to_freq(pitch_class, octave))
            if len(notes) == ARPEGGIO_NOTES:
                break
        octave += 1
    return tuple(notes)


def melody_note(n):
    chord = chord_for_bar(n // 3)
    index = (digit_at(n, 1) + digit_at(n, 2) + digit_at(n, 3)) % len(chord)
    return midi_to_freq(chord[index], melody_octave(n))


def pan_gains(pan):
    angle = (pan + 1.0) * math.pi / 4.0
    return math.cos(angle), math.sin(angle)


def lowpass(signal, cutoff, sample_rate=SAMPLE_RATE):
    coefficient = 1.0 - math.exp(-2.0 * math.pi * cutoff / sample_rate)
    return lfilter([coefficient], [1.0, coefficient - 1.0], signal)


def spark_color(index):
    return SPARK_COLORS[index % len(SPARK_COLORS)]


def spark_particles(n):
    rng = np.random.default_rng(SPARK_SEED_BASE + n)
    angles = rng.uniform(0.0, 2.0 * math.pi, SPARK_COUNT)
    speeds = rng.uniform(SPARK_SPEED_MIN, SPARK_SPEED_MAX, SPARK_COUNT)
    sizes = rng.uniform(SPARK_SIZE_MIN_PX, SPARK_SIZE_MAX_PX, SPARK_COUNT)
    return np.stack((angles, speeds, sizes), axis=1)


def spark_position(angle, speed, progress):
    radius = speed * (1.0 - (1.0 - progress) ** 2)
    return radius * math.cos(angle), radius * math.sin(angle)


def spark_alpha(progress):
    return int(round(255.0 * (1.0 - progress)))


SPARK_LIFE_FRAMES = int(round(3.0 * BEAT_SEC * FPS))


def sparks_at(frame):
    sparks = []
    for n in CLIMAX_POINTS:
        start = onset_frame(n)
        if frame < start or frame >= start + SPARK_LIFE_FRAMES:
            continue
        progress = (frame - start) / (SPARK_LIFE_FRAMES - 1)
        for index, (angle, speed, size) in enumerate(spark_particles(n)):
            x, y = spark_position(angle, speed, progress)
            sparks.append((x, y, size, spark_color(index), spark_alpha(progress)))
    return sparks


TITLE_CARDS = (
    (0.0, 7.0, "КОСМИЧЕСКИЙ ВАЛЬС ЧИСЛА e", "Математика непрерывного роста в ритме 3/4", 96, 38, None, 26),
    (
        12.0,
        26.0,
        None,
        "Число e ≈ 2.718 управляет всем, что растёт или остывает непрерывно. "
        "Запись чисел по основанию e требует трёх цифр (0, 1, 2) и рождает фрактал "
        "в ритме раз-два-три.",
        96,
        36,
        None,
        26,
    ),
    (
        34.0,
        50.0,
        None,
        "Каждая звезда — это нота из самой формулы: младший разряд ведёт шаг вальса, "
        "старшие — мелодию, а переходы разрядов вызывают переливы арфы.",
        96,
        36,
        None,
        26,
    ),
    (
        86.0,
        93.0,
        "243 числа (3⁵) • 81 такт • D major",
        None,
        48,
        36,
        "github.com/teterkin/cosmic_waltz_e",
        26,
    ),
)


def active_card(time_sec):
    for card in TITLE_CARDS:
        if card[0] <= time_sec < card[1]:
            return card
    return None


TITLE_FADE_SEC = 0.8
FADE_BLACK_START_SEC = 90.5
FADE_BLACK_END_SEC = DURATION_SEC - 1.0 / FPS


def card_alpha(time_sec):
    card = active_card(time_sec)
    if card is None:
        return 0.0
    fade = min((time_sec - card[0]) / TITLE_FADE_SEC, (card[1] - time_sec) / TITLE_FADE_SEC)
    return max(0.0, min(1.0, fade))


def fade_to_black(time_sec):
    if time_sec <= FADE_BLACK_START_SEC:
        return 1.0
    if time_sec >= FADE_BLACK_END_SEC:
        return 0.0
    return (FADE_BLACK_END_SEC - time_sec) / (FADE_BLACK_END_SEC - FADE_BLACK_START_SEC)


HUD_START_SEC = 7.0
HUD_END_SEC = FADE_BLACK_START_SEC


def hud_parts(n):
    digits = "".join(str(digit) for digit in reversed(ternary_digits(n)))
    return f"n = {n} | ", digits, "e", f" ≈ {radius(n):.2f}"


def hud_visible(time_sec):
    return HUD_START_SEC <= time_sec < HUD_END_SEC


def hud_point(frame):
    return max(0, appeared_count(frame) - 1)


FONT_CANDIDATES = (
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)
FONT_CACHE = {}
TITLE_TEXT_WIDTH = 1740


def resolve_font():
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    raise SystemExit("no Cyrillic-capable system font found in " + ", ".join(FONT_CANDIDATES))


def load_font(size):
    if size not in FONT_CACHE:
        FONT_CACHE[size] = ImageFont.truetype(resolve_font(), size)
    return FONT_CACHE[size]


def wrap_text(text, font, max_width):
    lines = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and font.getlength(candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Cosmic waltz of the number e")
    parser.add_argument("--hd", action="store_true", help="render 1920x1080 instead of 1080x1080")
    return parser.parse_args(argv)


def output_config(hd):
    if hd:
        return HD_WIDTH, HD_HEIGHT, HD_OUTPUT_FILE
    return WIDTH, HEIGHT, OUTPUT_FILE


if __name__ == "__main__":
    main()
