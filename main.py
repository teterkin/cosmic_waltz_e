import bisect
import math
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile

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


PENTATONIC_SEMITONES = (0, 3, 5, 7, 10)
BASE_FREQ = 220.0


def digit_at(n, index):
    digits = ternary_digits(n)
    return digits[index] if index < len(digits) else 0


def note_index(n):
    return (digit_at(n, 1) + digit_at(n, 2)) % 5


def note_frequency(n):
    semitone = PENTATONIC_SEMITONES[note_index(n)] + 12 * (digit_at(n, 3) % 2)
    return BASE_FREQ * 2.0 ** (semitone / 12.0)


ADSR_ATTACK = 0.08
ADSR_DECAY = 0.15
ADSR_SUSTAIN = 0.6
ADSR_RELEASE = 0.25


def adsr_envelope(length):
    attack = max(1, int(length * ADSR_ATTACK))
    decay = max(1, int(length * ADSR_DECAY))
    release = max(1, int(length * ADSR_RELEASE))
    env = np.full(length, ADSR_SUSTAIN, dtype=np.float64)
    head = min(attack, length)
    env[:head] = np.linspace(0.0, 1.0, head, endpoint=False)
    decay_end = min(head + decay, length)
    if decay_end > head:
        env[head:decay_end] = np.linspace(1.0, ADSR_SUSTAIN, decay_end - head, endpoint=False)
    tail_start = max(0, length - release)
    if tail_start < length - 1:
        env[tail_start:] = np.linspace(env[tail_start], 0.0, length - tail_start)
    env[-1] = 0.0
    return env


def synth_note(freq, gain, duration, sample_rate=SAMPLE_RATE):
    length = int(round(duration * sample_rate))
    t = np.arange(length, dtype=np.float64) / sample_rate
    tone = (
        0.6 * np.sin(2.0 * np.pi * freq * t)
        + 0.25 * np.sin(4.0 * np.pi * freq * t)
        + 0.15 * np.sin(6.0 * np.pi * freq * t)
    )
    return 0.9 * gain * tone * adsr_envelope(length)


ECHO_DELAY_SEC = 0.22
ECHO_GAIN = 0.28
SECOND_ECHO_GAIN = 0.12


def build_audio(with_echo=True):
    total = int(round(DURATION_SEC * SAMPLE_RATE))
    buf = np.zeros(total, dtype=np.float64)
    for n in range(N_POINTS):
        start = int(round(n * BEAT_SEC * SAMPLE_RATE))
        digit = digit_at(n, 0)
        freq = note_frequency(n)
        note = synth_note(freq, gain_for_digit(digit), BEAT_SEC)
        end = min(start + len(note), total)
        buf[start:end] += note[: end - start]
        if digit == 0:
            bass = synth_note(freq / 2.0, 0.5, BEAT_SEC)
            buf[start:end] += bass[: end - start]
    if with_echo:
        dry = buf.copy()
        delay = int(round(ECHO_DELAY_SEC * SAMPLE_RATE))
        buf[delay:] += ECHO_GAIN * dry[:-delay]
        buf[2 * delay:] += SECOND_ECHO_GAIN * dry[: -2 * delay]
    peak = np.abs(buf).max()
    if peak > 0.99:
        buf *= 0.99 / peak
    return buf


def write_wav(path, audio):
    wavfile.write(path, SAMPLE_RATE, np.int16(np.round(audio * 32767)))


def onset_frame(n):
    return int(round(n * BEAT_SEC * FPS))


def rotation(frame):
    return 2.0 * math.pi * frame / (ROTATION_PERIOD_SEC * FPS)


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
    return width * 0.5 + x * width * 0.5, height * 0.5 - y * height * 0.5


def pulse_strength(age_sec):
    return math.exp(-max(0.0, age_sec) / PULSE_TAU_SEC)


def point_pixel_radius(age_sec, supersample=SUPERSAMPLE):
    strength = pulse_strength(age_sec)
    return (BASE_POINT_PX + (PULSE_POINT_PX - BASE_POINT_PX) * strength) * supersample


def point_alpha(age_sec):
    return int(round(255 * (0.75 + 0.25 * pulse_strength(age_sec))))


GLOW_ALPHA = 45
GLOW_RADIUS_FACTOR = 3.0
GLOW_DOWNSCALE = 4


def render_frame(frame, view, spin, count, width=WIDTH, height=HEIGHT, supersample=SUPERSAMPLE):
    size = (width * supersample, height * supersample)
    base = Image.new("RGB", size, BACKGROUND)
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
    image = Image.alpha_composite(base.convert("RGBA"), glow.resize(size, Image.Resampling.BILINEAR))
    image = Image.alpha_composite(image, core)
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


def video_command(output, audio):
    return [
        ensure_ffmpeg(),
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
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


def generate(output=OUTPUT_FILE, audio_path=AUDIO_FILE, total_frames=TOTAL_FRAMES):
    started = time.perf_counter()
    audio = build_audio()
    write_wav(audio_path, audio)
    views = camera_view_series(total_frames)
    process = subprocess.Popen(video_command(output, audio_path), stdin=subprocess.PIPE)
    try:
        for frame in range(total_frames):
            image = render_frame(frame, views[frame], rotation(frame), appeared_count(frame))
            image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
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


def main():
    output = generate()
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
