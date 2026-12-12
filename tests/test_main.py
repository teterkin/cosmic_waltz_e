import math
import os

import numpy as np
import pytest

import main


def test_ternary_digits_encode_number():
    for n in range(main.N_POINTS):
        digits = main.ternary_digits(n)
        assert set(digits) <= {0, 1, 2}
        assert sum(d * 3**k for k, d in enumerate(digits)) == n


def test_radius_uses_base_e():
    assert main.radius(0) == 0.0
    assert main.radius(5) == pytest.approx(2 + math.e)
    assert main.max_radius(main.N_POINTS) == pytest.approx(171.58, abs=0.1)


def test_angle_wraps_at_golden_step():
    assert main.angle(0) == pytest.approx(0.0)
    assert main.angle(1) == pytest.approx(math.pi * (3 - math.sqrt(5)))
    assert main.angle(7) == pytest.approx((7 * math.pi * (3 - math.sqrt(5))) % (2 * math.pi))
    for n in range(main.N_POINTS):
        assert 0.0 <= main.angle(n) < 2 * math.pi


def test_low_digit_drives_color_and_gain():
    assert main.color_for_digit(0) == (0x00, 0xF0, 0xFF)
    assert main.color_for_digit(1) == (0xFF, 0x00, 0x7F)
    assert main.color_for_digit(2) == (0xFF, 0xD7, 0x00)
    assert main.gain_for_digit(0) == pytest.approx(1.0)
    assert main.gain_for_digit(1) == pytest.approx(0.55)
    assert main.gain_for_digit(2) == pytest.approx(0.55)


def test_note_envelope_is_clickless():
    wave = main.melody_voice(440.0, 1.0, main.BEAT_SEC)
    assert len(wave) == int(round(main.BEAT_SEC * main.SAMPLE_RATE))
    assert wave[0] == pytest.approx(0.0, abs=1e-9)
    assert wave[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.abs(wave).max() <= 0.99
    assert np.abs(np.diff(wave)).max() < 0.5


def test_build_audio_is_stereo_with_bass_on_the_first_beat():
    audio = main.build_audio(with_reverb=False)
    assert audio.shape == (round(main.DURATION_SEC * main.SAMPLE_RATE), 2)
    assert np.abs(audio).max() <= 0.99
    window = int(0.15 * main.SAMPLE_RATE)
    second = int(round(main.event_time(1) * main.SAMPLE_RATE))
    strong = np.sqrt(np.mean(audio[:window] ** 2))
    weak = np.sqrt(np.mean(audio[second : second + window] ** 2))
    assert strong > weak * 1.2


def test_hall_impulse_is_deterministic_and_decays():
    impulse = main.hall_impulse()
    assert impulse.shape == (round(main.HALL_IR_SEC * main.SAMPLE_RATE), 2)
    assert np.array_equal(impulse, main.hall_impulse())
    assert not np.array_equal(impulse[:, 0], impulse[:, 1])
    early = np.sqrt(np.mean(impulse[:1000] ** 2))
    late = np.sqrt(np.mean(impulse[-1000:] ** 2))
    assert early > late


def test_reverb_adds_energy_to_the_tail():
    audio = main.build_audio(with_reverb=False)
    wet = main.apply_hall(audio)
    assert wet.shape == audio.shape
    tail = int(0.5 * main.SAMPLE_RATE)
    assert np.sqrt(np.mean(wet[-tail:] ** 2)) > np.sqrt(np.mean(audio[-tail:] ** 2))


def test_write_wav_is_16bit_stereo(tmp_path):
    audio = main.build_audio(with_reverb=False)
    path = tmp_path / "audio.wav"
    main.write_wav(path, audio)
    rate, data = main.wavfile.read(path)
    assert rate == main.SAMPLE_RATE
    assert data.dtype == np.int16
    assert data.shape == audio.shape


def test_event_time_applies_viennese_rubato():
    assert main.event_time(0) == pytest.approx(0.0)
    assert main.event_time(2) == pytest.approx(2 * main.BEAT_SEC)
    assert main.event_time(1) == pytest.approx(main.BEAT_SEC * (1 - 0.13))
    for n in range(main.N_POINTS):
        shift = n * main.BEAT_SEC - main.event_time(n)
        if main.digit_at(n, 0) == 1:
            assert 0.12 * main.BEAT_SEC <= shift <= 0.15 * main.BEAT_SEC
        else:
            assert shift == pytest.approx(0.0)


def test_onset_frame_tracks_audio_event():
    for n in range(main.N_POINTS):
        assert abs(main.event_time(n) * main.FPS - main.onset_frame(n)) <= 0.5
        nominal = round(n * main.BEAT_SEC * main.FPS)
        if main.digit_at(n, 0) == 1:
            assert 1 <= nominal - main.onset_frame(n) <= 2
    assert main.onset_frame(1) == round(main.BEAT_SEC * (1 - 0.13) * main.FPS)
    assert main.onset_frame(main.N_POINTS - 1) < main.TOTAL_FRAMES


def test_rotation_is_linear_and_turns_clockwise():
    assert main.rotation(0) == pytest.approx(0.0)
    assert main.rotation(main.FPS) == pytest.approx(-2 * math.pi / 30)
    assert main.rotation(main.FPS * 30) == pytest.approx(-2 * math.pi)
    quarter = main.rotation(main.FPS * main.ROTATION_PERIOD_SEC / 4)
    assert quarter == pytest.approx(-math.pi / 2)


def test_camera_pulls_back_monotonically():
    views = main.camera_view_series()
    assert len(views) == main.TOTAL_FRAMES
    assert views[0] == pytest.approx(main.MIN_VIEW)
    assert all(view >= main.MIN_VIEW for view in views)
    assert all(later >= earlier for earlier, later in zip(views, views[1:]))
    final = main.max_radius(main.N_POINTS)
    assert views[-1] >= final * 1.10
    assert views[-1] <= final * 1.15 + 1e-9


def test_all_visible_points_fit_in_frame():
    views = main.camera_view_series()
    for frame in range(0, main.TOTAL_FRAMES, 37):
        view = views[frame]
        spin = main.rotation(frame)
        for n in range(main.N_POINTS):
            if main.onset_frame(n) > frame:
                break
            x, y = main.project_point(n, view, spin)
            assert abs(x) <= 1.0
            assert abs(y) <= 1.0


def test_to_screen_maps_center_and_axes():
    assert main.to_screen(0.0, 0.0) == (540.0, 540.0)
    assert main.to_screen(1.0, 0.0) == (1080.0, 540.0)
    assert main.to_screen(0.0, 1.0) == (540.0, 0.0)
    assert main.to_screen(-1.0, -1.0) == (0.0, 1080.0)


def test_pulse_decays_with_age():
    assert main.pulse_strength(0.0) == pytest.approx(1.0)
    assert main.pulse_strength(0.22) == pytest.approx(math.exp(-1.0))
    ages = [0.0, 0.05, 0.1, 0.5]
    strengths = [main.pulse_strength(age) for age in ages]
    assert all(later < earlier for earlier, later in zip(strengths, strengths[1:]))
    assert main.point_pixel_radius(0.0) > main.point_pixel_radius(1.0)
    assert 0 < main.point_alpha(1.0) < main.point_alpha(0.0) <= 255


def test_render_frame_draws_points_on_background():
    image = main.render_frame(0, 8.0, 0.0, count=1, width=256, height=256, supersample=2)
    assert image.mode == "RGB"
    assert image.size == (512, 512)
    assert image.getpixel((0, 0)) == main.BACKGROUND
    assert len(image.getcolors(maxcolors=512 * 512)) > 1


def test_appeared_count_matches_onsets():
    assert main.appeared_count(0) == 1
    assert main.appeared_count(main.TOTAL_FRAMES - 1) == main.N_POINTS
    for frame in (0, 10, 11, 12, 500, 1000):
        expected = sum(1 for n in range(main.N_POINTS) if main.onset_frame(n) <= frame)
        assert main.appeared_count(frame) == expected


def test_ensure_ffmpeg_fails_clearly(monkeypatch):
    monkeypatch.setattr(main.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as excinfo:
        main.ensure_ffmpeg()
    assert "ffmpeg" in str(excinfo.value)


def test_video_command_streams_raw_frames_and_muxes_aac():
    command = main.video_command("out.mp4", "audio.wav")
    joined = " ".join(command)
    assert "rawvideo" in joined
    assert "libx264" in joined
    assert "aac" in joined
    assert command[-1] == "out.mp4"


def test_progress_line_reports_percent():
    line = main.progress_line(50, 100, 12.3)
    assert line.startswith("[")
    assert "50/100" in line
    assert "50.0%" in line
    assert main.progress_line(100, 100, 1.0).count("#") == 30


def test_chord_progression_cycles_every_eight_bars():
    assert main.chord_for_bar(0) == (2, 6, 9)
    assert main.chord_for_bar(1) == (9, 1, 4, 7)
    assert main.chord_for_bar(4) == (7, 11, 2)
    assert main.chord_for_bar(8) == main.chord_for_bar(0)
    for bar in range(main.N_POINTS // 3):
        chord = main.bar_chord(bar)
        assert len(chord) == 3
        assert chord == tuple(sorted(chord))
        assert all(200.0 <= freq <= 1000.0 for freq in chord)


def test_melody_uses_chord_tones_and_climbs_octaves():
    for n in range(main.N_POINTS):
        freq = main.melody_note(n)
        chord = main.chord_for_bar(n // 3)
        midi = round(69 + 12 * math.log2(freq / 440))
        assert midi % 12 in chord
        assert 440.0 <= freq <= 2000.0
    assert main.melody_octave(0) == 5
    assert main.melody_octave(1) == 5
    assert main.melody_octave(9) == 6
    assert main.melody_octave(18) == 6


def test_pan_gains_are_equal_power():
    left, right = main.pan_gains(0.0)
    assert left == pytest.approx(math.sqrt(0.5))
    assert right == pytest.approx(math.sqrt(0.5))
    assert main.pan_gains(-1.0) == pytest.approx((1.0, 0.0))
    assert main.pan_gains(1.0) == pytest.approx((0.0, 1.0))
    left, right = main.pan_gains(0.3)
    assert left**2 + right**2 == pytest.approx(1.0)


def test_lowpass_attenuates_highs():
    sample_rate = main.SAMPLE_RATE
    time_axis = np.arange(sample_rate // 10) / sample_rate
    low = np.sin(2 * np.pi * 80 * time_axis)
    high = np.sin(2 * np.pi * 4000 * time_axis)
    low_rms = np.sqrt(np.mean(main.lowpass(low, 250) ** 2))
    high_rms = np.sqrt(np.mean(main.lowpass(high, 250) ** 2))
    assert low_rms > 0.5
    assert high_rms < 0.2 * np.sqrt(np.mean(high**2))


def dominant_frequency(signal, sample_rate=main.SAMPLE_RATE):
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)
    return freqs[np.argmax(spectrum)]


def test_layer_voices_sit_in_their_registers():
    bass = main.bass_voice(73.42, 1.0, main.BEAT_SEC)
    chord = main.chord_voice(440.0, 1.0)
    melody = main.melody_voice(880.0, 0.5, main.BEAT_SEC)
    assert dominant_frequency(bass) < 150
    assert 200 < dominant_frequency(chord) < 1000
    assert dominant_frequency(melody) >= 400
    assert len(chord) == round(main.CHORD_DURATION_SEC * main.SAMPLE_RATE)
    assert len(melody) == round(main.BEAT_SEC * main.SAMPLE_RATE)


def test_melody_vibrato_modulates_signal():
    plain = main.melody_voice(880.0, 0.5, main.BEAT_SEC, vibrato_depth=0.0)
    wobble = main.melody_voice(880.0, 0.5, main.BEAT_SEC)
    assert np.abs(wobble - plain).max() > 1e-3


def test_climaxes_only_on_major_fractal_leaps():
    assert [n for n in range(main.N_POINTS) if main.is_climax(n)] == [9, 27, 81, 162]
    shifts = [n for n in range(main.N_POINTS) if main.octave_shift(n)]
    assert shifts == [n for n in range(1, main.N_POINTS) if n % 9 == 0]


def test_arpeggio_is_ten_rising_chord_tones():
    for n in main.CLIMAX_POINTS:
        notes = main.arpeggio_notes(n)
        assert len(notes) == 10
        assert all(later > earlier for earlier, later in zip(notes, notes[1:]))
        chord = main.chord_for_bar(n // 3)
        for freq in notes:
            midi = round(69 + 12 * math.log2(freq / 440))
            assert midi % 12 in chord


def test_spark_wave_decelerates_and_fades():
    assert main.spark_alpha(0.0) == 255
    assert main.spark_alpha(1.0) == 0
    assert main.spark_alpha(0.5) < 255
    for angle, speed, size in main.spark_particles(9):
        x0, y0 = main.spark_position(angle, speed, 0.0)
        assert x0 == pytest.approx(0.0)
        assert y0 == pytest.approx(0.0)
        x1, y1 = main.spark_position(angle, speed, 1.0)
        assert math.hypot(x1, y1) == pytest.approx(speed)
        assert abs(x1) <= 1.0
        assert abs(y1) <= 1.0
        xh, yh = main.spark_position(angle, speed, 0.5)
        assert math.hypot(xh, yh) > speed * 0.5


def test_sparks_live_exactly_one_bar_per_climax():
    assert main.SPARK_LIFE_FRAMES == round(3 * main.BEAT_SEC * main.FPS)
    for n in main.CLIMAX_POINTS:
        start = main.onset_frame(n)
        assert len(main.sparks_at(start)) == main.SPARK_COUNT
        assert len(main.sparks_at(start + main.SPARK_LIFE_FRAMES - 1)) == main.SPARK_COUNT
        assert main.sparks_at(start + main.SPARK_LIFE_FRAMES) == []
        assert main.sparks_at(start - 1) == []
        assert main.sparks_at(start)[0][4] == 255
    assert main.sparks_at(500) == []


def changed_pixels(first, second):
    left = np.asarray(first).astype(int)
    right = np.asarray(second).astype(int)
    return int((np.abs(left - right).sum(axis=2) > 0).sum())


def test_sparks_render_only_on_climax_frames():
    views = main.camera_view_series()

    def shot(frame, with_sparks):
        return main.render_frame(
            frame,
            views[frame],
            main.rotation(frame),
            main.appeared_count(frame),
            width=256,
            height=256,
            supersample=2,
            with_sparks=with_sparks,
        )

    assert shot(500, True).tobytes() == shot(500, False).tobytes()
    assert shot(1200, True).tobytes() == shot(1200, False).tobytes()
    assert shot(100, True).tobytes() != shot(100, False).tobytes()


def test_spark_ring_spreads_under_the_spiral_stars():
    views = main.camera_view_series()

    def shot(frame, with_sparks):
        return main.render_frame(
            frame,
            views[frame],
            main.rotation(frame),
            main.appeared_count(frame),
            width=256,
            height=256,
            supersample=2,
            with_sparks=with_sparks,
        )

    early = changed_pixels(shot(101, True), shot(101, False))
    late = changed_pixels(shot(120, True), shot(120, False))
    assert late > early
    red, green, blue = shot(100, True).getpixel((256, 256))
    assert blue > 150 and green > 150 and red < 120


def test_title_cards_follow_the_script_windows():
    opening = main.active_card(3.0)
    assert opening[2] == "КОСМИЧЕСКИЙ ВАЛЬС ЧИСЛА e"
    assert opening[3] == "Математика непрерывного роста в ритме 3/4"
    for moment in (8.0, 11.99, 27.0, 33.0, 51.0, 60.0, 85.9, 94.0):
        assert main.active_card(moment) is None
    assert "2.718" in main.active_card(20.0)[3]
    assert "младший разряд" in main.active_card(40.0)[3]
    assert main.active_card(88.0)[2] == "243 числа (3⁵) • 81 такт • D major"


def test_title_alpha_fades_in_and_out():
    assert main.card_alpha(0.0) == pytest.approx(0.0)
    assert main.card_alpha(0.8) == pytest.approx(1.0)
    assert main.card_alpha(3.0) == pytest.approx(1.0)
    assert main.card_alpha(6.2) == pytest.approx(1.0)
    assert main.card_alpha(6.9) < 0.2
    assert main.card_alpha(7.0) == pytest.approx(0.0)
    assert main.card_alpha(8.0) == pytest.approx(0.0)
    assert main.card_alpha(20.0) == pytest.approx(1.0)
    ramps = [main.card_alpha(0.0 + step * 0.05) for step in range(16)]
    assert all(later >= earlier for earlier, later in zip(ramps, ramps[1:]))


def test_fade_to_black_ends_exactly_black():
    assert main.fade_to_black(0.0) == pytest.approx(1.0)
    assert main.fade_to_black(main.FADE_BLACK_START_SEC) == pytest.approx(1.0)
    assert main.fade_to_black(main.FADE_BLACK_END_SEC) == pytest.approx(0.0)
    assert main.fade_to_black(93.0) == pytest.approx(0.0)
    middle = main.fade_to_black((main.FADE_BLACK_START_SEC + main.FADE_BLACK_END_SEC) / 2)
    assert 0.0 < middle < 1.0


def test_hud_reports_active_point_and_base_e_value():
    assert main.hud_parts(81) == ("n = 81 | ", "10000", "e", " ≈ 54.60")
    assert main.hud_parts(0) == ("n = 0 | ", "0", "e", " ≈ 0.00")
    assert main.hud_parts(5) == ("n = 5 | ", "12", "e", " ≈ 4.72")
    assert main.hud_visible(7.0) is True
    assert main.hud_visible(6.99) is False
    assert main.hud_visible(90.5) is False
    assert main.hud_point(0) == 0
    assert main.hud_point(main.onset_frame(1)) == 1
    assert main.hud_point(main.onset_frame(81)) == 81
    for frame in (0, 50, 500, 1800):
        assert main.hud_point(frame) == main.appeared_count(frame) - 1


def test_system_font_resolves_and_renders_cyrillic():
    path = main.resolve_font()
    assert os.path.exists(path)
    font = main.load_font(40)
    mask = font.getmask("Ж")
    assert mask.size[0] > 0 and mask.size[1] > 0
    assert main.load_font(40) is font


def test_long_card_text_wraps_within_three_lines():
    font = main.load_font(36)
    for card in main.TITLE_CARDS:
        body = card[3]
        if body is None:
            continue
        lines = main.wrap_text(body, font, main.TITLE_TEXT_WIDTH)
        assert len(lines) <= 3
        assert all(font.getlength(line) <= main.TITLE_TEXT_WIDTH for line in lines)
        assert " ".join(lines) == " ".join(body.split())


def test_titles_stay_in_the_bottom_third():
    views = main.camera_view_series()

    def shot(frame, with_titles):
        return main.render_frame(
            frame,
            views[frame],
            main.rotation(frame),
            main.appeared_count(frame),
            width=512,
            height=512,
            supersample=2,
            with_titles=with_titles,
        )

    titled = np.asarray(shot(90, True))
    plain = np.asarray(shot(90, False))
    assert not np.array_equal(titled, plain)
    cut = int(0.6 * titled.shape[0])
    assert np.array_equal(titled[:cut], plain[:cut])


def test_hud_draws_at_the_bottom_left_and_not_at_the_start():
    views = main.camera_view_series()

    def shot(frame, with_titles):
        return main.render_frame(
            frame,
            views[frame],
            main.rotation(frame),
            main.appeared_count(frame),
            width=512,
            height=512,
            supersample=2,
            with_titles=with_titles,
        )

    middle = np.asarray(shot(1500, True))
    middle_plain = np.asarray(shot(1500, False))
    assert not np.array_equal(middle, middle_plain)
    cut = int(0.6 * middle.shape[0])
    assert np.array_equal(middle[:cut], middle_plain[:cut])
    assert np.array_equal(shot(0, True), shot(0, False))


def test_last_frame_is_black_and_the_fade_darkens():
    views = main.camera_view_series()

    def mean_brightness(frame):
        image = main.render_frame(
            frame,
            views[frame],
            main.rotation(frame),
            main.appeared_count(frame),
            width=512,
            height=512,
            supersample=2,
        )
        return float(np.asarray(image).mean())

    assert mean_brightness(2700) > 8.0
    assert mean_brightness(2780) < mean_brightness(2700) * 0.5
    black = main.render_frame(
        2789,
        views[2789],
        main.rotation(2789),
        main.appeared_count(2789),
        width=512,
        height=512,
        supersample=2,
    )
    assert int(np.asarray(black).max()) <= 2


def test_final_card_carries_repository_footer():
    final = main.active_card(88.0)
    assert final[6] == "github.com/teterkin/cosmic_waltz_e"
    assert final[7] == 26
    for card in main.TITLE_CARDS[:-1]:
        assert card[6] is None


def test_final_footer_renders_in_muted_blue_below_heading():
    views = main.camera_view_series()

    def shot(frame, with_titles):
        return np.asarray(
            main.render_frame(
                frame,
                views[frame],
                main.rotation(frame),
                main.appeared_count(frame),
                width=512,
                height=512,
                supersample=2,
                with_titles=with_titles,
            )
        ).astype(int)

    band_top = int(0.72 * 1024 + 48 * 1.35 + main.FOOTER_GAP_PX)
    band = slice(band_top - 4, band_top + 34)
    final = shot(2650, True)
    final_plain = shot(2650, False)
    final_diff = np.abs(final - final_plain).sum(axis=2) > 12
    assert int(final_diff[band].sum()) > 100
    colors = final[band][final_diff[band]]
    assert colors[:, 2].mean() - colors[:, 0].mean() > 10
    first = shot(90, True)
    first_plain = shot(90, False)
    first_diff = np.abs(first - first_plain).sum(axis=2) > 12
    assert int(first_diff[band].sum()) == 0


def test_generate_and_main_thread_the_frame_size(monkeypatch):
    calls = {}

    class FakeProcess:
        def __init__(self):
            self.stdin = self
            self.returncode = 0

        def write(self, data):
            calls["bytes"] = len(data)

        def close(self):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(main, "build_audio", lambda: np.zeros((10, 2)))
    monkeypatch.setattr(main, "write_wav", lambda path, audio: None)
    monkeypatch.setattr(main, "camera_view_series", lambda n_frames: [8.0] * n_frames)
    monkeypatch.setattr(main, "sparks_at", lambda frame: [])
    monkeypatch.setattr(main.subprocess, "Popen", lambda command, stdin: FakeProcess())
    monkeypatch.setattr(main, "video_command", lambda output, audio, width=0, height=0: calls.update(size=(width, height)) or ["ffmpeg"])
    monkeypatch.setattr(
        main,
        "render_frame",
        lambda frame, view, spin, count, width=0, height=0: calls.update(render=(width, height)) or main.Image.new("RGB", (width, height)),
    )
    main.generate(output="hd.mp4", audio_path="a.wav", total_frames=1, width=1920, height=1080)
    assert calls["size"] == (1920, 1080)
    assert calls["render"] == (1920, 1080)
    assert calls["bytes"] == 1920 * 1080 * 3

    recorded = {}
    monkeypatch.setattr(main, "generate", lambda **kwargs: recorded.update(kwargs) or "hd.mp4")
    main.main(["--hd"])
    assert recorded == {"output": main.HD_OUTPUT_FILE, "width": 1920, "height": 1080}


def test_script_entry_point_is_last_definition():
    from pathlib import Path

    lines = [line.strip() for line in Path(main.__file__).read_text().splitlines() if line.strip()]
    assert lines[-2] == 'if __name__ == "__main__":'
    assert lines[-1] == "main()"


def test_spark_particles_are_deterministic_and_palanced():
    first = main.spark_particles(9)
    assert np.array_equal(first, main.spark_particles(9))
    assert not np.array_equal(first, main.spark_particles(27))
    assert len(first) == main.SPARK_COUNT == 48
    angles, speeds, sizes = first[:, 0], first[:, 1], first[:, 2]
    assert np.all((angles >= 0.0) & (angles < 2 * math.pi))
    assert np.all((speeds >= 0.55) & (speeds <= 1.0))
    assert np.all((sizes >= 2.0) & (sizes <= 5.0))
    colors = [main.spark_color(index) for index in range(main.SPARK_COUNT)]
    assert colors.count((0xFF, 0xD7, 0x00)) == 24
    assert colors.count((0x00, 0xF0, 0xFF)) == 24
    assert colors[0] == (0xFF, 0xD7, 0x00)
    assert colors[1] == (0x00, 0xF0, 0xFF)


def test_hd_flag_selects_configuration():
    assert main.parse_args([]).hd is False
    assert main.parse_args(["--hd"]).hd is True
    assert main.output_config(False) == (1080, 1080, main.OUTPUT_FILE)
    assert main.output_config(True) == (1920, 1080, main.HD_OUTPUT_FILE)
    assert main.HD_OUTPUT_FILE == "cosmic_waltz_e_hd.mp4"


def test_projection_stays_circular_on_wide_frames():
    assert main.to_screen(0.0, 0.0, 1920, 1080) == (960.0, 540.0)
    assert main.to_screen(1.0, 0.0, 1920, 1080) == (1500.0, 540.0)
    assert main.to_screen(-1.0, 0.0, 1920, 1080) == (420.0, 540.0)
    assert main.to_screen(0.0, 1.0, 1920, 1080) == (960.0, 0.0)


def test_video_command_encodes_requested_size():
    hd = " ".join(main.video_command("out.mp4", "audio.wav", 1920, 1080))
    assert "1920x1080" in hd
    assert main.video_command("out.mp4", "audio.wav")[-1] == "out.mp4"
