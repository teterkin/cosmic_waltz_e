import math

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


def test_note_index_and_frequency_use_higher_digits():
    assert main.note_index(0) == 0
    assert main.note_index(3) == 1
    assert main.note_index(12) == 2
    assert main.note_frequency(0) == pytest.approx(220.0)
    assert main.note_frequency(3) == pytest.approx(220.0 * 2 ** (3 / 12))
    assert main.note_frequency(12) == pytest.approx(220.0 * 2 ** (5 / 12))
    assert main.note_frequency(27) == pytest.approx(440.0)
    for n in range(main.N_POINTS):
        assert 0 <= main.note_index(n) <= 4
        assert 220.0 <= main.note_frequency(n) <= 800.0


def test_leap_from_22_to_100_changes_pitch_class():
    assert main.note_index(8) != main.note_index(9)


def test_note_envelope_is_clickless():
    wave = main.synth_note(440.0, 1.0, main.BEAT_SEC)
    assert len(wave) == int(round(main.BEAT_SEC * main.SAMPLE_RATE))
    assert wave[0] == pytest.approx(0.0, abs=1e-9)
    assert wave[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.abs(wave).max() <= 0.99
    assert np.abs(np.diff(wave)).max() < 0.5


def test_build_audio_has_one_note_per_beat():
    audio = main.build_audio(with_echo=False)
    assert len(audio) == int(round(main.DURATION_SEC * main.SAMPLE_RATE))
    assert np.abs(audio).max() <= 0.99
    onset = int(round(5 * main.BEAT_SEC * main.SAMPLE_RATE))
    assert abs(audio[onset - 1]) < 1e-6
    window = int(0.15 * main.SAMPLE_RATE)
    strong = np.sqrt(np.mean(audio[:window] ** 2))
    weak = np.sqrt(np.mean(audio[onset : onset + window] ** 2))
    assert strong > weak * 1.2


def test_write_wav_is_16bit_mono(tmp_path):
    audio = main.build_audio()
    path = tmp_path / "audio.wav"
    main.write_wav(path, audio)
    rate, data = main.wavfile.read(path)
    assert rate == main.SAMPLE_RATE
    assert data.dtype == np.int16
    assert data.ndim == 1
    assert len(data) == len(audio)


def test_onset_frame_matches_note_time():
    assert main.onset_frame(0) == 0
    assert main.onset_frame(1) == round(60 / 162 * 30)
    for n in range(main.N_POINTS):
        assert abs(main.onset_frame(n) - n * main.BEAT_SEC * main.FPS) <= 0.5
    assert main.onset_frame(main.N_POINTS - 1) < main.TOTAL_FRAMES


def test_rotation_is_linear_in_time():
    assert main.rotation(0) == pytest.approx(0.0)
    assert main.rotation(main.FPS) == pytest.approx(2 * math.pi / 30)
    assert main.rotation(main.FPS * 30) == pytest.approx(2 * math.pi)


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
