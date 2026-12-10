import asyncio
import math
import random
import time
import mido


SCALES = {
    "ionian":     [0, 2, 4, 5, 7, 9, 11],
    "lydian":     [0, 2, 4, 6, 7, 9, 11],
    "dorian":     [0, 2, 3, 5, 7, 9, 10],
    "aeolian":    [0, 2, 3, 5, 7, 8, 10],
    "phrygian":   [0, 1, 3, 5, 7, 8, 10],
    "locrian":    [0, 1, 3, 5, 6, 8, 10],
    "whole_tone": [0, 2, 4, 6, 8, 10],
}

MODE_ROOTS = {
    "ionian":     60,  # C4
    "lydian":     65,  # F4
    "dorian":     62,  # D4
    "aeolian":    57,  # A3
    "phrygian":   64,  # E4
    "locrian":    59,  # B3
    "whole_tone": 60,  # C4
}

CHORD_PROGRESSIONS = {
    "ionian":     [[0, 5, 3, 4], [0, 3, 4, 0], [0, 4, 5, 3]],
    "lydian":     [[0, 1, 4, 0], [0, 4, 1, 0]],
    "dorian":     [[0, 3, 6, 0], [0, 6, 3, 4]],
    "aeolian":    [[0, 5, 2, 6], [0, 3, 5, 4]],
    "phrygian":   [[0, 1, 6, 0], [0, 1, 3, 0]],
    "locrian":    [[0, 1, 4, 0], [0, 3, 1, 0]],
    "whole_tone": [[0, 2, 4, 1], [0, 3, 1, 4]],
}

INST_KEYS = [
    "ch1_pad_strings",
    "ch2_felt_piano",
    "ch3_marimba_bright",
    "ch4_harp_glass",
    "ch5_reese_bass",
    "ch6_dark_pulse",
]

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def analyze_chord_and_tensions(mode: str, prosody: dict, scene: dict, bar_index: int = 0) -> dict:
    """현재 선법과 마디 인덱스로 실제 연주되는 코드명, 기본 3화음, 텐션음(7th/9th/11th) 계산"""
    scale = SCALES.get(mode, SCALES["aeolian"])
    n_scale = len(scale)
    root_midi = MODE_ROOTS.get(mode, 60)
    prog = CHORD_PROGRESSIONS.get(mode, CHORD_PROGRESSIONS["aeolian"])[0]
    root_deg = prog[bar_index % len(prog)]

    def deg_semi(deg: int) -> int:
        oct_s, idx = divmod(deg, n_scale)
        return root_midi + scale[idx] + oct_s * 12

    r_semi = deg_semi(root_deg)
    r_name = NOTE_NAMES[r_semi % 12]
    third = deg_semi(root_deg + 2) - r_semi
    fifth = deg_semi(root_deg + 4) - r_semi

    quality = "m" if third == 3 else ("sus2" if third == 2 else "")
    if fifth == 6:
        quality = "dim"
    elif fifth == 8:
        quality = "aug"

    triad = [
        NOTE_NAMES[r_semi % 12],
        NOTE_NAMES[deg_semi(root_deg + 2) % 12],
        NOTE_NAMES[deg_semi(root_deg + 4) % 12],
    ]

    tensions = []
    tension_notes = []

    # 7th (whole_tone은 6음계이므로 5도 위 음정을 7th로 매핑)
    deg_7 = root_deg + (5 if n_scale == 6 else 6)
    if prosody.get("complexity", 0.0) > 0.48:
        s7 = deg_semi(deg_7)
        sev = s7 - r_semi
        label7 = "maj7" if sev == 11 else ("dim7" if sev == 9 else "7")
        tensions.append(label7)
        tension_notes.append(f"{NOTE_NAMES[s7 % 12]}({label7})")

    # 9th
    deg_9 = root_deg + (7 if n_scale == 6 else 8)
    if prosody.get("complexity", 0.0) > 0.68 or scene.get("warmth", 0.0) > 0.60:
        s9 = deg_semi(deg_9)
        ninth = s9 - r_semi
        label9 = "b9" if ninth == 13 else ("#9" if ninth == 15 else "9")
        tensions.append(label9)
        tension_notes.append(f"{NOTE_NAMES[s9 % 12]}({label9})")

    # 11th
    deg_11 = root_deg + (9 if n_scale == 6 else 10)
    if scene.get("spaciousness", 0.0) > 0.68:
        s11 = deg_semi(deg_11)
        eleventh = s11 - r_semi
        label11 = "#11" if eleventh == 18 else "11"
        tensions.append(label11)
        tension_notes.append(f"{NOTE_NAMES[s11 % 12]}({label11})")

    chord_symbol = f"{r_name}{quality}{''.join(tensions)}" if tensions else f"{r_name}{quality}"
    return {
        "chord": chord_symbol,
        "tensions": tensions,
        "triad": triad,
        "tension_notes": tension_notes,
        "bar_index": bar_index % len(prog),
    }


class LiteraryMidiEngine:
    """Python → IAC Driver → Logic Pro 6채널 실시간 화성 동기화 MIDI 엔진"""

    def __init__(self, port_keyword: str = "IAC"):
        self.outport = self._open_port(port_keyword)
        self.running = False
        self.silence = True
        self.on_chord_change = None  # 실시간 화성 변경 시 비주얼 브로드캐스트 콜백

        self.fading_out = False
        self._fade_start_t = 0.0
        self._fade_duration = 6.5
        self._fade_start_expr = [0.0] * 6

        self.mode = "dorian"
        self.root = 62
        self.bpm = 72.0
        self.target_bpm = 72.0
        self.current_harmony = {"chord": "Dm", "tensions": [], "triad": ["D", "F", "A"], "tension_notes": [], "bar_index": 0}

        self.scene = {
            "spaciousness": 0.5, "claustrophobia": 0.1, "luminosity": 0.5,
            "warmth": 0.4, "tension": 0.2, "kinetic": 0.2, "lyricism": 0.6,
        }
        self.prosody = {
            "percussiveness": 0.3, "fluidity": 0.5,
            "breath": 0.5, "rubato": 0.3, "complexity": 0.4,
        }
        self.target_inst = {k: 0.0 for k in INST_KEYS}
        self.target_inst["ch1_pad_strings"] = 0.7
        self.target_inst["ch2_felt_piano"] = 0.6
        self.smooth_inst = dict(self.target_inst)

        self.current_expr = [0.0] * 6
        self._last_sent_cc: dict[tuple[int, int], int] = {}

        self._active_notes: dict[tuple[int, int], float] = {}
        self._last_note_on_t: dict[tuple[int, int], float] = {}
        self._progression = CHORD_PROGRESSIONS["dorian"][0]
        self._bar_index = 0
        self._step = 0
        self._mode_changed = True
        self._melody_degree = 2
        self._piano_octave = 0
        self._phrase_rest = 0
        self._pedal_repress_at = 0.0

    def _open_port(self, keyword: str):
        names = mido.get_output_names()
        for name in names:
            if keyword.lower() in name.lower():
                print(f"[MIDI] 포트 연결 완료: {name}")
                return mido.open_output(name)
        print(f"[MIDI] 경고: '{keyword}' 포트를 찾지 못했습니다. (감지된 포트: {names})")
        print("[MIDI] Dry-Run 모드로 실행합니다. (비주얼만 정상 작동)")
        return None

    def _send(self, msg: mido.Message):
        if self.outport:
            self.outport.send(msg)

    def _send_cc(self, ch: int, control: int, value: int):
        val = max(0, min(127, int(value)))
        key = (ch, control)
        if self._last_sent_cc.get(key) != val:
            self._last_sent_cc[key] = val
            self._send(mido.Message("control_change", channel=ch, control=control, value=val))

    def _init_channel_controllers(self):
        for ch in range(6):
            self._send_cc(ch, 7, 100)
            self._send_cc(ch, 1, 24)
            if ch in (1, 2, 3, 5):
                self.current_expr[ch] = 108.0
                self._send_cc(ch, 11, 108)

    def _play_note(self, ch: int, note: int, velocity: int, duration: float, force: bool = False):
        now = time.monotonic()
        note = max(36, min(96, int(note)))
        velocity = max(24, min(120, int(velocity)))
        duration = max(0.50, float(duration))
        key = (ch, note)

        if not force and (now - self._last_note_on_t.get(key, 0.0) < 0.42):
            return

        if key in self._active_notes:
            self._send(mido.Message("note_off", channel=ch, note=note, velocity=0))
        self._send(mido.Message("note_on", channel=ch, note=note, velocity=velocity))
        self._active_notes[key] = now + duration
        self._last_note_on_t[key] = now

    def _release_previous_chord_notes(self, keep_notes: set[tuple[int, int]]):
        """새 코드 진입 시 이전 코드의 잔여 지속음을 0.04초 내 정리해 폴리코드 충돌 방지"""
        now = time.monotonic()
        for key, off_t in list(self._active_notes.items()):
            if key not in keep_notes and off_t > now + 0.05:
                self._active_notes[key] = now + 0.04

    def all_notes_off(self):
        self._send_cc(1, 64, 0)
        for (ch, note) in list(self._active_notes.keys()):
            self._send(mido.Message("note_off", channel=ch, note=note, velocity=0))
        self._active_notes.clear()
        for ch in range(6):
            self._send(mido.Message("control_change", channel=ch, control=123, value=0))

    def play_test_chord(self):
        self.fading_out = False
        self.silence = False
        self._init_channel_controllers()
        for ch in (0, 4):
            self.current_expr[ch] = 105.0
            self._send_cc(ch, 11, 105)
        print("[MIDI Test] Ch.1~3 테스트 화음 송출 중...")
        for note in (60, 64, 67, 71):
            self._play_note(0, note, 82, 3.0, force=True)
        self._play_note(1, 72, 86, 3.0, force=True)
        self._play_note(2, 76, 86, 2.5, force=True)

    def _scale_note(self, degree: int, octave_offset: int = 0) -> int:
        scale = SCALES.get(self.mode, SCALES["aeolian"])
        n = len(scale)
        oct_shift, idx = divmod(degree, n)
        raw = self.root + scale[idx] + (oct_shift + octave_offset) * 12
        while raw < 36:
            raw += 12
        while raw > 96:
            raw -= 12
        return raw

    def _current_chord_degrees(self) -> list[int]:
        scale = SCALES.get(self.mode, SCALES["aeolian"])
        n_scale = len(scale)
        root_deg = self._progression[self._bar_index % len(self._progression)]
        degrees = [root_deg, root_deg + 2, root_deg + 4]
        if self.prosody.get("complexity", 0.0) > 0.48:
            degrees.append(root_deg + (5 if n_scale == 6 else 6))
        if self.prosody.get("complexity", 0.0) > 0.68 or self.scene.get("warmth", 0.0) > 0.60:
            degrees.append(root_deg + (7 if n_scale == 6 else 8))
        if self.scene.get("spaciousness", 0.0) > 0.68:
            degrees.append(root_deg + (9 if n_scale == 6 else 10))
        return degrees

    def _sync_current_harmony(self, notify: bool = True):
        info = analyze_chord_and_tensions(self.mode, self.prosody, self.scene, self._bar_index)
        changed = (info["chord"] != self.current_harmony.get("chord"))
        self.current_harmony = info
        if notify and changed and self.on_chord_change:
            self.on_chord_change({
                "mode": self.mode,
                "bpm": round(self.target_bpm, 1),
                "chord": info["chord"],
                "tensions": info["tensions"],
            })

    def _set_mode(self, new_mode: str):
        if new_mode != self.mode:
            self.mode = new_mode
            self.root = MODE_ROOTS.get(new_mode, 60)
            self._progression = CHORD_PROGRESSIONS.get(new_mode, CHORD_PROGRESSIONS["aeolian"])[0]
            self._bar_index = 0
            self._step = 0
            self._mode_changed = True

    def set_piece_macro(self, macro_music: dict):
        self.fading_out = False
        self._init_channel_controllers()
        self._set_mode(macro_music.get("mode", "aeolian"))
        init_bpm = float(macro_music.get("bpm", 72.0))
        self.bpm = init_bpm
        self.target_bpm = init_bpm
        for k in INST_KEYS:
            val = float(macro_music.get("instruments", {}).get(k, 0.0))
            self.target_inst[k] = val
            self.smooth_inst[k] = val
        self._mode_changed = True
        self._sync_current_harmony(notify=True)

    def update_sentence(self, scene: dict, prosody: dict, music: dict):
        self.fading_out = False
        self._set_mode(music.get("mode", self.mode))
        self.target_bpm = float(music.get("bpm", self.target_bpm))
        self.scene.update(scene)
        self.prosody.update(prosody)
        self._piano_octave = 1 if (scene.get("luminosity", 0.5) > 0.58 or scene.get("warmth", 0.4) > 0.58) else 0
        for k in INST_KEYS:
            self.target_inst[k] = float(music.get("instruments", {}).get(k, 0.0))
        self._sync_current_harmony(notify=True)

    def trigger_pre_accent(self):
        if self.silence or self.fading_out:
            return
        chord = self._current_chord_degrees()
        deg = random.choice(chord[1:])
        if self.target_inst["ch3_marimba_bright"] > 0.35:
            self._play_note(2, self._scale_note(deg, 1), 64, 1.8)
        elif self.target_inst["ch5_reese_bass"] > 0.45:
            self._play_note(4, self._scale_note(chord[0], -2), 70, 2.2)
        else:
            self._play_note(1, self._scale_note(deg, self._piano_octave), 56, 2.0)

    def start_fade_out(self, duration_sec: float = 6.5):
        if self.silence:
            return
        now = time.monotonic()
        self.fading_out = True
        self._fade_start_t = now
        self._fade_duration = max(1.5, float(duration_sec))
        self._fade_start_expr = list(self.current_expr)

        self._send_cc(1, 64, 127)
        chord = self._current_chord_degrees()
        tail_dur = self._fade_duration + 1.2

        for i, deg in enumerate(chord[:3]):
            oct_off = -1 if i == 0 else 0
            note = self._scale_note(deg, oct_off)
            if self._active_notes.get((0, note), 0.0) > now + 0.15:
                self._active_notes[(0, note)] = now + tail_dur
            else:
                self._play_note(0, note, 54, tail_dur, force=True)

        p_note = self._scale_note(chord[0], 1)
        if self._active_notes.get((1, p_note), 0.0) <= now + 0.15:
            self._play_note(1, p_note, 50, tail_dur, force=True)

    def set_silence(self, state: bool):
        if state:
            self.fading_out = False
            self.silence = True
            self.all_notes_off()
            for ch in range(6):
                self.current_expr[ch] = 0.0
                self._send_cc(ch, 11, 0)
        else:
            self.fading_out = False
            self.silence = False
            self._mode_changed = True
            self._init_channel_controllers()

    def _update_controllers(self, now: float):
        if self.fading_out:
            elapsed = now - self._fade_start_t
            t = min(1.0, elapsed / self._fade_duration)
            curve = math.cos(t * math.pi * 0.5) ** 1.4
            for ch in range(6):
                val = self._fade_start_expr[ch] * curve
                self.current_expr[ch] = val
                self._send_cc(ch, 11, int(val))

            if t >= 1.0:
                self.fading_out = False
                self.silence = True
                self.all_notes_off()
            return

        for k in INST_KEYS:
            diff = self.target_inst.get(k, 0.0) - self.smooth_inst[k]
            alpha = 0.055 if diff > 0 else 0.025
            self.smooth_inst[k] += diff * alpha

        w1 = self.smooth_inst["ch1_pad_strings"]
        target_ch1 = 0.0 if self.silence else (58.0 + w1 * 62.0)
        self.current_expr[0] += (target_ch1 - self.current_expr[0]) * 0.04
        self._send_cc(0, 11, int(self.current_expr[0]))

        w5 = self.smooth_inst["ch5_reese_bass"]
        target_ch5 = 0.0 if (self.silence or w5 <= 0.02) else (48.0 + w5 * 74.0)
        self.current_expr[4] += (target_ch5 - self.current_expr[4]) * 0.035
        self._send_cc(4, 11, int(self.current_expr[4]))

        for ch in (1, 2, 3, 5):
            if not self.silence:
                self.current_expr[ch] = 108.0
                self._send_cc(ch, 11, 108)

        if self._pedal_repress_at > 0.0 and now >= self._pedal_repress_at:
            self._send_cc(1, 64, 127)
            self._pedal_repress_at = 0.0

    def _refresh_piano_pedal(self, now: float):
        if self.smooth_inst["ch2_felt_piano"] > 0.15:
            self._send_cc(1, 64, 0)
            self._pedal_repress_at = now + 0.09

    def _trigger_sustained_layers(self, phrase_sec: float):
        now = time.monotonic()
        chord = self._current_chord_degrees()
        # 다음 코드로 넘어갈 때 잔음이 겹치지 않도록 phrase_sec에 딱 맞춘 길이 사용
        hold_dur = max(3.2, phrase_sec * 1.02)
        keep_keys: set[tuple[int, int]] = set()

        w1 = self.smooth_inst["ch1_pad_strings"]
        if w1 > 0.10:
            base_vel1 = int(56 + w1 * 40)
            for i, deg in enumerate(chord[:4]):
                oct_off = -1 if i == 0 else 0
                vel1 = base_vel1 - (8 if i >= 3 else 0)
                note = self._scale_note(deg, oct_off)
                keep_keys.add((0, note))
                if self._active_notes.get((0, note), 0.0) > now + 0.10:
                    self._active_notes[(0, note)] = now + hold_dur
                    continue
                self._play_note(0, note, vel1, hold_dur)

        w5 = self.smooth_inst["ch5_reese_bass"]
        if w5 > 0.16:
            vel5 = int(62 + w5 * 46)
            for deg_idx, oct_off, scale_vel in ((0, -2, 1.0), (0, -1, 0.75)):
                note = self._scale_note(chord[deg_idx], oct_off)
                keep_keys.add((4, note))
                if self._active_notes.get((4, note), 0.0) > now + 0.10:
                    self._active_notes[(4, note)] = now + hold_dur
                    continue
                self._play_note(4, note, int(vel5 * scale_vel), hold_dur)

        self._release_previous_chord_notes(keep_keys)

    def _trigger_ch2_piano(self, step_sec: float):
        w = self.smooth_inst["ch2_felt_piano"]
        if w < 0.14:
            return
        if self._phrase_rest > 0:
            self._phrase_rest -= 1
            return

        if random.random() < (0.16 + self.prosody["breath"] * 0.18):
            self._phrase_rest = random.randint(2, 4)
            return

        chord = self._current_chord_degrees()
        # 코드 구성음(텐션 포함) 위주로 선율을 형성해 Logic 화성 인식과 일관성 유지
        if random.random() < 0.78:
            target_deg = random.choice(chord)
            self._melody_degree = max(0, min(11, target_deg))
        else:
            step_move = random.choice([-1, 1])
            self._melody_degree = max(0, min(11, self._melody_degree + step_move))

        vel = int(34 + w * 56 + self.scene["warmth"] * 12)
        dur = max(1.6, step_sec * random.uniform(7.0, 9.5))
        self._play_note(1, self._scale_note(self._melody_degree, self._piano_octave), vel, dur)

    def _trigger_ch3_marimba(self, step_sec: float):
        w = self.smooth_inst["ch3_marimba_bright"]
        if w < 0.15:
            return

        groove = [1, 0, 1, 1, 0, 1, 1, 0] if self.scene["warmth"] > 0.55 else [1, 0, 1, 0, 1, 1, 0, 1]
        slot = (self._step // 2) % len(groove)
        if groove[slot] == 0:
            return

        chord = self._current_chord_degrees()
        arp_pattern = [0, 2, 1, 3, 2, 4, 1, 2]
        deg_idx = arp_pattern[slot] % len(chord)
        deg = chord[deg_idx]
        oct_off = 1 if slot in (2, 5) else 0
        accent = 10 if slot in (0, 3) else (-6 if deg_idx >= 3 else 0)
        vel = int(36 + w * 60 + self.scene["warmth"] * 12 + accent)
        dur = max(1.6, step_sec * 7.5)
        self._play_note(2, self._scale_note(deg, oct_off), vel, dur)

    def _trigger_ch4_harp_glass(self, step_sec: float):
        w = self.smooth_inst["ch4_harp_glass"]
        if w < 0.15:
            return

        sub = self._step % 8
        if sub not in (0, 2, 4):
            return
        chord = self._current_chord_degrees()
        pick_idx = min((sub // 2) + (1 if sub == 4 and len(chord) > 3 else 0), len(chord) - 1)
        deg = chord[pick_idx]
        oct_off = 1 if sub == 4 else 0
        vel = int(34 + w * 58 + self.scene["luminosity"] * 14 - (6 if pick_idx >= 3 else 0))
        self._play_note(3, self._scale_note(deg, oct_off), vel, max(1.8, step_sec * 8.0))

    def _trigger_ch6_dark_pulse(self, step_sec: float):
        w = self.smooth_inst["ch6_dark_pulse"]
        if w < 0.18:
            return

        heartbeat = {0: 1.0, 3: 0.72, 8: 0.90, 11: 0.68}
        sub = self._step % 16
        if sub not in heartbeat:
            return
        chord = self._current_chord_degrees()
        # Locrian에서는 감5도 충돌을 피하기 위해 근음 옥타브로 안정화
        deg = chord[0] if (sub in (0, 8) or self.mode == "locrian") else chord[0] + 4
        vel = int((38 + w * 62) * heartbeat[sub])
        self._play_note(5, self._scale_note(deg, -2), vel, max(1.6, step_sec * 7.5))

    async def run(self):
        self.running = True
        next_step_time = time.monotonic()
        last_cc_time = 0.0

        while self.running:
            now = time.monotonic()

            for key, off_t in list(self._active_notes.items()):
                if now >= off_t:
                    ch, note = key
                    self._send(mido.Message("note_off", channel=ch, note=note, velocity=0))
                    del self._active_notes[key]

            if now - last_cc_time >= 0.05:
                self._update_controllers(now)
                last_cc_time = now

            self.bpm += (self.target_bpm - self.bpm) * 0.03
            step_sec = 60.0 / max(self.bpm, 40.0) / 4.0

            if now >= next_step_time:
                if not self.silence and not self.fading_out:
                    # 2마디(32스텝) 주기로 화음을 전환해 안정적이고 명확한 화성 진행 구현
                    phrase_sec = step_sec * 32.0
                    if self._step % 32 == 0 or self._mode_changed:
                        if self._step % 32 == 0 and not self._mode_changed:
                            self._bar_index = (self._bar_index + 1) % 4
                        self._sync_current_harmony(notify=True)
                        self._refresh_piano_pedal(now)
                        self._trigger_sustained_layers(phrase_sec)
                        self._mode_changed = False

                    if self._step % 2 == 0:
                        self._trigger_ch3_marimba(step_sec)
                        self._trigger_ch4_harp_glass(step_sec)

                    if self._step % 4 == 0:
                        self._trigger_ch2_piano(step_sec)

                    self._trigger_ch6_dark_pulse(step_sec)

                self._step += 1
                rubato_jitter = random.uniform(-0.012, 0.025) * self.prosody["rubato"]
                next_step_time = now + max(0.06, step_sec + rubato_jitter)

            await asyncio.sleep(0.01)

    def close(self):
        self.running = False
        self.all_notes_off()
        if self.outport:
            self.outport.close()