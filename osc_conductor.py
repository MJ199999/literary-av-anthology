import json
import time
import argparse
from pathlib import Path
from pythonosc import udp_client
from literary_nlp import LiterarySoundEngine


class AVShowConductor:
    def __init__(self, ip: str = "127.0.0.1", port: int = 7400):
        self.client = udp_client.SimpleUDPClient(ip, port)

    def send_piece_header(self, title: str, author: str, macro_music: dict):
        """작품(작가) 전환 시 Macro DNA와 타이틀을 Max/MSP 및 Jitter로 송신"""
        self.client.send_message("/anthology/title", title)
        self.client.send_message("/anthology/author", author)
        self.client.send_message("/macro/mode", str(macro_music["mode"]))
        self.client.send_message("/macro/bpm", float(macro_music["bpm"]))
        for ch_name, weight in macro_music["instruments"].items():
            self.client.send_message(f"/macro/inst/{ch_name}", float(weight))
        self.client.send_message("/anthology/piece_bang", 1)

    def send_sentence_frame(self, text: str, scene: dict, prosody: dict, music: dict):
        """본 공연과 라이브 시연이 100% 동일하게 사용하는 문장 OSC 프레임"""
        self.client.send_message("/nlp/text", text)

        # 1. 장면·공간·분위기 6축 (DeBERTa-v3)
        for k, v in scene.items():
            self.client.send_message(f"/scene/{k}", float(v))

        # 2. 문장 음운·호흡 5축 (Prosody)
        for k in ("percussiveness", "fluidity", "breath", "rubato", "complexity"):
            self.client.send_message(f"/prosody/{k}", float(prosody[k]))

        # 3. 실시간 음악 파라미터 (미세 변주)
        self.client.send_message("/music/mode", str(music["mode"]))
        self.client.send_message("/music/bpm", float(music["bpm"]))
        for ch_name, weight in music["instruments"].items():
            self.client.send_message(f"/music/inst/{ch_name}", float(weight))

        # 4. 모든 파라미터 세팅 직후 트리거 펄스 발사
        self.client.send_message("/nlp/bang", 1)

    def send_interlude_silence(self, state: int = 1):
        """작품 간 암전/정적(1: 정적 켜기, 0: 해제)"""
        self.client.send_message("/perf/silence", int(state))

    def run_showcase(self, score_path: str = "output/showcase_score.json", auto_play: bool = True):
        """Part 1: 사전 분석된 발췌 연작 본 공연 실행 (지연시간 0ms)"""
        score = json.loads(Path(score_path).read_text(encoding="utf-8"))
        print(f"\n=== [PART 1: 본 공연 SHOWCASE] 총 {score['total_pieces']}편 / 약 {score['estimated_total_sec']}초 ===")
        print(f"모드: {'자동 타이밍 재생 (Auto)' if auto_play else '수동 Enter 큐 진행 (Manual Cue)'}")
        input("준비되면 [Enter]를 눌러 공연을 시작하세요...")

        for p_idx, piece in enumerate(score["pieces"], start=1):
            print(f"\n{'='*60}")
            print(f"▶ [{p_idx}/{score['total_pieces']}] {piece['title']} — {piece['author']}")
            print(f"   Macro DNA: Mode={piece['macro']['music']['mode']} | BPM={piece['macro']['music']['bpm']}")
            print(f"{'='*60}")

            self.send_interlude_silence(0)
            self.send_piece_header(piece["title"], piece["author"], piece["macro"]["music"])
            time.sleep(2.0)  # 타이틀 표시 및 기본 패드/공간감 페이드인 대기

            for s in piece["sentences"]:
                if not auto_play:
                    cmd = input(f"\n[다음 문장 대기] \"{s['text'][:70]}...\" (Enter / s:정적 / q:종료) >> ").strip().lower()
                    if cmd == "q":
                        self.send_interlude_silence(1)
                        return
                    if cmd == "s":
                        self.send_interlude_silence(1)
                        continue

                self.client.send_message("/nlp/pre_trigger", 1)
                self.send_sentence_frame(s["text"], s["scene"], s["prosody"], s["music"])
                print(
                    f"  • ({s['duration_sec']:4.1f}s) \"{s['text'][:65]}...\"\n"
                    f"    → Mode={s['music']['mode']} | Space={s['scene']['spaciousness']:.2f} "
                    f"Lum={s['scene']['luminosity']:.2f} Tens={s['scene']['tension']:.2f} "
                    f"Perc={s['prosody']['percussiveness']:.2f}"
                )

                if auto_play:
                    time.sleep(s["duration_sec"])

            # 작품 종료 후 여운 및 암전
            print(f"\n--- [{piece['title']}] 마무리 여운 ({piece['pause_after_sec']}초) ---")
            self.send_interlude_silence(1)
            if auto_play:
                time.sleep(piece["pause_after_sec"])

        print("\n=== 본 공연 종료 ===")

    def run_live_demo(self, device: str = "auto"):
        """Part 2: 관객·퍼포머 실시간 영어 문장 입력 시연"""
        nlp = LiterarySoundEngine(device_preference=device)
        print("\n=== [PART 2: LIVE DEMO 모드] ===")
        print("영어 문장을 입력하면 실시간으로 분석해 Max/MSP로 전송합니다.")
        print("명령어: /s (정적 전환) | /resume (정적 해제) | /q (종료)\n")

        self.send_interlude_silence(0)
        self.client.send_message("/anthology/title", "LIVE INTERACTIVE DEMO")
        self.client.send_message("/anthology/author", "Real-Time Literary Translation")

        while True:
            line = input("\nLive Sentence > ").strip()
            if not line:
                continue
            if line == "/q":
                self.send_interlude_silence(1)
                break
            if line == "/s":
                self.send_interlude_silence(1)
                print("→ [OSC] SILENCE ON")
                continue
            if line == "/resume":
                self.send_interlude_silence(0)
                print("→ [OSC] SILENCE OFF")
                continue

            # 1. 입력 즉시 텍스트 투사 및 선행 트랜지언트(타자기/숨결) 발사
            t0 = time.perf_counter()
            self.client.send_message("/nlp/pre_trigger", 1)
            self.client.send_message("/nlp/text", line)

            # 2. 실시간 DeBERTa-v3 + 음운 추론
            res = nlp.analyze_unit(line)
            ms = (time.perf_counter() - t0) * 1000

            # 3. 실시간 시연에서는 문장 자체의 DNA로 Macro도 부드럽게 동조
            self.client.send_message("/macro/mode", str(res["music"]["mode"]))
            self.client.send_message("/macro/bpm", float(res["music"]["bpm"]))
            self.send_sentence_frame(line, res["scene"], res["prosody"], res["music"])

            print(
                f"  [추론 {ms:5.1f}ms] Mode={res['music']['mode']:10s} BPM={res['music']['bpm']:5.1f}\n"
                f"    Scene  : Space={res['scene']['spaciousness']:.2f} Claust={res['scene']['claustrophobia']:.2f} "
                f"Lum={res['scene']['luminosity']:.2f} Tens={res['scene']['tension']:.2f} "
                f"Kin={res['scene']['kinetic']:.2f} Lyr={res['scene']['lyricism']:.2f}\n"
                f"    Prosody: Perc={res['prosody']['percussiveness']:.2f} Fluid={res['prosody']['fluidity']:.2f} "
                f"Breath={res['prosody']['breath']:.2f} Rubato={res['prosody']['rubato']:.2f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Literary AV Anthology Conductor")
    parser.add_argument("--mode", choices=["show", "cue", "live"], default="show",
                        help="show: 자동 본 공연 | cue: 수동 Enter 본 공연 | live: 실시간 시연")
    parser.add_argument("--score", default="output/showcase_score.json")
    parser.add_argument("--port", type=int, default=7400)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = parser.parse_args()

    conductor = AVShowConductor(port=args.port)
    if args.mode == "show":
        conductor.run_showcase(score_path=args.score, auto_play=True)
    elif args.mode == "cue":
        conductor.run_showcase(score_path=args.score, auto_play=False)
    else:
        conductor.run_live_demo(device=args.device)