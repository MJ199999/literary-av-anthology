import argparse
import asyncio
import json
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import websockets

from literary_nlp import LiterarySoundEngine
from midi_engine import LiteraryMidiEngine


class QuietHTTPHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_http_server(port: int = 8000):
    server = ThreadingHTTPServer(("127.0.0.1", port), QuietHTTPHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class AVShowConductor:
    def __init__(self, midi_port: str = "IAC", ws_port: int = 8765, http_port: int = 8000):
        self.midi = LiteraryMidiEngine(port_keyword=midi_port)
        self.ws_port = ws_port
        self.http_port = http_port
        self.clients: set = set()
        self.last_payload: dict | None = None
        self.start_event = asyncio.Event()
        self.midi.on_chord_change = self._on_live_chord_change

    def _on_live_chord_change(self, harmony_music: dict):
        """MIDI 엔진에서 실제 화음이 바뀔 때마다 즉시 비주얼 창 HUD와 동기화"""
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.broadcast({
                "type": "harmony",
                "music": harmony_music,
            }))
        except RuntimeError:
            pass

    async def ws_handler(self, websocket, *args):
        self.clients.add(websocket)
        if self.last_payload:
            await websocket.send(json.dumps(self.last_payload, ensure_ascii=False))
        try:
            async for raw_msg in websocket:
                try:
                    msg = json.loads(raw_msg)
                    if msg.get("action") == "start_show":
                        self.start_event.set()
                except Exception:
                    pass
        finally:
            self.clients.discard(websocket)

    async def broadcast(self, payload: dict):
        if payload.get("type") != "harmony":
            self.last_payload = payload
        if not self.clients:
            return
        msg = json.dumps(payload, ensure_ascii=False)
        await asyncio.gather(
            *(c.send(msg) for c in list(self.clients)),
            return_exceptions=True,
        )

    async def send_piece_header(self, title: str, author: str, macro: dict):
        self.midi.set_silence(False)
        self.midi.set_piece_macro(macro["music"])
        live_music = {
            **macro["music"],
            "chord": self.midi.current_harmony.get("chord", macro["music"].get("chord", "")),
        }
        await self.broadcast({
            "type": "piece",
            "title": title,
            "author": author,
            "scene": macro["scene"],
            "prosody": macro["prosody"],
            "music": live_music,
            "image": macro.get("image"),
            "plate_label": macro.get("plate_label"),
            "plate_subtitle": macro.get("plate_subtitle"),
            "silence": False,
        })

    async def send_sentence_frame(
        self,
        text: str,
        scene: dict,
        prosody: dict,
        music: dict,
        progress: float = 0.0,
        act: int = 1,
        sent_num: int = 1,
        total_sents: int = 1,
        image: str | None = None,
        plate_label: str | None = None,
        plate_subtitle: str | None = None,
    ):
        if self.midi.silence or self.midi.fading_out:
            self.midi.set_silence(False)
        self.midi.trigger_pre_accent()
        self.midi.update_sentence(scene, prosody, music)
        live_music = {
            **music,
            "chord": self.midi.current_harmony.get("chord", music.get("chord", "")),
        }
        await self.broadcast({
            "type": "sentence",
            "text": text,
            "scene": scene,
            "prosody": prosody,
            "music": live_music,
            "progress": progress,
            "act": act,
            "sent_num": sent_num,
            "total_sents": total_sents,
            "image": image,
            "plate_label": plate_label,
            "plate_subtitle": plate_subtitle,
            "silence": False,
        })

    async def send_fade_out(self, duration_sec: float = 6.5):
        self.midi.start_fade_out(duration_sec)
        await self.broadcast({
            "type": "fade_out",
            "duration": duration_sec,
            "silence": True,
        })

    async def send_show_end(self):
        await self.broadcast({
            "type": "show_end",
            "silence": True,
        })

    async def send_silence(self, state: bool):
        self.midi.set_silence(state)
        await self.broadcast({"type": "silence", "silence": state})

    async def _wait_for_start_trigger(self):
        """비주얼 창 START 버튼 클릭 또는 터미널 Enter 중 먼저 입력되는 신호로 시작"""
        self.start_event.clear()
        enter_task = asyncio.create_task(asyncio.to_thread(input, ""))
        btn_task = asyncio.create_task(self.start_event.wait())
        done, pending = await asyncio.wait(
            {enter_task, btn_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()

    async def run_showcase(self, score_path: str, auto_play: bool):
        score = json.loads(Path(score_path).read_text(encoding="utf-8"))
        first_piece = score["pieces"][0] if score["pieces"] else {}
        await self.broadcast({
            "type": "standby",
            "title": first_piece.get("title", "Literary AV Anthology"),
            "author": first_piece.get("author", ""),
            "total_pieces": score["total_pieces"],
            "estimated_total_sec": score["estimated_total_sec"],
            "silence": True,
        })

        print(f"\n=== [PART 1: 본 공연 SHOWCASE] 총 {score['total_pieces']}편 / 약 {score['estimated_total_sec']}초 ===")
        print(f"비주얼 창 열기 → http://127.0.0.1:{self.http_port}/visuals.html (브라우저에서 F키로 전체화면)")
        print("▶ 브라우저 화면의 [BEGIN PERFORMANCE] 버튼을 클릭하면 공연이 시작됩니다.")

        await self._wait_for_start_trigger()

        for p_idx, piece in enumerate(score["pieces"], start=1):
            print(f"\n{'='*60}")
            print(f"▶ [{p_idx}/{score['total_pieces']}] {piece['title']} — {piece['author']}")
            print(f"   Macro DNA: Mode={piece['macro']['music']['mode']} | BPM={piece['macro']['music']['bpm']}")
            print(f"{'='*60}")

            await self.send_piece_header(piece["title"], piece["author"], piece["macro"])
            await asyncio.sleep(2.8)

            total_sents = len(piece["sentences"])
            for idx, s in enumerate(piece["sentences"], start=1):
                if not auto_play:
                    prompt = f"\n[다음 문장 대기] \"{s['text'][:65]}...\" (Enter / s:페이드아웃 / q:종료) >> "
                    cmd = (await asyncio.to_thread(input, prompt)).strip().lower()
                    if cmd == "q":
                        await self.send_fade_out(3.0)
                        await asyncio.sleep(3.2)
                        await self.send_show_end()
                        return
                    if cmd == "s":
                        await self.send_fade_out(3.5)
                        continue

                await self.send_sentence_frame(
                    s["text"],
                    s["scene"],
                    s["prosody"],
                    s["music"],
                    s.get("progress", 0.0),
                    s.get("act", 1),
                    idx,
                    total_sents,
                    image=s.get("image"),
                    plate_label=s.get("plate_label"),
                    plate_subtitle=s.get("plate_subtitle"),
                )
                print(
                    f"  • ({s['duration_sec']:4.1f}s) \"{s['text'][:65]}...\"\n"
                    f"    → Mode={s['music']['mode']} Chord={self.midi.current_harmony.get('chord')} "
                    f"BPM={s['music']['bpm']}"
                )

                if auto_play:
                    await asyncio.sleep(s["duration_sec"])

            fade_sec = float(piece.get("pause_after_sec", 7.0))
            print(f"\n--- [{piece['title']}] 긴 여운 페이드아웃 ({fade_sec}초) ---")
            await self.send_fade_out(fade_sec)
            await asyncio.sleep(fade_sec + 0.6)

        await self.send_show_end()
        print("\n=== 본 공연 종료 ('The End' 표시 중 — Ctrl+C로 서버 종료) ===")
        # 브라우저에서 'The End' 화면이 유지되도록 대기
        await asyncio.Event().wait()

    async def run_live_demo(self, device: str):
        print(f"\n비주얼 창 열기 → http://127.0.0.1:{self.http_port}/visuals.html (브라우저에서 F키로 전체화면)")
        nlp = await asyncio.to_thread(LiterarySoundEngine, device)

        self.midi.set_silence(True)

        print("\n=== [PART 2: LIVE DEMO 모드] ===")
        print("첫 영어 문장을 입력하면 연주가 시작됩니다.")
        print("명령어: /test (사운드 점검 화음) | /s (부드러운 페이드아웃) | /q (종료)\n")

        await self.broadcast({
            "type": "piece",
            "title": "LIVE INTERACTIVE DEMO",
            "author": "Awaiting First Sentence...",
            "scene": self.midi.scene,
            "prosody": self.midi.prosody,
            "music": {"mode": self.midi.mode, "bpm": self.midi.bpm, "instruments": self.midi.target_inst},
            "silence": True,
        })

        while True:
            line = (await asyncio.to_thread(input, "\nLive Sentence > ")).strip()
            if not line:
                continue
            if line == "/q":
                await self.send_fade_out(3.0)
                await asyncio.sleep(3.2)
                await self.send_show_end()
                break
            if line == "/s":
                await self.send_fade_out(3.5)
                print("→ FADE OUT (3.5s)")
                continue
            if line == "/test":
                self.midi.play_test_chord()
                continue

            t0 = time.perf_counter()
            if not self.midi.silence and not self.midi.fading_out:
                self.midi.trigger_pre_accent()
            await self.broadcast({"type": "pre_text", "text": line, "silence": False})

            res = await asyncio.to_thread(nlp.analyze_unit, line)
            ms = (time.perf_counter() - t0) * 1000

            if self.midi.silence or self.midi.fading_out:
                self.midi.set_silence(False)
            self.midi.update_sentence(res["scene"], res["prosody"], res["music"])
            live_music = {
                **res["music"],
                "chord": self.midi.current_harmony.get("chord", ""),
            }
            await self.broadcast({
                "type": "sentence",
                "text": line,
                "scene": res["scene"],
                "prosody": res["prosody"],
                "music": live_music,
                "silence": False,
            })

            active_inst = {k: v for k, v in res["music"]["instruments"].items() if v > 0}
            print(
                f"  [추론 {ms:5.1f}ms] Mode={res['music']['mode']:10s} Chord={live_music['chord']:8s} BPM={res['music']['bpm']:5.1f}\n"
                f"    Scene : Warm={res['scene']['warmth']:.2f} Lum={res['scene']['luminosity']:.2f} "
                f"Space={res['scene']['spaciousness']:.2f} Tens={res['scene']['tension']:.2f}\n"
                f"    Active: {active_inst}"
            )


async def main():
    parser = argparse.ArgumentParser(description="Literary AV Anthology Conductor (MIDI + Web Visual)")
    parser.add_argument("--mode", choices=["show", "cue", "live"], default="show")
    parser.add_argument("--score", default="output/showcase_score.json")
    parser.add_argument("--midi-port", default="IAC")
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto", "mps"])
    args = parser.parse_args()

    start_http_server(8000)
    conductor = AVShowConductor(midi_port=args.midi_port)
    midi_task = asyncio.create_task(conductor.midi.run())

    async with websockets.serve(conductor.ws_handler, "127.0.0.1", conductor.ws_port):
        try:
            if args.mode == "show":
                await conductor.run_showcase(args.score, auto_play=True)
            elif args.mode == "cue":
                await conductor.run_showcase(args.score, auto_play=False)
            else:
                await conductor.run_live_demo(args.device)
        finally:
            conductor.midi.close()
            midi_task.cancel()


if __name__ == "__main__":
    asyncio.run(main())