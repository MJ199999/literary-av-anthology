import json
from pathlib import Path
import numpy as np
from literary_nlp import LiterarySoundEngine, split_sentences
from midi_engine import analyze_chord_and_tensions

# 전체 진행 속도 배율 (1.0 = 약 4분 15초 / 0.8 = 약 3분 25초)
PACE_MULTIPLIER = 1.0


def estimate_reading_duration(word_count: int, lyricism: float, rubato: float) -> float:
    base_sec = 1.6 + (word_count * 0.17)
    poetic_breath = (lyricism * 0.9) + (rubato * 0.7)
    raw_dur = (base_sec + poetic_breath) * PACE_MULTIPLIER
    return round(min(max(raw_dur, 2.4), 12.5), 2)


def compile_showcase(
    input_path: str = "data/anthology.json",
    output_path: str = "output/showcase_score.json",
    device: str = "auto",
):
    pieces = json.loads(Path(input_path).read_text(encoding="utf-8"))
    engine = LiterarySoundEngine(device_preference=device)

    compiled_pieces = []
    total_duration = 0.0

    for piece in pieces:
        print(f"\n[Compile] 분석 중: {piece['title']} ({piece['author']})")

        sentences = split_sentences(piece["text"])
        n_sent = len(sentences)
        if n_sent == 0:
            continue

        raw_results = [engine.analyze_unit(sent) for sent in sentences]

        # 1. 수동 막 분할(act_starts)이 있으면 적용, 없으면 기존 자동 균등 분할
        custom_starts = piece.get("act_starts")
        if custom_starts:
            starts = sorted({int(s) for s in custom_starts if 1 <= int(s) <= n_sent})
            if not starts or starts[0] != 1:
                starts.insert(0, 1)
            act_ranges = [
                (starts[i] - 1, (starts[i + 1] - 1) if i + 1 < len(starts) else n_sent)
                for i in range(len(starts))
            ]
        else:
            if n_sent >= 24:
                num_acts = 6
            elif n_sent >= 8:
                num_acts = 4
            else:
                num_acts = 1
            act_size = max(1, int(np.ceil(n_sent / num_acts)))
            act_ranges = [
                (i * act_size, min((i + 1) * act_size, n_sent))
                for i in range(num_acts)
                if i * act_size < n_sent
            ]

        # 2. 각 막에 속한 문장들의 NLP 분석 결과를 평균내어 대표 선법(Mode) 결정
        act_modes = []
        sent_to_act = {}
        for act_idx, (start_i, end_i) in enumerate(act_ranges):
            chunk = raw_results[start_i:end_i]
            avg_scene = {
                k: float(np.mean([r["scene"][k] for r in chunk]))
                for k in chunk[0]["scene"]
            }
            avg_prosody = {
                k: float(np.mean([r["prosody"][k] for r in chunk]))
                for k in chunk[0]["prosody"]
            }
            act_dna = engine.derive_music_dna(avg_scene, avg_prosody)
            act_modes.append(act_dna["mode"])
            for i in range(start_i, end_i):
                sent_to_act[i] = act_idx
            print(f"  [Act {act_idx + 1}] 문장 {start_i + 1}~{end_i} | 기준 선법(Mode): {act_dna['mode']}")

        # 3. 수동 이미지 큐 맵 로드 (문장 번호 1-based 키: "1", "4", "9" 등)
        raw_cues = piece.get("image_cues", {})
        current_image = None
        current_label = None
        current_subtitle = None

        first_cue = raw_cues.get("1")
        if isinstance(first_cue, str):
            current_image = first_cue
        elif isinstance(first_cue, dict):
            current_image = first_cue.get("file")
            current_label = first_cue.get("label")
            current_subtitle = first_cue.get("subtitle")

        macro_result = {
            "scene": raw_results[0]["scene"],
            "prosody": raw_results[0]["prosody"],
            "image": current_image,
            "plate_label": current_label,
            "plate_subtitle": current_subtitle,
            "music": {
                **raw_results[0]["music"],
                "mode": act_modes[0],
            },
        }

        sentence_events = []
        for idx, (sent, res) in enumerate(zip(sentences, raw_results)):
            sent_num = idx + 1
            cue = raw_cues.get(str(sent_num))
            if isinstance(cue, str):
                current_image = cue
                current_label = f"PLATE {sent_num}"
                current_subtitle = None
            elif isinstance(cue, dict):
                if cue.get("file"):
                    current_image = cue["file"]
                if "label" in cue:
                    current_label = cue["label"]
                if "subtitle" in cue:
                    current_subtitle = cue["subtitle"]

            act_idx = sent_to_act[idx]
            cohesive_mode = act_modes[act_idx]
            harmony_info = analyze_chord_and_tensions(cohesive_mode, res["prosody"], res["scene"], 0)
            music_data = {
                **res["music"],
                "mode": cohesive_mode,
                "chord": harmony_info["chord"],
                "tensions": harmony_info["tensions"],
            }

            dur = estimate_reading_duration(
                res["prosody"]["word_count"],
                res["scene"]["lyricism"],
                res["prosody"]["rubato"],
            )
            progress = round(sent_num / n_sent, 3)

            event = {
                "index": idx,
                "act": act_idx + 1,
                "progress": progress,
                "text": sent,
                "duration_sec": dur,
                "scene": res["scene"],
                "prosody": res["prosody"],
                "music": music_data,
            }
            if current_image:
                event["image"] = current_image
            if current_label:
                event["plate_label"] = current_label
            if current_subtitle:
                event["plate_subtitle"] = current_subtitle

            sentence_events.append(event)
            total_duration += dur
            img_tag = f" | Img={current_image}" if current_image else ""
            print(
                f"  [{sent_num:2d}/{n_sent}] Act{act_idx+1} ({dur:4.1f}s) "
                f"Mode={cohesive_mode:10s} BPM={music_data['bpm']:5.1f}{img_tag} | \"{sent[:42]}...\""
            )

        pause_after = float(piece.get("pause_after_sec", 7.0))
        total_duration += pause_after

        compiled_pieces.append({
            "id": piece["id"],
            "title": piece["title"],
            "author": piece["author"],
            "pause_after_sec": pause_after,
            "macro": macro_result,
            "sentences": sentence_events,
        })

    score = {
        "total_pieces": len(compiled_pieces),
        "estimated_total_sec": round(total_duration, 1),
        "pieces": compiled_pieces,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(score, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] 본 공연 스코어 생성 완료 → {output_path} (예상 러닝타임: {round(total_duration, 1)}초 / 약 {round(total_duration/60, 1)}분)")


if __name__ == "__main__":
    compile_showcase()