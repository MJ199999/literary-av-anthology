import json
from collections import Counter
from pathlib import Path
from midi_engine import INST_KEYS, analyze_chord_and_tensions


def run_audit(score_path: str = "output/showcase_score.json"):
    data = json.loads(Path(score_path).read_text(encoding="utf-8"))
    short_names = {
        "ch1_pad_strings": "Str",
        "ch2_felt_piano": "Pno",
        "ch3_marimba_bright": "Harp",
        "ch4_harp_glass": "Cel",
        "ch5_reese_bass": "Cello",
        "ch6_dark_pulse": "Timp",
    }

    for piece in data["pieces"]:
        sents = piece["sentences"]
        n = len(sents)
        mode_counts = Counter()
        chord_counts = Counter()
        tension_type_counts = Counter()
        inst_active_counts = Counter()
        bpms = []
        tension_sent_count = 0

        print(f"\n{'='*92}")
        print(f"📊 음악적 다양성 & 화성/텐션 분석 리포트: {piece['title']} (총 {n}문장 / {data['estimated_total_sec']}초)")
        print(f"{'='*92}\n")
        print(f"{'No':>2} | {'Act':>3} | {'Mode':<10} | {'Chord':<11} | {'Triad + Tensions':<30} | {'BPM':>5} | {'Active Inst'}")
        print("-" * 92)

        for idx, s in enumerate(sents):
            mode = s["music"]["mode"]
            bpm = s["music"]["bpm"]
            v = analyze_chord_and_tensions(mode, s["prosody"], s["scene"], idx % 4)

            mode_counts[mode] += 1
            chord_counts[v["chord"]] += 1
            bpms.append(bpm)
            if v["tension_notes"]:
                tension_sent_count += 1
                for tn in v["tension_notes"]:
                    tension_type_counts[tn.split("(")[1].rstrip(")")] += 1

            active = []
            for k in INST_KEYS:
                w = s["music"]["instruments"].get(k, 0.0)
                if w > 0.15:
                    inst_active_counts[short_names[k]] += 1
                    active.append(f"{short_names[k]}({w:.2f})")

            notes_str = "-".join(v["triad"])
            if v["tension_notes"]:
                notes_str += f" + {', '.join(v['tension_notes'])}"

            print(
                f"{idx+1:2d} |  {s.get('act', 1):2d} | {mode:<10} | {v['chord']:<11} | "
                f"{notes_str:<30} | {bpm:5.1f} | {', '.join(active)}"
            )

        print(f"\n{'='*92}")
        print("🎼 전체 음악적 다양성 요약 (Musical Diversity Summary)")
        print(f"{'='*92}")
        print(f"• 선법(Mode) 분포 ({len(mode_counts)}종): " + ", ".join(f"{m} {c}회({c*100//n}%)" for m, c in mode_counts.most_common()))
        print(f"• 고유 코드 종류: 총 {len(chord_counts)}개 화음 순환 (상위: {', '.join(f'{c}({cnt}회)' for c, cnt in chord_counts.most_common(5))})")
        print(f"• 텐션음(7th/9th/11th) 활용률: 전체 {n}문장 중 {tension_sent_count}문장 ({tension_sent_count*100//n}%) | 세부: {dict(tension_type_counts)}")
        print(f"• 템포(BPM) 다이내믹 범위: 최저 {min(bpms):.1f} BPM ↔ 최고 {max(bpms):.1f} BPM (진폭 {max(bpms)-min(bpms):.1f} BPM)")
        print("• 악기별 편성 참여율: " + ", ".join(f"{inst} {cnt*100//n}%" for inst, cnt in inst_active_counts.most_common()))


if __name__ == "__main__":
    run_audit()