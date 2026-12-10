import os
import re
import numpy as np
import torch
torch.set_num_threads(2)
from transformers import pipeline

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def split_sentences(text: str) -> list[str]:
    """영어 문학 문단을 문장 단위로 분할 (약어 및 따옴표 보존)"""
    cleaned = re.sub(r"\s+", " ", text.strip())
    pattern = (
        r'(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)'
        r'(?:(?<=[.!?])|(?<=[.!?]["”\'’]))\s+'
    )
    return [s.strip() for s in re.split(pattern, cleaned) if s.strip()]


class LiterarySoundEngine:
    # 7개 문학·장면·정서 축 (긍정·경쾌함 warmth 축 추가)
    SCENE_AXES = {
        "spaciousness": "vast open landscape, sea, sky, and boundless space",
        "claustrophobia": "confined, oppressive, labyrinthine, or suffocating interior",
        "luminosity": "radiant golden light, wonder, and crystalline clarity",
        "warmth": "cheerful warmth, playful joy, lightheartedness, and gentle humor",
        "tension": "unease, psychological dread, heaviness, or grim threat",
        "kinetic": "swift motion, sharp rhythmic action, turbulence, and urgency",
        "lyricism": "poetic stillness, quiet reflection, and delicate beauty",
    }

    PLOSIVES = set("ptkbdg")
    FLUIDS = set("lmnrswvf")

    def __init__(self, device_preference: str = "auto"):
        if device_preference == "auto":
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = 0
            else:
                self.device = -1
        elif device_preference == "cpu":
            self.device = -1
        else:
            self.device = device_preference

        print(f"[NLP] MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli 로딩 중... (Device: {self.device})")
        self.classifier = pipeline(
            "zero-shot-classification",
            model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            device=self.device,
        )
        self._label_texts = list(self.SCENE_AXES.values())
        self._text_to_key = {v: k for k, v in self.SCENE_AXES.items()}
        print("[NLP] 엔진 초기화 완료.")

    def analyze_prosody(self, text: str) -> dict:
        """문장 자체의 소리 질감(자음/모음)과 구문 호흡(리듬/길이) 추출 (<1ms)"""
        letters = re.findall(r"[a-z]", text.lower())
        words = re.findall(r"[A-Za-z']+", text.lower())

        n_letters = max(len(letters), 1)
        n_words = max(len(words), 1)

        plosive_ratio = sum(1 for c in letters if c in self.PLOSIVES) / n_letters
        fluid_ratio = sum(1 for c in letters if c in self.FLUIDS) / n_letters

        percussiveness = float(np.clip((plosive_ratio - 0.10) / 0.18, 0.0, 1.0))
        fluidity = float(np.clip((fluid_ratio - 0.24) / 0.22, 0.0, 1.0))

        breath = float(np.clip(n_words / 36.0, 0.0, 1.0))
        pauses = (
            text.count(",")
            + text.count(";") * 1.4
            + text.count(":") * 1.3
            + text.count("—") * 1.6
            + text.count("--") * 1.6
            + text.count("...") * 2.0
        )
        rubato = float(np.clip(pauses / max(n_words / 5.5, 1.0), 0.0, 1.0))

        avg_word_len = sum(len(w) for w in words) / n_words
        ttr = len(set(words)) / n_words
        complexity = float(np.clip(((avg_word_len - 3.5) / 3.5) * 0.65 + (ttr * 0.35), 0.0, 1.0))

        return {
            "percussiveness": round(percussiveness, 4),
            "fluidity": round(fluidity, 4),
            "breath": round(breath, 4),
            "rubato": round(rubato, 4),
            "complexity": round(complexity, 4),
            "word_count": n_words,
        }

    def analyze_scene(self, text: str) -> dict:
        """DeBERTa-v3 Zero-Shot NLI로 7개 장면·공간·정서 축 추론"""
        result = self.classifier(
            text,
            candidate_labels=self._label_texts,
            hypothesis_template="The literary atmosphere and imagery of this text conveys {}.",
            multi_label=True,
        )
        scores = {}
        for label_text, score in zip(result["labels"], result["scores"]):
            key = self._text_to_key[label_text]
            scores[key] = round(float(score), 4)
        return scores

    def derive_music_dna(self, scene: dict, prosody: dict) -> dict:
        """장면 벡터와 음운 특징을 종합해 선법(Mode), BPM, 6개 악기 오케스트레이션 산출"""
        w = scene["warmth"]
        lum = scene["luminosity"]
        spa = scene["spaciousness"]
        cla = scene["claustrophobia"]
        ten = scene["tension"]
        kin = scene["kinetic"]
        lyr = scene["lyricism"]

        # 밝음(온기+빛) vs 어두움(긴장+폐쇄감)의 상대적 균형 계산
        bright_score = (w * 0.55) + (lum * 0.45)
        dark_score = (ten * 0.55) + (cla * 0.45)
        balance = bright_score - dark_score

        # 1. 상대 균형 기반 선법(Mode) 결정
        if balance > 0.12:
            mode = "ionian" if w > lum else "lydian"
        elif balance < -0.22:
            # Locrian은 극단적 폐쇄감과 긴장이 동시에 압도적일 때만 제한적으로 사용
            if cla > 0.85 and ten > 0.85 and cla > spa + 0.25:
                mode = "locrian"
            else:
                mode = "phrygian"
        elif spa > 0.62 and ten > 0.52:
            mode = "whole_tone"
        elif lyr >= 0.54:
            mode = "dorian"
        else:
            mode = "aeolian"

        # 2. 템포(BPM)
        bpm = round(
            64.0
            + (kin * 32.0)
            + (w * 14.0)
            + (prosody["percussiveness"] * 12.0)
            - (lyr * 12.0)
            - (prosody["breath"] * 8.0),
            1,
        )
        bpm = float(np.clip(bpm, 56.0, 122.0))

        # 3. 6채널 악기 편성 원점수 계산
        raw_inst = {
            "ch1_pad_strings":    spa * 0.45 + lyr * 0.40 + prosody["fluidity"] * 0.25 - cla * 0.20,
            "ch2_felt_piano":     lyr * 0.42 + w * 0.25 + prosody["complexity"] * 0.25 + (1.0 - kin) * 0.15,
            "ch3_marimba_bright": w * 0.55 + lum * 0.25 + prosody["percussiveness"] * 0.22 - ten * 0.32,
            "ch4_harp_glass":     lum * 0.50 + spa * 0.30 + prosody["complexity"] * 0.25 - cla * 0.25,
            "ch5_reese_bass":     ten * 0.50 + cla * 0.48 - w * 0.45 - lum * 0.25,
            "ch6_dark_pulse":     ten * 0.42 + kin * 0.38 + prosody["percussiveness"] * 0.22 - w * 0.30,
        }

        clipped = {k: max(0.0, float(v)) for k, v in raw_inst.items()}
        ranked = sorted(clipped.items(), key=lambda x: x[1], reverse=True)
        top_keys = {k for k, val in ranked[:3] if val > 0.18}
        if not top_keys:
            top_keys = {ranked[0][0], ranked[1][0]}

        peak = max((clipped[k] for k in top_keys), default=0.5)
        boost = (0.72 / peak) if 0 < peak < 0.72 else 1.0

        instruments = {}
        for k, val in clipped.items():
            if k in top_keys:
                instruments[k] = round(float(np.clip(val * boost, 0.25, 1.0)), 3)
            elif k == "ch1_pad_strings":
                # Ch.1 스트링은 3위 밖이어도 최소 0.38의 은은한 화성 바탕을 유지해 끊김 방지
                instruments[k] = 0.38
            else:
                instruments[k] = 0.0

        return {
            "mode": mode,
            "bpm": bpm,
            "instruments": instruments,
        }

    def analyze_unit(self, text: str) -> dict:
        """문장 또는 문단 단위 전체 분석 패키지 반환"""
        prosody = self.analyze_prosody(text)
        scene = self.analyze_scene(text)
        music = self.derive_music_dna(scene, prosody)
        return {
            "scene": scene,
            "prosody": prosody,
            "music": music,
        }