"""Build the full music post-production test workflow (API format) for one language.

ACE-Step 1.5 song -> Mel-Band RoFormer (kijai) -> MusicTools de-hiss -> RVC (TTS-Audio-Suite)
-> MusicTools compressor + reverb -> remix with instruments -> Music Fix -> save.
Every intermediate track is saved too, so each stage can be heard on its own.

Usage: python build_workflow.py en|ru workflows/2_pipeline_<lang>.json
"""
import json
import sys

STYLE = ("romantic era art song, Chopin nocturne style, solo grand piano, expressive rubato, "
         "flowing arpeggiated left hand, ornamented melody, intimate warm female vocal, "
         "gentle, wintry, New Year, 66 bpm")

LYRICS = {
    "en": """[Intro - solo piano nocturne, rubato]

[Verse 1 - soft female vocal]
In the dark museum halls the kiosks softly glow
Every heartbeat says "I'm alive", steady, sure and slow
Dasha's hands upon the keys, Chopin in the night
Code and music share one rhythm, every line is right

[Chorus - warmer, fuller]
Light the halls like a New Year tree
One button and the rooms wake up for me
Sleep now, alerts, let the bot rest
Dasha's on vacation, she has earned the best

[Verse 2]
Sentinel keeps the watch, the Player lights each screen
Updates land at midnight while the halls are still and clean
Her lizard warms beneath the lamp, the snow is falling slow
A green test suite is not a working program, she would know

[Bridge - quiet piano]
The bot once called her name a thousand times a day
Now only bells of midnight call her name this way

[Final Chorus]
Light the halls like a New Year tree
No red alerts in the year to be
Sleep now, alerts, let the bot rest
Happy New Year, Dasha, you have earned the best

[Outro - solo piano, ritardando]""",
    "ru": """[Intro - solo piano nocturne, rubato]

[Verse 1 - soft female vocal]
В тёмных залах музея экспонаты горят,
Каждый миг их сердце бьётся: «Я жив», — говорят.
Даша за роялем, ноктюрн Шопена звучит,
Код и музыка в такт, метроном не спешит.

[Chorus - warmer, fuller]
Зажигай локации, как ёлку в Новый год,
Только кнопку нажми — и объект оживёт.
Спите, алерты, бот, отдохни,
Даша в отпуске — тихие дни.

[Verse 2]
Sentinel не дремлет, плеер светит в ночи,
Обновления в полночь, пока музей молчит.
Ящерка греется под лампой у окна,
Зелёные тесты — не программа, знает она.

[Bridge - quiet piano]
Бот звал её по имени тысячу раз на дню,
А теперь лишь куранты позовут к огню.

[Final Chorus]
Зажигай локации, как ёлку в Новый год,
Пусть без красных алертов этот год пройдёт.
Спи, мониторинг, бот, отдохни,
С Новым годом, Даша, — светлые дни!

[Outro - solo piano, ritardando]""",
}

SECONDS = 120.0
SEED = 66


def build(lang: str) -> dict:
    p = f"music_pipeline/{lang}"
    return {
        # Generation (core)
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_step_1.5_turbo_aio.safetensors"}},
        "2": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
            "clip": ["1", 1], "tags": STYLE, "lyrics": LYRICS[lang], "seed": SEED, "bpm": 66,
            "duration": SECONDS, "timesignature": "4", "language": lang, "keyscale": "Eb major",
            "generate_audio_codes": True, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9,
            "top_k": 0, "min_p": 0.0}},
        "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
        "4": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": SECONDS, "batch_size": 1}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["5", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": SEED, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAudio", "inputs": {"audio": ["7", 0], "filename_prefix": f"{p}/1_song"}},
        # Separation (kijai/ComfyUI-MelBandRoFormer)
        "10": {"class_type": "MelBandRoFormerModelLoader", "inputs": {"model_name": "MelBandRoformer_fp16.safetensors"}},
        "11": {"class_type": "MelBandRoFormerSampler", "inputs": {"model": ["10", 0], "audio": ["7", 0]}},
        "12": {"class_type": "SaveAudio", "inputs": {"audio": ["11", 0], "filename_prefix": f"{p}/2_vocals"}},
        "13": {"class_type": "SaveAudio", "inputs": {"audio": ["11", 1], "filename_prefix": f"{p}/2_instruments"}},
        # Clean-up (jeankassio/ComfyUI_MusicTools)
        "20": {"class_type": "Music_NoiseRemove", "inputs": {"audio": ["11", 0], "mode": "Hiss Only", "intensity": 0.3}},
        # Voice conversion (diodiogod/TTS-Audio-Suite, RVC)
        "30": {"class_type": "RVCEngineNode", "inputs": {
            "pitch": 0, "index_ratio": 0.75, "consonant_protection": 0.25, "volume_envelope": 0.25,
            "hubert_model": "content-vec-best: Content Vec 768 (Recommended)", "output_sample_rate": 44100,
            "enable_custom_chunking": False, "device": "cuda"}},
        "31": {"class_type": "LoadRVCModelNode", "inputs": {
            "model": "Sayano.pth", "index_mode": "auto", "index_file": "", "auto_download": True}},
        "32": {"class_type": "UnifiedVoiceChangerNode", "inputs": {
            "TTS_engine": ["30", 0], "source_audio": ["20", 0], "narrator_target": ["31", 0],
            "refinement_passes": 1, "max_chunk_duration": 30, "chunk_method": "smart"}},
        "33": {"class_type": "SaveAudio", "inputs": {"audio": ["32", 0], "filename_prefix": f"{p}/3_vocals_rvc"}},
        # Mix (MusicTools)
        "40": {"class_type": "Music_Compressor", "inputs": {"audio": ["32", 0], "threshold": 0.5, "ratio": 3.0}},
        "41": {"class_type": "Music_Reverb", "inputs": {"audio": ["40", 0], "decay": 0.3}},
        "42": {"class_type": "Music_AudioMixer", "inputs": {"audio_1": ["11", 1], "audio_2": ["41", 0]}},
        "43": {"class_type": "Music_Fix", "inputs": {"audio": ["42", 0], "genre": "Classical / Solo Piano"}},
        "44": {"class_type": "SaveAudio", "inputs": {"audio": ["43", 0], "filename_prefix": f"{p}/4_final"}},
    }


if __name__ == "__main__":
    from pathlib import Path
    Path(sys.argv[2]).write_text(json.dumps(build(sys.argv[1]), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
