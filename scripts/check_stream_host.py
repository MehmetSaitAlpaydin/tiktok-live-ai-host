"""Opt-in local model/voice smoke test; never connects to a TikTok stream."""

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from llm_client import LLMMixin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--voice', action='store_true')
    parser.add_argument('--output', default=str(ROOT / 'logs' / 'stream_host_check.json'))
    args = parser.parse_args()
    host = LLMMixin()
    host.cards = {1: SimpleNamespace(user_id='test-viewer')}
    host.history = []
    host._persona_cache = []
    host._persona_mtime = 0
    host.model_name = args.model
    host.model_call_lock = threading.Lock()
    host.model_busy = threading.Event()
    host.event_queue = queue.Queue()
    host._maybe_prewarm_voice = lambda: None
    host._build_search_context = lambda *args: []
    host._warm_ollama_model()
    records = []
    for prompt in (
        'Selam Ajdar, bugün enerjin nasıl?',
        'Benim adım Ece, yarın matematik sınavım var.',
        'Adım neydi ve yarın ne yapacaktım?',
        'Kalbinsin kim?',
        'İki artı iki kaç eder?',
    ):
        started = time.monotonic()
        reply = host._ask_ollama(1, 'Ece', prompt)
        record = {'prompt': prompt, 'reply': reply,
                  'seconds': round(time.monotonic() - started, 2)}
        records.append(record)
        print(json.dumps(record), flush=True)
        host.history.append({'user_id': 'test-viewer', 'user_label': 'Ece',
                             'prompt': prompt, 'reply': reply})
    report = {'model': args.model, 'conversations': records}
    if args.voice:
        import soundfile as sf
        from audio_manager import AudioMixin
        voice = AudioMixin()
        voice.ajdar_engine = None
        voice.ajdar_engine_lock = threading.Lock()
        path = voice._synthesize_ajdar('Ece. ' + records[0]['reply'], {'speed': 1.05})
        try:
            samples, rate = sf.read(path)
            if len(samples) < rate or abs(samples).max() < 0.001:
                raise RuntimeError('Voice output is too short or silent')
            report['voice_seconds'] = round(len(samples) / rate, 2)
            print('Voice passed:', report['voice_seconds'], 'seconds', flush=True)
        finally:
            Path(path).unlink(missing_ok=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Report:', output)


if __name__ == '__main__':
    main()
