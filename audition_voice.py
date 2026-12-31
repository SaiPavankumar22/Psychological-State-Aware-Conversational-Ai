"""Run locally with AZURE_TTS_KEY and AZURE_TTS_REGION set. Four billed syntheses."""
import argparse
from pathlib import Path

from backend.services.tts_azure import AVAILABLE_VOICES, DEFAULT_VOICE, TTSController, synthesize_azure_tts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voice', choices=AVAILABLE_VOICES, default=DEFAULT_VOICE)
    parser.add_argument('--dry-run', action='store_true', help='Print settings without contacting Azure')
    args = parser.parse_args()
    text = 'Tell me a little more about what happened. I’m listening.'
    for v, a, s in [(0, .1, .1), (-.45, .15, .4), (-.8, .8, .9), (.8, .8, .1)]:
        state = dict(valence=v, arousal=a, stress=s, clarity=.8)
        params = TTSController().compute(state, text, args.voice)
        print(args.voice, params)
        if not args.dry_run:
            wav = Path(synthesize_azure_tts(text, params, 'auditions', args.voice))
            print(wav.rename(wav.with_name(f"{args.voice}_{params['mode']}_{wav.name}")))


if __name__ == '__main__':
    main()
