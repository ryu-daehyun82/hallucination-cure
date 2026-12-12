import argparse
import json
import sys

from .config import CureConfig, read_data
from .cure import Cure
from .gate import TruthGate
from .language import LanguageManager
from .sources import JsonFactSource


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hallucination-cure")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--kb", required=True)
    check.add_argument("--lang")
    check.add_argument("--mode", choices=read_data("defaults.json")["output_modes"])
    check.add_argument("--json", action="store_true")
    check.add_argument("--config")
    check.add_argument("text", nargs="?")
    stats = sub.add_parser("kb-stats")
    stats.add_argument("--kb", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "kb-stats":
            result = TruthGate(args.kb).get_stats()
            print(json.dumps(result, ensure_ascii=False))
            return 0
        config = CureConfig.from_file(args.config) if args.config else CureConfig.from_env()
        if args.mode:
            config.output_mode = args.mode
        languages = LanguageManager(config)
        source = JsonFactSource(args.kb, languages=languages, config=config)
        text = args.text if args.text is not None else sys.stdin.read()
        report = Cure([source], config=config, languages=languages).check(text, lang=args.lang)
        rendered = report.render()
        if args.json:
            print(json.dumps({**report.to_dict(), "rendered": rendered}, ensure_ascii=False))
        elif isinstance(rendered, dict):
            print(rendered["text"])
            print(rendered["annotated"])
            for result in report.claims:
                print("%s\t%s\t%s" % (result.verdict.value, result.claim.text, ",".join(result.reasons)))
        else:
            print(rendered)
        return 0
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
