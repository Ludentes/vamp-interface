#!/usr/bin/env bash
# Run the ReLyMe port with spaCy models (EN + RU). Usage: run_relyme.sh <args to relyme_score>
cd "$(dirname "$0")/../../../.." || exit 1
exec uv run --no-project --with spacy --with numpy --with pronouncing \
  --with "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
  --with "ru_core_news_sm @ https://github.com/explosion/spacy-models/releases/download/ru_core_news_sm-3.8.0/ru_core_news_sm-3.8.0-py3-none-any.whl" \
  python -m scripts.music_spec.relyme_score "$@"
