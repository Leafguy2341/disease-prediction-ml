"""Start the existing, integrity-checked local API with file-based configuration."""
import argparse
import json
import os
from pathlib import Path


def load_app_config(config_path: Path):
    """Load configuration from JSON file and set environment variables."""
    if not config_path.is_file():
        return {}
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[Warning] Failed to parse {config_path}: {e}")
        return {}

    chat = config.get("chat", {})
    if chat.get("mode"):
        os.environ["DISEASE_CHAT_MODE"] = str(chat["mode"])
    if chat.get("provider"):
        os.environ["DISEASE_LLM_PROVIDER"] = str(chat["provider"])
    if chat.get("model"):
        os.environ["DISEASE_LLM_MODEL"] = str(chat["model"])
    if chat.get("api_key"):
        provider = chat.get("provider", "openai").lower()
        key_var = f"{provider.upper()}_API_KEY"
        os.environ[key_var] = str(chat["api_key"])
    if chat.get("live_enabled"):
        provider = chat.get("provider", "openai").lower()
        live_var = f"DISEASE_{provider.upper()}_LIVE"
        os.environ[live_var] = "1"

    ml = config.get("ml_model", {})
    if ml.get("model_id"):
        os.environ["DISEASE_DEFAULT_MODEL_ID"] = str(ml["model_id"])

    return config


def main():
    root = Path(__file__).resolve().parent
    config_file = root / "configs/app_config.json"
    config = load_app_config(config_file)

    server_cfg = config.get("server", {})
    default_port = server_cfg.get("port", 8000)
    default_host = server_cfg.get("host", "127.0.0.1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=default_port)
    parser.add_argument('--host', type=str, default=default_host)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')

    os.environ.setdefault('DISEASE_API_STORAGE_ROOT', str(root))

    chat_mode = os.environ.get("DISEASE_CHAT_MODE", "offline")
    llm_provider = os.environ.get("DISEASE_LLM_PROVIDER", "none")
    llm_model = os.environ.get("DISEASE_LLM_MODEL", "none")
    print("=" * 60)
    print(f" Disease Prediction Service Starting")
    print(f" Storage Root : {os.environ['DISEASE_API_STORAGE_ROOT']}")
    print(f" Chat Mode    : {chat_mode}")
    print(f" LLM Provider : {llm_provider} ({llm_model})")
    print(f" URL          : http://{args.host}:{args.port}/")
    print("=" * 60)

    import uvicorn
    uvicorn.run('app.backend.main:app', host=args.host, port=args.port,
                workers=1, reload=False)


if __name__ == '__main__':
    main()
