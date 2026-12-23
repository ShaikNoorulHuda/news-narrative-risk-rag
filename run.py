"""NarrativeIQ entry point: sanity checks then launch the Streamlit dashboard."""

import os
import subprocess
import sys

import requests
from dotenv import load_dotenv

BANNER = r"""
 _   _                      _   _           ___ ___
| \ | | __ _ _ __ _ __ __ _| |_(_)_   _____|_ _/ _ \
|  \| |/ _` | '__| '__/ _` | __| \ \ / / _ \| | | | |
| |\  | (_| | |  | | | (_| | |_| |\ V /  __/| | |_| |
|_| \_|\__,_|_|  |_|  \__,_|\__|_| \_/ \___|___\__\_\

NarrativeIQ — Corporate Narrative Intelligence Platform
"""


def main() -> None:
    """Run environment checks and launch the dashboard."""
    print(BANNER)
    load_dotenv()

    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    try:
        requests.get(f"{host}/api/tags", timeout=3)
        print(f"Ollama detected at {host} (model: {model}) — RAG Q&A enabled.")
    except requests.RequestException:
        print(f"WARNING: Ollama not reachable at {host}. RAG Q&A will be disabled.")

    os.makedirs(os.path.join("data", "cache"), exist_ok=True)
    os.makedirs(os.path.join("data", "sample"), exist_ok=True)

    print("Starting Streamlit dashboard...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"])


if __name__ == "__main__":
    main()
