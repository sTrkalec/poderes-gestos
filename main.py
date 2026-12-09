"""Ponto de entrada: ``python main.py`` (ou o executavel gerado pelo PyInstaller)."""
import os

# Silencia os logs de inicializacao do MediaPipe/LiteRT (precisa vir antes do import)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from app.principal import main  # noqa: E402

if __name__ == "__main__":
    main()
