"""Preferencias salvas entre execucoes (poderes ligados, qualidade, som, camera virtual)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from .caminhos import pasta_dados


@dataclass
class Config:
    desligados: list[str] = field(default_factory=list)   # ids de poderes desligados
    qualidade: str = "alta"
    som: bool = True
    camera_virtual: bool = False
    camera: int = 0

    @classmethod
    def carregar(cls) -> "Config":
        arq = pasta_dados() / "config.json"
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
            campos = {k: v for k, v in dados.items() if k in cls.__dataclass_fields__}
            return cls(**campos)
        except (OSError, ValueError, TypeError):
            return cls()

    def salvar(self):
        try:
            (pasta_dados() / "config.json").write_text(
                json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            print(f"[config] nao consegui salvar: {e}")
