"""Reconhecimento de gestos: poses estaticas, gatilhos (segurar, combo, movimento) e gerenciador."""
from .gatilhos import Condicao, Gatilho, Movimento, Segurar, Sequencia, circulo, golpe_rapido, varredura
from .poses import POSES, ativas, pose

__all__ = ["Condicao", "Gatilho", "Movimento", "Segurar", "Sequencia", "circulo", "golpe_rapido",
           "varredura", "POSES", "ativas", "pose"]
