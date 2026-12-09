"""Sons gerados por codigo (com opcao de trocar por arquivos .wav).

Cada poder pode chamar ``som.tocar("nome", gerador)``. Se existir
``assets/sounds/<nome>.wav`` ele e usado; senao o ``gerador`` (funcao que
devolve um array numpy mono float -1..1) cria o som na hora.

A mixagem e feita num stream continuo do ``sounddevice`` (que ja vem como
dependencia do MediaPipe), assim varios sons tocam ao mesmo tempo.
Se nao houver saida de audio, tudo vira silencio sem erro.
"""
from __future__ import annotations

import threading
import wave
from typing import Callable

import numpy as np

from .caminhos import recurso

TAXA = 44100


class Som:
    def __init__(self, ligado: bool = True):
        self.ligado = ligado
        self._cache: dict[str, np.ndarray] = {}
        # [buffer, posicao, volume, nome, em_loop, queda_por_bloco]
        self._tocando: list[list] = []
        self._lock = threading.Lock()
        self._stream = None
        try:
            import sounddevice as sd
            self._stream = sd.OutputStream(samplerate=TAXA, channels=1, dtype="float32",
                                           callback=self._callback, blocksize=512)
            self._stream.start()
        except Exception as e:                   # sem placa de som, sem PortAudio...
            print(f"[som] audio indisponivel: {e}")
            self._stream = None

    def _callback(self, saida, frames, _tempo, _status):
        mix = np.zeros(frames, np.float32)
        with self._lock:
            vivos = []
            for item in self._tocando:
                buf, pos, vol, _nome, loop, queda = item
                if loop:                                  # da a volta no fim do buffer
                    idx = (pos + np.arange(frames)) % len(buf)
                    mix += buf[idx] * vol
                else:
                    parte = buf[pos:pos + frames]
                    mix[:len(parte)] += parte * vol
                item[1] = pos + frames
                if loop:
                    item[1] %= len(buf)
                if queda:                                 # parando com fade
                    item[2] = vol - queda
                    if item[2] <= 0:
                        continue
                if loop or item[1] < len(buf):
                    vivos.append(item)
            self._tocando = vivos
        saida[:, 0] = np.tanh(mix)

    def _carregar(self, nome: str, gerador: Callable[[], np.ndarray] | None):
        if nome in self._cache:
            return self._cache[nome]
        arq = recurso("assets", "sounds", f"{nome}.wav")
        buf = None
        if arq.exists():
            try:
                buf = _ler_wav(str(arq))
            except Exception as e:
                print(f"[som] nao consegui ler {arq.name}: {e}")
        if buf is None and gerador is not None:
            buf = gerador().astype(np.float32)
        if buf is not None:
            self._cache[nome] = buf
        return buf

    def tocar(self, nome: str, gerador: Callable[[], np.ndarray] | None = None,
              volume: float = 0.6):
        if not self.ligado or self._stream is None:
            return
        buf = self._carregar(nome, gerador)
        if buf is None:
            return
        with self._lock:
            self._tocando.append([buf, 0, volume, nome, False, 0.0])

    def tocar_loop(self, nome: str, gerador: Callable[[], np.ndarray] | None = None,
                   volume: float = 0.5):
        """Toca sem parar (o fim emenda no comeco) ate ``parar(nome)``. Nao duplica."""
        if not self.ligado or self._stream is None:
            return
        buf = self._carregar(nome, gerador)
        if buf is None:
            return
        with self._lock:
            if any(it[3] == nome and it[4] and not it[5] for it in self._tocando):
                return
            self._tocando.append([buf, 0, volume, nome, True, 0.0])

    def parar(self, nome: str, fade: float = 0.2):
        """Para um som (em loop ou nao) abaixando o volume em ``fade`` segundos."""
        blocos = max(1.0, fade * TAXA / 512)
        with self._lock:
            for it in self._tocando:
                if it[3] == nome and not it[5]:
                    it[5] = it[2] / blocos

    @staticmethod
    def tem_arquivo(nome: str) -> bool:
        """True se ``assets/sounds/<nome>.wav`` existe (som trazido pelo usuario)."""
        return recurso("assets", "sounds", f"{nome}.wav").exists()

    def fechar(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass


def _ler_wav(caminho: str) -> np.ndarray:
    with wave.open(caminho, "rb") as w:
        n, canais, larg, taxa = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        dados = w.readframes(n)
    tipo = {1: np.uint8, 2: np.int16, 4: np.int32}[larg]
    a = np.frombuffer(dados, dtype=tipo).astype(np.float32)
    if larg == 1:
        a = (a - 128) / 128
    else:
        a /= float(2 ** (8 * larg - 1))
    if canais > 1:
        a = a.reshape(-1, canais).mean(axis=1)
    if taxa != TAXA:
        x = np.linspace(0, len(a) - 1, int(len(a) * TAXA / taxa))
        a = np.interp(x, np.arange(len(a)), a).astype(np.float32)
    return a


# ---------------------------------------------------------------- geradores
def _env(n: int, ataque: float, queda: float) -> np.ndarray:
    t = np.arange(n) / TAXA
    return np.minimum(1, t / max(ataque, 1e-4)) * np.exp(-t / max(queda, 1e-4))


def ruido_filtrado(duracao: float, corte: float, ataque=0.01, queda=0.3,
                   varredura: float = 0.0, semente: int = 0) -> np.ndarray:
    """Ruido passa-baixa (sopro, fumaca, fogo). ``varredura`` desloca o corte no tempo."""
    n = int(duracao * TAXA)
    r = np.random.default_rng(semente).normal(0, 1, n).astype(np.float32)
    saida = np.empty(n, np.float32)
    acc = 0.0
    cortes = corte * (1 + varredura * np.linspace(0, 1, n))
    alfas = 1 - np.exp(-2 * np.pi * cortes / TAXA)
    # filtro de 1 polo em blocos (rapido o bastante e sem dependencias)
    for i in range(0, n, 256):
        a = float(alfas[i])
        bloco = r[i:i + 256]
        for j, x in enumerate(bloco):
            acc += a * (x - acc)
            saida[i + j] = acc
    saida /= np.max(np.abs(saida)) + 1e-6
    return saida * _env(n, ataque, queda)


def tom(freq_ini: float, freq_fim: float, duracao: float, queda: float = 0.3,
        forma: str = "seno") -> np.ndarray:
    n = int(duracao * TAXA)
    f = np.linspace(freq_ini, freq_fim, n)
    fase = 2 * np.pi * np.cumsum(f) / TAXA
    onda = np.sin(fase) if forma == "seno" else np.sign(np.sin(fase)) * 0.5
    return (onda * _env(n, 0.005, queda)).astype(np.float32)


def _passa_banda(x: np.ndarray, centro_ini: float, centro_fim: float, q: float = 1.2) -> np.ndarray:
    """Filtro passa-banda (biquad) com centro variando no tempo, em blocos de 64 amostras."""
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    n = len(x)
    for i in range(0, n, 64):
        f = centro_ini + (centro_fim - centro_ini) * (i / n)
        w0 = 2 * np.pi * f / TAXA
        alfa = np.sin(w0) / (2 * q)
        b0, b2 = alfa, -alfa
        a0, a1, a2 = 1 + alfa, -2 * np.cos(w0), 1 - alfa
        b0, b2, a1, a2 = b0 / a0, b2 / a0, a1 / a0, a2 / a0
        for j in range(i, min(n, i + 64)):
            xn = x[j]
            yn = b0 * xn + b2 * x2 - a1 * y1 - a2 * y2
            x2, x1 = x1, xn
            y2, y1 = y1, yn
            y[j] = yn
    return y


def _eco(x: np.ndarray, duracao: float = 0.35, mistura: float = 0.25, semente: int = 9) -> np.ndarray:
    """Rastro de sala curto: convolucao com ruido que decai."""
    rng = np.random.default_rng(semente)
    n = int(duracao * TAXA)
    t = np.arange(n) / TAXA
    ir = rng.normal(0, 1, n) * np.exp(-t / (duracao / 5))
    ir[0] = 0
    molhado = np.concatenate([np.convolve(x, ir), [0.0]])[:len(x) + n]
    seco = np.concatenate([x, np.zeros(n)])
    molhado /= np.max(np.abs(molhado)) + 1e-9
    return seco + molhado * mistura * np.max(np.abs(x))


def puf_ninja(semente: int = 2) -> np.ndarray:
    """"PUF!" de ninja: estouro curto e agudo de ar/fumaca.

    Camadas: (1) "pop" inicial (senoide caindo de 1,4 kHz a 250 Hz em 40 ms),
    (2) chiado brilhante: ruido passa-banda descendo de 3,2 kHz a 700 Hz,
    ataque de 4 ms e queda rapida, (3) baque grave curto (130 -> 60 Hz),
    (4) eco curto de sala.
    """
    rng = np.random.default_rng(semente)
    dur = 0.5
    n = int(dur * TAXA)
    t = np.arange(n) / TAXA
    f_pop = 250 + 1150 * np.exp(-t / 0.012)
    pop = np.sin(2 * np.pi * np.cumsum(f_pop) / TAXA) * np.exp(-t / 0.035)
    chiado = _passa_banda(rng.normal(0, 1, n), 3200, 700, q=0.9)
    chiado /= np.max(np.abs(chiado)) + 1e-9
    chiado *= np.minimum(1, t / 0.004) * np.exp(-t / 0.11)
    f_baque = 60 + 70 * np.exp(-t / 0.05)
    baque = np.sin(2 * np.pi * np.cumsum(f_baque) / TAXA) * np.exp(-t / 0.09)
    s = 0.6 * pop + 1.0 * chiado + 0.3 * baque
    s = _eco(s, 0.3, 0.22)
    return (s / (np.max(np.abs(s)) + 1e-9) * 0.95).astype(np.float32)


def madeira(forca: float = 1.0, semente: int = 0) -> np.ndarray:
    """"KONK" de tronco oco batendo no chao (sintese modal, como bloco de madeira).

    Modos agudos e curtos (madeira oca/seca) + clique do impacto + baque do chao.
    """
    rng = np.random.default_rng(semente)
    dur = 0.45
    n = int(dur * TAXA)
    t = np.arange(n) / TAXA
    sinal = np.zeros(n)
    for f, queda, amp in ((340, 0.07, 1.0), (690, 0.04, 0.75), (1130, 0.025, 0.5),
                          (1720, 0.015, 0.3), (190, 0.1, 0.45)):
        f *= rng.uniform(0.97, 1.03)
        sinal += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / queda)
    clique = _passa_banda(rng.normal(0, 1, n), 2500, 2500, q=1.5) * np.exp(-t / 0.004)
    clique /= np.max(np.abs(clique)) + 1e-9
    baque = np.sin(2 * np.pi * 75 * t) * np.exp(-t / 0.06)
    s = sinal + 0.7 * clique + 0.5 * baque
    s = _eco(s, 0.25, 0.15, semente=semente + 3)
    return (s / (np.max(np.abs(s)) + 1e-9) * min(1.0, 0.45 + forca)).astype(np.float32)


def grasnar(semente: int = 0, crocitos: int = 2) -> np.ndarray:
    """"Cróá, cróá" de corvo: tom aspero (dente de serra com tremido) em duas formantes."""
    rng = np.random.default_rng(semente)
    partes = []
    for i in range(crocitos):
        dur = rng.uniform(0.22, 0.3)
        n = int(dur * TAXA)
        t = np.arange(n) / TAXA
        f0 = rng.uniform(430, 520) * (1 + 0.12 * np.exp(-t / 0.05)) * (1 - 0.15 * t / dur)
        f0 = f0 * (1 + 0.02 * rng.normal(0, 1, n).cumsum() / np.sqrt(np.arange(1, n + 1)))
        fase = 2 * np.pi * np.cumsum(f0) / TAXA
        serra = 2 * ((fase / (2 * np.pi)) % 1) - 1
        aspero = serra * (1 + 0.6 * np.sin(2 * np.pi * 70 * t)) + 0.35 * rng.normal(0, 1, n)
        voz = 0.8 * _passa_banda(aspero, 1250, 1100, q=3.0) + 0.5 * _passa_banda(aspero, 2600, 2400, q=4.0)
        env = np.minimum(1, t / 0.02) * np.clip((dur - t) / 0.08, 0, 1)
        partes.append(voz * env)
        partes.append(np.zeros(int(rng.uniform(0.09, 0.14) * TAXA)))
    s = np.concatenate(partes)
    s = _eco(s, 0.4, 0.3, semente=semente + 5)
    return (s / (np.max(np.abs(s)) + 1e-9) * 0.9).astype(np.float32)


def bater_asas(duracao: float = 1.8, batidas_por_s: float = 9.0, semente: int = 0) -> np.ndarray:
    """Revoada: rajadas curtas de ruido grave (asas batendo), varios passaros juntos."""
    rng = np.random.default_rng(semente)
    n = int(duracao * TAXA)
    s = np.zeros(n)
    k = 0.0
    while k < duracao - 0.08:
        i = int(k * TAXA)
        m = int(rng.uniform(0.04, 0.07) * TAXA)
        tt = np.arange(m) / TAXA
        burst = rng.normal(0, 1, m) * np.sin(np.pi * tt / tt[-1]) ** 2 * rng.uniform(0.5, 1.0)
        s[i:i + m] += burst[: n - i]
        k += rng.exponential(1 / batidas_por_s)
    s = _passa_banda(s, 700, 500, q=0.7)
    t = np.arange(n) / TAXA
    s *= np.minimum(1, t / 0.1) * np.clip((duracao - t) / 0.5, 0, 1)
    return (s / (np.max(np.abs(s)) + 1e-9) * 0.8).astype(np.float32)
