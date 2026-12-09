"""Laco principal: camera -> deteccao -> gestos -> efeitos -> tela.

Estados da tela:
- ``menu``: escolher/testar poderes e opcoes.
- ``tutorial``: passo a passo ilustrado de um gesto ("Como fazer").
- ``captura``: contagem para a pessoa sair do quadro e captura do fundo limpo.
- ``jogo``: camera espelhada com os poderes ativos.
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera
from .camera_virtual import CameraVirtual
from .transmissao_local import TransmissaoLocal
from .config import Config
from .contexto import Contexto
from .fumaca import Fumaca
from .fundo import Fundo
from .gestos.gerenciador import Gerenciador
from .maos import EstadoMaos
from .particulas import Particulas
from .poderes import descobrir
from .som import Som, tom
from .ui.hud import desenhar_debug, desenhar_guia, desenhar_hud
from .ui.menu import Menu, painel
from .ui.texto import escrever

JANELA = "Poderes por Gestos"
RESOLUCOES = {"alta": (1280, 720), "baixa": (960, 540)}
CONTAGEM = 3.0          # segundos para sair do quadro
CAPTURA = 1.2           # segundos acumulando o fundo


class FonteSintetica:
    """Fonte de imagem sem camera (para autoteste): um 'quarto' com ruido."""

    def __init__(self, w=1280, h=720):
        rng = np.random.default_rng(0)
        y, x = np.mgrid[0:h, 0:w]
        base = np.stack([60 + 80 * x / w, 70 + 60 * y / h, 90 + 40 * (1 - x / w)], -1)
        for _ in range(12):
            cx, cy, r = rng.integers(0, w), rng.integers(0, h), rng.integers(30, 160)
            base[(x - cx) ** 2 + (y - cy) ** 2 < r * r] *= rng.uniform(0.6, 1.4)
        self.base = np.clip(base, 0, 255).astype(np.uint8)
        self.n = 0
        self.aberta = True

    def ler(self, ultimo=-1, espera=0):
        self.n += 1
        ruido = np.random.default_rng(self.n).integers(-4, 5, self.base.shape, dtype=np.int16)
        return np.clip(self.base.astype(np.int16) + ruido, 0, 255).astype(np.uint8), self.n

    def fechar(self):
        pass


class FonteVideo:
    def __init__(self, caminho):
        self.cap = cv2.VideoCapture(str(caminho))
        self.aberta = self.cap.isOpened()
        self.n = 0

    def ler(self, ultimo=-1, espera=0):
        ok, q = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, q = self.cap.read()
        self.n += 1
        # o video ja deve estar "como a camera" (nao espelhado); o app espelha
        return (q if ok else None), self.n

    def fechar(self):
        self.cap.release()


class App:
    def __init__(self, args):
        self.args = args
        self.camvirt = CameraVirtual()
        self.camvirt_ao_abrir = False    # --camera-virtual: liga no 1o quadro (sabe o tamanho)
        self.transmissao = TransmissaoLocal()   # camera pelo navegador (extensao do Chrome)
        self.cfg = Config.carregar()
        if args.camera is not None:
            self.cfg.camera = args.camera
        self.janela = not args.autoteste
        print("[app] carregando modelos do MediaPipe...")
        from .visao import Visao          # import tardio: carregar o MediaPipe demora
        self.visao = Visao()
        self.som = Som(ligado=self.cfg.som and not args.autoteste)
        self.particulas = Particulas(self.cfg.qualidade)
        self.fundo = Fundo()
        w, h = RESOLUCOES.get(self.cfg.qualidade, RESOLUCOES["alta"])
        self.fumaca = Fumaca(w, h, self.cfg.qualidade)
        self.ctx = Contexto(self.visao, self.particulas, self.fundo, self.som,
                            fumaca=self.fumaca, qualidade=self.cfg.qualidade)
        self.poderes = [cls() for cls in descobrir()]
        self.ger = Gerenciador(self.poderes)
        # desenhos caros (sprites) sao gerados em segundo plano enquanto o menu aparece
        threading.Thread(target=lambda: [p.preparar() for p in self.poderes], daemon=True).start()
        self.ger.habilitados = {p.id for p in self.poderes} - set(self.cfg.desligados)
        self._maos_ant: list[np.ndarray] = []
        self.menu = Menu()
        self.estado = "menu"
        self.debug = False
        # tela limpa por padrao (sem nome de poder, FPS nem textos); G liga o guia, D o debug.
        # "Testar" no menu liga o guia para aprender o gesto.
        self.guia = False
        self.foco: str | None = None          # poder mostrado no guia/tutorial
        self.aviso: tuple[str, float] | None = None
        self.teste_pendente: tuple[str, float] | None = None
        self.t0 = time.monotonic()
        self._fps = 0.0
        self._ultimo_q = -1
        self._ult_t = 0.0
        self._quadros = 0
        if args.video:
            self.fonte = FonteVideo(args.video)
        elif args.autoteste:
            self.fonte = FonteSintetica()
        else:
            self.fonte = Camera(self.cfg.camera)
        if not self.fonte.aberta:
            raise SystemExit(
                f"Nao consegui abrir a camera {self.cfg.camera}. Tente --camera 1, feche outros "
                "apps que usam a webcam e, no macOS, libere a camera para o Terminal em "
                "Ajustes do Sistema > Privacidade e Seguranca > Camera.")

    # ------------------------------------------------------------ utilidades
    def avisar(self, texto: str, segundos: float = 3.0):
        self.aviso = (texto, self.agora() + segundos)
        print(f"[app] {texto}")

    def agora(self) -> float:
        if self.args.autoteste:                 # tempo simulado: 30 quadros/s
            return self._quadros / 30.0
        return time.monotonic() - self.t0

    def _aviso_atual(self):
        if self.aviso and self.agora() < self.aviso[1]:
            return self.aviso[0]
        return None

    def ler_quadro(self) -> np.ndarray | None:
        q, self._ultimo_q = self.fonte.ler(self._ultimo_q)
        if q is None:
            return None
        q = cv2.flip(q, 1)                      # espelho: a pessoa se ve como num espelho
        w, h = RESOLUCOES.get(self.cfg.qualidade, RESOLUCOES["alta"])
        if q.shape[1] != w or q.shape[0] != h:
            q = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA)
        return q

    # ------------------------------------------------------------ acoes
    def mudar_qualidade(self):
        self.cfg.qualidade = "baixa" if self.cfg.qualidade == "alta" else "alta"
        self.particulas.definir_qualidade(self.cfg.qualidade)
        self.ctx.qualidade = self.cfg.qualidade
        self.fumaca.configurar(*RESOLUCOES[self.cfg.qualidade], self.cfg.qualidade)
        self.fundo.placa = None                 # resolucao mudou: precisa recapturar
        self.cfg.salvar()

    def alternar(self, pid: str):
        if pid in self.ger.habilitados:
            self.ger.habilitados.discard(pid)
            p = self.ger.por_id(pid)
            if p and p.ativo:
                p.desativar(self.ctx)
        else:
            self.ger.habilitados.add(pid)
        self.cfg.desligados = sorted({p.id for p in self.poderes} - self.ger.habilitados)
        self.cfg.salvar()

    def iniciar_jogo(self):
        if self.fundo.pronto:
            self.estado = "jogo"
        else:
            self.iniciar_captura()

    def iniciar_captura(self):
        self.estado = "captura"
        self.t_captura = self.agora()
        self.fundo.iniciar_captura()
        self._bip = -1

    def testar(self, pid: str):
        self.foco = pid
        self.guia = True
        self.ger.habilitados.add(pid)
        self.teste_pendente = (pid, 0.0)
        self.iniciar_jogo()
        if self.estado == "jogo":
            self.teste_pendente = (pid, self.agora() + 0.6)

    def processar_acao(self, acao, arg) -> bool:
        if acao == "sair":
            return False
        if acao == "iniciar":
            self.iniciar_jogo()
        elif acao == "alternar":
            self.alternar(arg)
        elif acao == "testar":
            self.testar(arg)
        elif acao == "selecionar":
            self.menu.selecionado = arg
        elif acao == "como_fazer":
            self.menu.selecionado = arg
            self.foco = arg
            self.estado = "tutorial"
        elif acao == "voltar":
            self.estado = "menu"
        elif acao == "qualidade":
            self.mudar_qualidade()
        elif acao == "som":
            self.cfg.som = not self.cfg.som
            self.som.ligado = self.cfg.som
            self.cfg.salvar()
        elif acao == "fundo":
            self.iniciar_captura()
        return True

    def tecla(self, k: int) -> bool:
        if k in (ord("q"), ord("Q"), 27):
            return False
        if k in (ord("m"), ord("M")):
            self.estado = "menu"
            self.ger.desligar_todos(self.ctx)
            self.particulas.limpar()
            self.fumaca.limpar()
        elif k in (ord("d"), ord("D")):
            self.debug = not self.debug
        elif k in (ord("g"), ord("G")):
            self.guia = not self.guia
        elif k in (ord("v"), ord("V")):
            self.alternar_camera_virtual()
        elif k in (ord("n"), ord("N")):
            self.alternar_transmissao()
        elif self.estado == "tutorial" and k in (8, 127):
            self.estado = "menu"
        elif k in (ord("r"), ord("R")):
            self.iniciar_captura()
        elif self.estado in ("menu", "tutorial") and k in (13, 10, 32):
            self.iniciar_jogo()
        elif self.estado == "captura" and k in (ord("s"), ord("S"), 32):
            self.estado = "jogo"           # pular a captura
            if not self.fundo.pronto:
                self.avisar("Sem fundo capturado: os efeitos de sumir vão borrar. Tecla R captura.")
        elif self.estado == "menu" and ord("0") <= k <= ord("9"):
            i = 9 if k == ord("0") else k - ord("1")
            if i < len(self.poderes):
                self.alternar(self.poderes[i].id)
        return True

    # ------------------------------------------------------------ camera virtual
    def alternar_camera_virtual(self):
        if self.camvirt.ativa:
            self.camvirt.desligar()
            self.avisar("Câmera virtual desligada.", 3)
            return
        img = getattr(self, "ultima_saida", None)
        w, h = (img.shape[1], img.shape[0]) if img is not None else (1280, 720)
        if self.camvirt.ligar(w, h, 30):
            self.avisar("Câmera virtual LIGADA: no Meet/Zoom/Discord escolha "
                        "\"OBS Virtual Camera\". Tecla V desliga.", 6)
        else:
            self.avisar(self.camvirt.erro or "Não deu para ligar a câmera virtual.", 8)

    def alternar_transmissao(self):
        """Liga/desliga o servidor local que a extensao do Chrome le (docs/adr/0006)."""
        if self.transmissao.ativa:
            self.transmissao.desligar()
            self.avisar("Câmera do navegador desligada.", 3)
        elif self.transmissao.ligar():
            print(f"[transmissao local] no ar em {self.transmissao.endereco}")
            self.avisar("Câmera do navegador LIGADA: no Meet escolha \"Poderes Gestos\". "
                        "Tecla N desliga.", 6)
        else:
            self.avisar(self.transmissao.erro or "Não deu para ligar a câmera do navegador.", 8)

    # ------------------------------------------------------------ quadros
    def quadro_menu(self, img):
        for acao, arg in self.menu.acoes():
            if not self.processar_acao(acao, arg):
                return False
        opcoes = {"qualidade": self.cfg.qualidade, "som": self.cfg.som,
                  "aviso": self._aviso_atual()}
        self.menu.desenhar(img, self.poderes, self.ger.habilitados, opcoes, self.agora())
        return True

    def quadro_tutorial(self, img):
        for acao, arg in self.menu.acoes():
            if not self.processar_acao(acao, arg):
                return False
        if self.estado == "tutorial":
            p = self.ger.por_id(self.foco) or self.poderes[0]
            self.menu.desenhar_tutorial(img, p, self.agora())
        return True

    def poder_em_foco(self):
        p = self.ger.por_id(self.foco) if self.foco else None
        if p is None or p.id not in self.ger.habilitados:
            p = next((q for q in self.poderes if q.id in self.ger.habilitados), None)
        return p

    def quadro_captura(self, img):
        dt = self.agora() - self.t_captura
        h, w = img.shape[:2]
        s = w / 1280
        if dt < CONTAGEM:
            n = int(CONTAGEM - dt) + 1
            if n != self._bip:
                self._bip = n
                self.som.tocar(f"bip{n}", lambda: tom(880, 880, 0.12, 0.05), 0.4)
            painel(img, w // 2 - int(380 * s), int(40 * s), int(760 * s), int(110 * s), 0.75)
            escrever(img, "Saia do enquadramento para capturar o fundo", (w // 2, int(52 * s)),
                     int(26 * s), (255, 255, 255), ancora="centro")
            escrever(img, "(S ou Espaço pula)", (w // 2, int(92 * s)), int(17 * s),
                     (200, 200, 200), ancora="centro")
            escrever(img, str(n), (w // 2, h // 2 - int(80 * s)), int(150 * s), (120, 220, 255),
                     ancora="centro")
        elif dt < CONTAGEM + CAPTURA:
            self.fundo.acumular(img)
            painel(img, w // 2 - int(200 * s), h // 2 - int(40 * s), int(400 * s), int(80 * s), 0.7)
            escrever(img, "Capturando...", (w // 2, h // 2 - int(20 * s)), int(32 * s),
                     (120, 255, 160), ancora="centro")
        else:
            self.fundo.concluir_captura()
            self.som.tocar("bip_ok", lambda: tom(660, 1320, 0.25, 0.1), 0.4)
            self.avisar("Fundo capturado! Volte para a frente da câmera.")
            self.estado = "jogo"
            if self.teste_pendente:
                self.teste_pendente = (self.teste_pendente[0], self.agora() + 1.5)
        return True

    def quadro_jogo(self, img, t, dt):
        t_ms = int(t * 1000)
        maos = self.visao.maos(img, t_ms)
        est = EstadoMaos(maos, t, img.shape[1], img.shape[0])
        if any(p.usa_malha and p.id in self.ger.habilitados for p in self.poderes):
            est.rosto = self.visao.malha(img, t_ms)   # so paga a malha se algum poder usa
        frame = img.copy()
        self.ctx.novo_quadro(frame, est, t, dt, t_ms)
        if self.teste_pendente and t >= self.teste_pendente[1] > 0:
            p = self.ger.por_id(self.teste_pendente[0])
            self.teste_pendente = None
            if p:
                self.ger.disparar(p, self.ctx, forcar=True)
                self.avisar(f"Teste: {p.nome}. Agora tente o gesto!", 4)
        self.ger.atualizar(self.ctx)
        ativos = self.ger.ativos
        precisa_mascara = any(p.usa_mascara for p in ativos)
        if self.fundo.pronto and (precisa_mascara or self._quadros % 6 == 0):
            self.fundo.atualizar(frame, self.ctx.mascara_apagar())
        for p in ativos:
            p.desenhar_corpo(img, self.ctx)
        self.interagir_com_fumaca(maos, dt)
        self.fumaca.passo(dt)
        self.fumaca.desenhar(img)
        self.particulas.passo(dt)
        self.particulas.desenhar(img)
        for p in ativos:
            p.desenhar(img, self.ctx)
        return img

    def interagir_com_fumaca(self, maos, dt):
        """Maos em movimento empurram a fumaca (a velocidade da mao vira forca no fluido)."""
        centros = [m.centro_palma for m in maos]
        if self.fumaca.ativa:
            for m, c in zip(maos, centros):
                if not self._maos_ant:
                    break
                ant = min(self._maos_ant, key=lambda a: float(np.linalg.norm(a - c)))
                vel = (c - ant) / max(dt, 1e-3)
                if 120 < float(np.linalg.norm(vel)) < 6000:      # ignora troca de mao/pulo
                    self.fumaca.empurrar(c[0], c[1], m.escala * 1.3, vel[0], vel[1])
        self._maos_ant = centros

    # ------------------------------------------------------------ laco
    def rodar(self):
        if self.janela:
            cv2.namedWindow(JANELA, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(JANELA, self.menu.ao_mouse)
        try:
            while True:
                if not self._passo():
                    break
        finally:
            self.fechar()

    def _passo(self) -> bool:
        img = self.ler_quadro()
        if img is None:
            return not (hasattr(self.fonte, "aberta") and not self.fonte.aberta)
        self._quadros += 1
        t = self.agora()
        dt = min(0.1, max(1e-3, t - self._ult_t)) if self._ult_t else 1 / 30
        self._ult_t = t
        inicio = time.perf_counter()
        continuar = True
        saida = img
        # fora do jogo a chamada ve so a camera limpa (sem menu nem tutorial por cima)
        transmitindo = self.camvirt.ativa or self.transmissao.ativa
        limpo = img.copy() if transmitindo and self.estado != "jogo" else None
        if self.estado == "menu":
            continuar = self.quadro_menu(img)
        elif self.estado == "tutorial":
            continuar = self.quadro_tutorial(img)
        elif self.estado == "captura":
            continuar = self.quadro_captura(img)
        else:
            saida = self.quadro_jogo(img, t, dt)
        self.ultima_saida = saida                       # o que vai para a camera virtual
        if self.camvirt_ao_abrir:
            self.camvirt_ao_abrir = False
            self.alternar_camera_virtual()
        if self.camvirt.ativa:
            self.camvirt.enviar(saida if limpo is None else limpo)
            if not self.camvirt.ativa and self.camvirt.erro:
                self.avisar(self.camvirt.erro, 8)
        if self.transmissao.ativa:
            self.transmissao.enviar(saida if limpo is None else limpo)
        tela = saida
        if self.estado == "jogo":
            tela = saida.copy()
            s = tela.shape[1] / 1280
            if self.debug:
                desenhar_debug(tela, self.ctx, self.ger, s)
            foco = self.poder_em_foco()
            if self.guia and foco is not None:
                desenhar_guia(tela, self.ctx, foco, s)
            desenhar_hud(tela, self.ctx, self.ger, self._fps, self._aviso_atual(), s,
                         limpo=not (self.guia or self.debug))
        self.ultima_tela = tela
        gasto = time.perf_counter() - inicio
        self.tempo_proc = gasto
        if not self.args.autoteste:
            inst = 1.0 / max(dt, 1e-3)
            self._fps = inst if self._fps == 0 else self._fps * 0.9 + inst * 0.1
        if self.janela:
            cv2.imshow(JANELA, tela)
            k = cv2.waitKey(1) & 0xFF
            if k != 255 and not self.tecla(k):
                return False
            try:
                if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False
        return continuar

    def fechar(self):
        self.camvirt.desligar()
        self.transmissao.desligar()
        self.cfg.salvar()
        self.fonte.fechar()
        self.visao.fechar()
        self.som.fechar()
        if self.janela:
            cv2.destroyAllWindows()


def autoteste(app: App, saida: Path):
    """Roda sem janela: menu, captura de fundo e cada poder disparado a forca.

    Mede o tempo de processamento por quadro e salva prints em ``saida``.
    """
    saida.mkdir(parents=True, exist_ok=True)
    tempos = {}

    def rodar(n, rotulo):
        ts = []
        for _ in range(n):
            app._passo()
            ts.append(app.tempo_proc)
        tempos[rotulo] = ts
        cv2.imwrite(str(saida / f"{rotulo}.jpg"), app.ultima_tela)

    rodar(5, "menu")
    app.processar_acao("como_fazer", app.poderes[0].id)
    rodar(3, "tutorial")
    app.estado = "menu"
    app.iniciar_captura()
    rodar(int((CONTAGEM + CAPTURA) * 30) + 2, "captura")
    app.debug = True
    rodar(20, "jogo_vazio")
    for p in app.poderes:
        app.ger.desligar_todos(app.ctx)
        app.particulas.limpar()
        app.fumaca.limpar()
        app.ger.disparar(p, app.ctx, forcar=True)
        for k in range(3):
            rodar(8, f"poder_{p.id}_{k}")
    print("\nTempo de processamento por quadro (sem a espera da camera):")
    for rot, ts in tempos.items():
        ms = 1000 * float(np.median(ts))
        print(f"  {rot:32s} mediana {ms:6.1f} ms  (~{1000 / max(ms, 0.1):5.0f} FPS)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Poderes por gestos na webcam")
    ap.add_argument("--camera", type=int, default=None, help="indice da webcam (padrao 0)")
    ap.add_argument("--video", help="usar um arquivo de video no lugar da webcam")
    ap.add_argument("--autoteste", metavar="PASTA",
                    help="roda sem janela, dispara cada poder e salva prints na PASTA")
    ap.add_argument("--qualidade", choices=["alta", "baixa"])
    ap.add_argument("--camera-virtual", action="store_true",
                    help="ja abre mandando a imagem para a camera virtual do OBS (Meet, Zoom...)")
    ap.add_argument("--camera-navegador", action="store_true",
                    help="ja abre mandando a imagem para a extensao do Chrome (camera \"Poderes Gestos\")")
    args = ap.parse_args(argv)
    app = App(args)
    if args.qualidade and args.qualidade != app.cfg.qualidade:
        app.mudar_qualidade()
    if getattr(args, "camera_virtual", False) and not args.autoteste:
        app.camvirt_ao_abrir = True
    if getattr(args, "camera_navegador", False) and not args.autoteste:
        app.alternar_transmissao()
    if args.autoteste:
        try:
            autoteste(app, Path(args.autoteste))
        finally:
            app.fechar()
    else:
        app.rodar()
