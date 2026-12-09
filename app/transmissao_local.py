"""Transmissao local: manda a imagem com os efeitos para a extensao do Chrome.

E o caminho da "camera pelo navegador" (docs/adr/0006): em vez de escrever numa
camera virtual do sistema (OBS), o app sobe um servidor HTTP que so escuta no
proprio Mac (127.0.0.1) e serve os quadros como MJPEG, isto e, um JPEG atras do
outro na mesma resposta (``multipart/x-mixed-replace``). A extensao do Chrome le
esse fluxo e o entrega ao site como se fosse uma webcam.

Enderecos:
- ``/stream``      fluxo MJPEG continuo (o que a extensao usa; da para abrir no Chrome)
- ``/quadro.jpg``  so o ultimo quadro
- ``/status``      JSON com tamanho e numero do quadro (a extensao usa para saber se o app esta no ar)

Seguranca: o servidor escuta so em 127.0.0.1, entao ninguem de fora do Mac
alcanca. A permissao CORS (que deixa um site LER os pixels) vai apenas para os
sites de ``ORIGENS_PERMITIDAS``; qualquer outro site nao consegue ler a imagem.

Igual a camera virtual, a imagem sai desespelhada (como uma webcam comum).
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

PORTA_PADRAO = 8765
ORIGENS_PERMITIDAS = ("https://meet.google.com",)
_FRONTEIRA = "quadro"


class _Servidor(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        """Aba fechada ou conexao derrubada pelo navegador e normal: nao vira erro no terminal."""
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class TransmissaoLocal:
    def __init__(self, porta: int = PORTA_PADRAO, qualidade_jpeg: int = 80,
                 desespelhar: bool = True):
        self.porta = porta
        self.qualidade_jpeg = qualidade_jpeg
        self.desespelhar = desespelhar
        self.erro: str | None = None
        self._servidor: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._quadro: np.ndarray | None = None      # ultimo quadro, ja desespelhado
        self._jpeg: bytes | None = None             # cache do JPEG do ultimo quadro
        self._numero = 0                            # sobe a cada quadro novo
        self._clientes = 0
        self._parando = False

    # ------------------------------------------------------------ estado
    @property
    def ativa(self) -> bool:
        return self._servidor is not None

    @property
    def endereco(self) -> str:
        return f"http://127.0.0.1:{self.porta}/stream"

    # ------------------------------------------------------------ ligar/desligar
    def ligar(self) -> bool:
        """Sobe o servidor numa thread. Em caso de erro devolve False e explica em ``erro``."""
        if self.ativa:
            return True
        self._parando = False
        try:
            servidor = _Servidor(("127.0.0.1", self.porta), _criar_handler(self))
        except OSError as e:                     # porta ocupada (outra copia do app aberta?)
            self.erro = (f"Não deu para abrir a porta {self.porta}: ela já está em uso. "
                         "Feche outra cópia do app e tente de novo.")
            print(f"[transmissao local] detalhe: {e}")
            return False
        self.porta = servidor.server_address[1]  # se pediu porta 0 (testes), guarda a sorteada
        self._servidor = servidor
        self._thread = threading.Thread(target=servidor.serve_forever,
                                        name="transmissao-local", daemon=True)
        self._thread.start()
        self.erro = None
        return True

    def desligar(self):
        if self._servidor is None:
            return
        with self._cond:
            self._parando = True
            self._cond.notify_all()              # acorda quem espera quadro para sair
        self._servidor.shutdown()
        self._servidor.server_close()
        self._servidor = None
        self._thread = None

    # ------------------------------------------------------------ quadros
    def enviar(self, quadro: np.ndarray):
        """Guarda o quadro mais novo. So codifica JPEG se alguem estiver assistindo."""
        if not self.ativa:
            return
        if self.desespelhar:
            quadro = cv2.flip(quadro, 1)
        else:
            quadro = quadro.copy()
        with self._cond:
            self._quadro = quadro
            self._jpeg = None
            self._numero += 1
            if self._clientes:
                self._jpeg = self._codificar(quadro)
            self._cond.notify_all()

    def _codificar(self, quadro: np.ndarray) -> bytes | None:
        ok, buf = cv2.imencode(".jpg", quadro, [cv2.IMWRITE_JPEG_QUALITY, self.qualidade_jpeg])
        return buf.tobytes() if ok else None

    def _jpeg_atual(self) -> tuple[int, bytes | None]:
        """Chamar com ``_cond`` travado."""
        if self._jpeg is None and self._quadro is not None:
            self._jpeg = self._codificar(self._quadro)
        return self._numero, self._jpeg

    def _status(self) -> dict:
        with self._cond:
            q = self._quadro
            return {"app": "poderes-gestos", "quadro": self._numero,
                    "largura": int(q.shape[1]) if q is not None else 0,
                    "altura": int(q.shape[0]) if q is not None else 0}


def _criar_handler(tx: TransmissaoLocal):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):          # sem uma linha no terminal por pedido
            pass

        def _cors(self):
            origem = self.headers.get("Origin")
            if origem in ORIGENS_PERMITIDAS:
                self.send_header("Access-Control-Allow-Origin", origem)
                self.send_header("Vary", "Origin")
                # pedido de site publico para localhost (Acesso a rede local do Chrome)
                self.send_header("Access-Control-Allow-Private-Network", "true")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            caminho = self.path.split("?", 1)[0]
            if caminho == "/stream":
                self._stream()
            elif caminho == "/quadro.jpg":
                with tx._cond:
                    _, jpeg = tx._jpeg_atual()
                if jpeg is None:
                    self._resposta(503, b"sem quadro ainda", "text/plain; charset=utf-8")
                else:
                    self._resposta(200, jpeg, "image/jpeg")
            elif caminho == "/status":
                self._resposta(200, json.dumps(tx._status()).encode(), "application/json")
            else:
                self._resposta(404, b"nao encontrado", "text/plain; charset=utf-8")

        def _resposta(self, codigo: int, corpo: bytes, tipo: str):
            self.send_response(codigo)
            self._cors()
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(corpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(corpo)

        def _stream(self):
            self.close_connection = True
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={_FRONTEIRA}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            visto = -1
            with tx._cond:
                tx._clientes += 1
            try:
                while True:
                    with tx._cond:
                        tx._cond.wait_for(lambda: tx._parando or tx._numero != visto, timeout=2)
                        if tx._parando:
                            return
                        if tx._numero == visto:
                            continue                # app parado: espera de novo
                        visto, jpeg = tx._jpeg_atual()
                    if jpeg is None:
                        continue
                    self.wfile.write(
                        f"--{_FRONTEIRA}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass                                # quem assistia fechou a aba
            finally:
                with tx._cond:
                    tx._clientes -= 1

    return Handler
