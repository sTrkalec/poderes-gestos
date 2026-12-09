// Camera "Poderes Gestos" para o Google Meet (docs/adr/0006).
//
// Roda DENTRO da pagina (world MAIN), antes do codigo do Meet, e troca duas
// funcoes do navegador:
//   - enumerateDevices: a lista de cameras ganha a "Poderes Gestos";
//   - getUserMedia: quando o Meet pede essa camera, em vez de abrir uma webcam
//     a gente desenha o video do app (MJPEG em 127.0.0.1:8765/stream) numa tela
//     invisivel (canvas) e entrega o video dessa tela. O microfone segue o real.
// Qualquer outro pedido (camera real, so microfone) passa direto, sem mudanca.
(() => {
  "use strict";

  const ID = "poderes-gestos-camera";
  const NOME = "Poderes Gestos";
  const BASE = "http://127.0.0.1:8765";
  const FPS = 30;
  const LOG = "[Poderes Gestos]";

  const md = navigator.mediaDevices;
  if (!md || !md.getUserMedia || !md.enumerateDevices) return;
  const enumerarOriginal = md.enumerateDevices.bind(md);
  const pedirOriginal = md.getUserMedia.bind(md);

  // ---------------------------------------------------------------- lista de cameras
  const capacidades = () => ({
    deviceId: ID, groupId: ID,
    width: { min: 160, max: 1920 }, height: { min: 120, max: 1080 },
    frameRate: { min: 1, max: FPS }, facingMode: ["user"],
  });

  function dispositivoFalso() {
    // Herda de InputDeviceInfo para passar em checagens "instanceof" do site.
    const proto = window.InputDeviceInfo ? InputDeviceInfo.prototype : Object.prototype;
    const d = Object.create(proto);
    const valores = { deviceId: ID, groupId: ID, kind: "videoinput", label: NOME };
    for (const [k, v] of Object.entries(valores)) {
      Object.defineProperty(d, k, { value: v, enumerable: true });
    }
    d.getCapabilities = capacidades;
    d.toJSON = () => ({ ...valores });
    return d;
  }

  md.enumerateDevices = async function enumerateDevices() {
    const lista = await enumerarOriginal();
    return [...lista, dispositivoFalso()];
  };

  // ---------------------------------------------------------------- pedido de camera
  function querNossaCamera(video) {
    if (!video || typeof video !== "object") return false;
    const ids = (v) => (v == null ? [] : Array.isArray(v) ? v : [v]);
    const d = video.deviceId;
    const pedidos = typeof d === "object" && d !== null && !Array.isArray(d)
      ? [...ids(d.exact), ...ids(d.ideal)]
      : ids(d);
    return pedidos.includes(ID);
  }

  function criarVideo(pedido) {
    const larguraPedida = numero(pedido.width) || 1280;
    const alturaPedida = numero(pedido.height) || 720;
    const tela = document.createElement("canvas");
    tela.width = larguraPedida;
    tela.height = alturaPedida;
    const ctx = tela.getContext("2d");

    // O navegador mostra MJPEG direto numa <img>; "anonymous" + CORS do app
    // deixam a gente copiar os pixels para o canvas.
    let img = null;
    let ok = false;
    let proximaTentativa = 0;
    function conectar() {
      img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => { ok = true; };
      img.onerror = () => {
        if (ok || proximaTentativa === 0) console.warn(LOG, "sem vídeo do app em", BASE);
        ok = false;
        proximaTentativa = Date.now() + 2000;      // tenta de novo em 2 s
      };
      img.src = `${BASE}/stream?t=${Date.now()}`;
    }
    conectar();

    function desenhar() {
      if (ok && img.naturalWidth) {
        if (tela.width !== img.naturalWidth || tela.height !== img.naturalHeight) {
          tela.width = img.naturalWidth;
          tela.height = img.naturalHeight;
        }
        ctx.drawImage(img, 0, 0);
        return;
      }
      if (!ok && proximaTentativa && Date.now() > proximaTentativa) {
        proximaTentativa = 0;
        conectar();
      }
      avisoAppDesligado(ctx, tela);
    }
    const relogio = setInterval(desenhar, 1000 / FPS);
    desenhar();

    // Se o app fecha, a <img> nao avisa (fica no ultimo quadro). Entao, a cada
    // segundo, olhamos /status: sem resposta ou numero parado por 3 s = app fora.
    let ultimoQuadro = -1;
    let desdeQuando = Date.now();
    async function vigiar() {
      let quadro = null;
      try {
        const r = await fetch(`${BASE}/status`, { cache: "no-store" });
        quadro = (await r.json()).quadro;
      } catch (_) { /* app fora do ar */ }
      if (quadro !== null && quadro !== ultimoQuadro) {
        ultimoQuadro = quadro;
        desdeQuando = Date.now();
        if (!ok && !proximaTentativa) proximaTentativa = Date.now();   // voltou: reconecta ja
      } else if (ok && Date.now() - desdeQuando > 3000) {
        console.warn(LOG, "o app parou de mandar vídeo");
        ok = false;
        img.onerror = null;
        img.src = "";
        proximaTentativa = Date.now() + 1000;
      }
    }
    const vigia = setInterval(vigiar, 1000);

    const trilha = tela.captureStream(FPS).getVideoTracks()[0];
    // Para o site, a trilha se apresenta como a camera "Poderes Gestos".
    const configOriginal = trilha.getSettings.bind(trilha);
    Object.defineProperty(trilha, "label", { value: NOME });
    trilha.getSettings = () => ({ ...configOriginal(), deviceId: ID, groupId: ID,
                                  width: tela.width, height: tela.height, frameRate: FPS });
    trilha.getCapabilities = capacidades;

    const pararOriginal = trilha.stop.bind(trilha);
    let parado = false;
    function liberar() {
      if (parado) return;
      parado = true;
      clearInterval(relogio);
      clearInterval(vigia);
      if (img) { img.onerror = null; img.src = ""; }   // fecha a conexao com o app
    }
    trilha.stop = () => { liberar(); pararOriginal(); };
    trilha.addEventListener("ended", liberar);
    return trilha;
  }

  function avisoAppDesligado(ctx, tela) {
    const w = tela.width, h = tela.height;
    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#eee";
    ctx.textAlign = "center";
    ctx.font = `${Math.round(h / 16)}px system-ui, sans-serif`;
    ctx.fillText("Poderes Gestos: app desligado", w / 2, h / 2 - h / 24);
    ctx.font = `${Math.round(h / 24)}px system-ui, sans-serif`;
    ctx.fillText("Abra o app e aperte N", w / 2, h / 2 + h / 18);
  }

  function numero(v) {
    if (typeof v === "number") return v;
    if (v && typeof v === "object") return v.exact || v.ideal || v.max || 0;
    return 0;
  }

  md.getUserMedia = async function getUserMedia(pedido) {
    if (!pedido || !querNossaCamera(pedido.video)) return pedirOriginal(pedido);
    const saida = new MediaStream([criarVideo(pedido.video)]);
    if (pedido.audio) {
      const som = await pedirOriginal({ audio: pedido.audio });
      som.getAudioTracks().forEach((t) => saida.addTrack(t));
    }
    console.info(LOG, "câmera entregue ao site");
    return saida;
  };
})();
