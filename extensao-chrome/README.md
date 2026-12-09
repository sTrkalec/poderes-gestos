# Extensão "Poderes Gestos - câmera"

Faz o Google Meet enxergar a câmera **Poderes Gestos**: o vídeo com os efeitos
que o app manda para `http://127.0.0.1:8765/stream` (tecla `N` no app). Não usa
câmera virtual nem OBS. Decisão em [docs/adr/0006](../docs/adr/).

## Instalar (uma vez)

1. No Chrome, abra `chrome://extensions`.
2. Ligue o **Modo do desenvolvedor** (canto superior direito).
3. Clique em **Carregar sem compactação** e escolha esta pasta
   (`poderes-gestos/extensao-chrome`).
4. Se o Meet já estava aberto, recarregue a aba.

Mudou algum arquivo daqui? Em `chrome://extensions`, clique no botão de
recarregar da extensão e recarregue a aba do Meet.

## Usar

1. Rode o app já transmitindo: `.venv/bin/python main.py --camera-navegador`
   (ou aperte `N` com o app aberto).
2. Abra o Meet. Na janela do Chrome "Permitir que meet.google.com use sua
   câmera e microfone?", clique em **Permitir** (a lista dessa janela é do
   sistema e nunca mostra a Poderes Gestos; isso é normal).
3. Na primeira vez o Chrome também pergunta se o Meet pode **acessar
   dispositivos da rede local**: clique em **Permitir**. É o acesso ao app no
   seu próprio Mac (127.0.0.1).
4. No seletor de câmera do Meet (prévia antes de entrar, ou Configurações →
   Vídeo), escolha **Poderes Gestos**.

Se o app estiver fechado, a câmera mostra "Poderes Gestos: app desligado". Ao
abrir o app (ou apertar `N`), o vídeo volta sozinho em poucos segundos.

## Como funciona

`camera.js` roda dentro da página do Meet (`world: MAIN`, antes do código do
site) e troca duas funções do navegador:

- `navigator.mediaDevices.enumerateDevices`: acrescenta a câmera "Poderes Gestos";
- `navigator.mediaDevices.getUserMedia`: quando o site pede essa câmera,
  desenha o MJPEG do app num `<canvas>` e entrega o vídeo dele
  (`canvas.captureStream`). O microfone continua o real. Qualquer outro pedido
  passa direto.

A cada segundo a extensão olha `/status`; se o app parar por 3 s, mostra o
aviso e tenta reconectar.

## Problemas

- **A câmera não aparece no seletor do Meet**: a extensão está ligada em
  `chrome://extensions`? Recarregou a aba depois de instalar?
- **Aparece "app desligado" com o app aberto**: aperte `N` no app; confira se
  `http://127.0.0.1:8765/stream` abre numa aba. Se abre, veja se o Meet tem
  permissão de rede local (cadeado na barra de endereço → Configurações do site).
- **Console do Meet** (Cmd+Opt+J): as mensagens da extensão começam com
  `[Poderes Gestos]`.
