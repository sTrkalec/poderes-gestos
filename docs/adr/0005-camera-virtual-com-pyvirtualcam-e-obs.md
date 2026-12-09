# 0005. Câmera virtual com pyvirtualcam e a câmera do OBS

- Status: aceito
- Data: 2026-12-09
- Decisores: Gabriel

## Contexto

O Gabriel quer usar os poderes em chamadas de vídeo (Meet, Zoom, Discord). Os
sites só enxergam câmeras do sistema, então o app precisa aparecer como uma
webcam. No macOS, criar uma câmera exige uma extensão de sistema assinada, que
um app pessoal em Python não tem como instalar sozinho.

## Opções consideradas

1. **pyvirtualcam + OBS Virtual Camera**: biblioteca pequena e mantida (0.15.0),
   já prevista no pedido original; no macOS escreve na câmera do OBS 30+, que
   tem a extensão assinada. Custa instalar o OBS uma vez e permitir a extensão.
2. **Escrever uma extensão de câmera própria (CoreMediaIO)**: sem OBS, mas
   exige Swift, conta de desenvolvedor Apple e assinatura. Fora do escopo.
3. **Transmitir a janela (compartilhar tela)**: funciona sem instalar nada,
   mas não aparece como câmera e mostra a janela inteira.

## Decisão

Opção 1, aprovada pelo Gabriel em 09/12/2026. O app abre a câmera só quando o
usuário pede (tecla `V` ou `--camera-virtual`) e, se o OBS faltar, mostra um
aviso com o que instalar em vez de quebrar.

## Consequências

- Positivas: funciona em qualquer site de vídeo; no Windows e Linux a mesma
  biblioteca usa OBS ou v4l2loopback, o que ajuda o executável da etapa 4.
- Negativas: depende do OBS 30+ instalado e da extensão permitida no macOS.
- A imagem sai desespelhada (como uma webcam comum); se alguém preferir
  espelhada, `CameraVirtual(desespelhar=False)`.
