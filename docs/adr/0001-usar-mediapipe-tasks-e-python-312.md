# 0001. Usar MediaPipe Tasks API com Python 3.12

- Status: aceito
- Data: 2026-12-08
- Decisores: Gabriel

## Contexto

O pedido era usar `mp.solutions` (legado) ou a Tasks API, conforme a versão
instalada. O MediaPipe atual (1.3.0) não tem mais `mp.solutions`. O Mac só
tinha o Python 3.9 do sistema, que não roda numpy 2.5 (pede ≥ 3.12) nem tem
wheel do pyvirtualcam.

## Opções consideradas

1. **Fixar um MediaPipe 0.10.x antigo com `mp.solutions`** - código mais curto
   e muito exemplo na internet; mas API descontinuada, sem correções, e
   prende numpy/Python antigos.
2. **MediaPipe 1.3 + Tasks API** - API mantida, modelos `.task`/`.tflite`
   explícitos (fácil de empacotar no executável); exige baixar 3 modelos.
3. **Python 3.12 vs 3.13** - as duas servem; 3.12 é a mais rodada com
   PyInstaller + MediaPipe + pyvirtualcam.

## Decisão

MediaPipe 1.3 com Tasks API em modo VIDEO, e Python 3.12 do Homebrew
(`brew install python@3.12`, aprovado pelo Gabriel em 08/12/2026). Para o
rosto, `FaceDetector` (BlazeFace, 6 pontos: olhos, nariz, boca, orelhas) em vez
do `FaceLandmarker` (478 pontos): é bem mais leve e basta para posicionar boca
e olhos.

## Consequências

- Positivas: API atual; modelos ficam em `models/` e vão dentro do executável.
- Negativas: três arquivos de modelo (~8 MB) a baixar/empacotar.
- Rever se algum poder precisar de pontos do rosto mais finos (trocar para
  `FaceLandmarker`).
