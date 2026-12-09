# 0003. Detectar sopro pelo microfone, e não pela câmera

- Status: descartado (08/12/2026)
- Data: 2026-12-08
- Decisores: Gabriel

## Contexto

O Gabriel quis soprar a fumaça. A câmera só vê a boca (BlazeFace dá um ponto
para ela), e "biquinho" é fácil de confundir com falar ou sorrir.

## Opções consideradas

1. **Câmera (formato da boca)** - sem permissão extra; exige o FaceLandmarker
   (mais pesado) e confunde com falar.
2. **Microfone** - sopro gera ruído largo e forte, fácil de separar da voz
   pela planura espectral; pede permissão de microfone.

## Decisão

Microfone (`app/microfone.py`), **desligado por padrão** e ligado pelo botão
"Sopro (mic)" do menu, porque pede permissão. A câmera continua dando a
posição da boca, de onde a fumaça é empurrada.

Ajuste em 08/12/2026: no primeiro teste real o sopro não foi reconhecido.
O sopro no microfone do notebook é mais "ronco" grave do que chiado branco,
então a planura mínima caiu de 0,35 para 0,18 e entrou um caminho "volume
forte" (sopro direto no microfone). Para o "s"/"f" da fala não virar sopro,
o chiado precisa durar 3 blocos seguidos (~0,2 s). Também entraram um
medidor na tela e o `--testar-mic`.

## Consequências

- Positivas: detecção confiável e barata (uma FFT de 1024 pontos por bloco).
- Negativas: ventilador ou vento no microfone podem parecer sopro; o piso de
  ruído é aprendido sozinho, o que reduz isso mas não elimina.

## Descarte

Em 08/12/2026 o Gabriel pediu para tirar o sopro ("deixa quieto de
assoprar"). O código (`app/microfone.py`, botão do menu, medidor e
`--testar-mic`) foi removido. Empurrar a fumaça com as mãos continua.
