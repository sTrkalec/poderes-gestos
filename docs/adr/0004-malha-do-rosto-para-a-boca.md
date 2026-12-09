# 0004. Usar a malha do rosto (FaceLandmarker) para o gatilho da boca

- Status: aceito
- Data: 2026-12-09
- Decisores: Gabriel

## Contexto

A Revoada Sombria passou a ser ativada abrindo a boca, e o corvo precisa sair de
dentro dela. O BlazeFace, que já usávamos, só dá um ponto na boca: não diz se ela
está aberta nem onde fica o contorno dos lábios.

## Opções consideradas

1. **Manter o BlazeFace e desenhar uma boca falsa**: sem modelo novo, mas não
   detecta a boca aberta (o gatilho seria outro gesto) e o corvo sai de um buraco
   desenhado, fora do lugar.
2. **FaceLandmarker do MediaPipe (478 pontos)**: mesmo pacote que já usamos, sem
   biblioteca nova; dá o contorno interno dos lábios e a abertura. Custa ~3,7 MB
   de download e uns 5 a 8 ms por quadro.

## Decisão

Opção 2, aprovada pelo Gabriel. O modelo é criado só quando a primeira chamada
precisa dele e só roda se algum poder ligado declarar `usa_malha = True`, então
quem não usa a Revoada não paga o custo.

## Consequências

- Positivas: gatilho sem as mãos (`boca_aberta` = altura/largura da boca ≥ 0,42,
  acima da fala normal); o corvo sai recortado pelos lábios reais.
- Negativas: mais um modelo para empacotar no executável; bocejar com a Revoada
  ligada dispara o poder.
- Rever se outros poderes precisarem do rosto: talvez trocar o BlazeFace pela
  malha de vez, para rodar um modelo só.
