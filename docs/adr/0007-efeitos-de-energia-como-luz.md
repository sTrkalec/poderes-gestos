# 0007. Efeitos de energia tratados como luz (app/brilho.py)

- Status: aceito
- Data: 2026-12-09
- Decisores: Gabriel

## Contexto

O Rasengan (e depois o Chidori e a Bola de Fogo) são energia que brilha. O
Gabriel quer efeitos "bem reais": a primeira Bomba de Fumaça feita com
partículas (círculos borrados) foi recusada, e a versão que imita o fenômeno
físico (fluido, ADR 0002) foi aprovada.

## Opções consideradas

1. **Sprite ou partículas desenhadas por cima** (círculo azul com textura):
   barato, mas parece adesivo colado na imagem; não interage com a cena.
2. **Tratar o efeito como fonte de luz**: a emissão entra com mistura
   "screen" + bloom (como uma lente vê algo muito claro), a cor da fonte bate
   na pessoa e no fundo em volta, e o ar perto dela distorce o que está atrás.
   Custa mais (~8 ms no Rasengan) e exige otimizar (meia resolução, OpenCV).

## Decisão

Opção 2, num módulo comum, `app/brilho.py` (`compor_luz`, `bloom`,
`iluminar`, `distorcer`), para os próximos poderes de energia reaproveitarem.
O Rasengan desenha a esfera com núcleo branco, casca azul de aro nítido e
riscos de vento em espiral (textura polar girada por quadro), mais um anel de
vento achatado em volta.

Ajuste de 09/12/2026: a primeira esfera (anéis 3D em meia resolução + bloom
forte) pareceu "uma mancha borrada" no teste real. Lição: luz sim, mas os
DETALHES precisam ficar nítidos em resolução cheia, com halo curto por cima.

## Consequências

- Positivas: o efeito "acende" a cena (mão e rosto azulados), o que vende o
  realismo; Chidori e Bola de Fogo só precisam gerar a emissão.
- Negativas: ~15 ms por quadro com o Rasengan ativo (vs. ~7 ms sem efeito).
- Ajuste de 09/12/2026, depois do primeiro teste real (parede clara): só a
  mistura "screen" virava branco puro. Agora o efeito tem **corpo**
  (`compor_luz(..., cobertura=)`): escurece o que está atrás dele, tirando
  mais vermelho e verde que azul, antes de a luz entrar; e a emissão cai até
  35% quando o fundo é claro.
