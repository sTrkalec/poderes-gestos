# 0002. Simular a fumaça como fluido em vez de partículas

- Status: aceito
- Data: 2026-12-08
- Decisores: Gabriel

## Contexto

A primeira Bomba de Fumaça usava partículas (círculos borrados). O Gabriel
achou pouco realista: parecia algodão. Fumaça real tem volutas, sobe por
calor, se desfaz em fiapos e faz sombra em si mesma.

## Opções consideradas

1. **Mais partículas com textura** - simples; continua sem redemoinhos e pesa
   com milhares de partículas desenhadas em Python.
2. **Sprites/vídeo de fumaça** - realista, mas é arte pronta (o projeto exige
   arte procedural) e não reage ao corpo.
3. **Fluido 2D "stable fluids" (Stam, 1999)** - grade pequena em numpy/OpenCV,
   vorticidade para os redemoinhos, sombra própria e relevo na renderização.

## Decisão

Opção 3, em `app/fumaca.py`. Cabe no CPU (~8 ms por quadro) porque a
velocidade roda numa grade de 200x113, a advecção usa `cv2.remap` e a projeção
usa `cv2.filter2D`. Uma textura de ruído carregada pelo fluxo dá os fiapos
finos que a grade grossa não teria.

## Consequências

- Positivas: fumaça com aparência real; o mesmo motor serve para a fumaça do
  Sopro de Fogo e outros efeitos (`ctx.fumaca.injetar`).
- Negativas: é o efeito mais caro do app; na qualidade baixa a grade cai para
  128 colunas.
- Rever se o FPS num notebook sem GPU ficar abaixo de 25 com ela ativa.
