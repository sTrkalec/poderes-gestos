# Arquitetura

## Fluxo de um quadro

```
Camera (thread) -> espelha -> Visao.maos()            -> EstadoMaos
                                                          |
                             Gerenciador.atualizar() <----+  (gatilhos, cooldown, prioridade)
                                     |
       poderes ativos: desenhar_corpo()  -> apaga/altera a pessoa (mascara + fundo limpo)
       Fumaca.passo() + desenhar()       -> fumaca de fluido
       Particulas.passo() + desenhar()   -> faiscas, fogo, brilho (aditivo)
       poderes ativos: desenhar()        -> raios, feixes, aneis
                                     |
                    saida (sem HUD) ------> camera virtual (etapa 3)
                    saida + HUD/debug ----> janela
```

## Módulos

| Arquivo | Papel |
|:--|:--|
| `app/principal.py` | laço principal, estados `menu` / `tutorial` / `captura` / `jogo`, teclas, `--autoteste` |
| `app/camera.py` | leitura da webcam numa thread (sempre o quadro mais novo) |
| `app/visao.py` | MediaPipe Tasks em modo VIDEO: mãos, rosto (BlazeFace) e segmentação (selfie) |
| `app/maos.py` | `Mao`: dedos esticados/dobrados (em 3D), normal da palma, escala; `EstadoMaos` |
| `app/gestos/poses.py` | catálogo de poses estáticas (`@pose`) |
| `app/gestos/gatilhos.py` | `Segurar`, `Sequencia`, `Movimento`, `Condicao` + detectores de trajetória |
| `app/gestos/gerenciador.py` | regras anti-confusão: cooldown, trava global, prioridade, reinício dos outros gatilhos, grupos exclusivos |
| `app/particulas.py` | sistema de partículas vetorizado (numpy) e `desenhar_raio` |
| `app/fumaca.py` | fumaça simulada como fluido 2D (empuxo, vorticidade, projeção, sombra própria) |
| `app/tronco.py` | tronco realista desenhado por código (casca com relevo, kunais) e física de queda; na Bomba ele cai e sai por baixo da tela, e o "toc" toca logo depois |
| `app/fundo.py` | fundo limpo: captura, atualização contínua, compensação de luz e `apagar()` a pessoa |
| `app/contexto.py` | o que um poder enxerga por quadro; rosto e máscara são calculados sob demanda |
| `app/som.py` | mixer com `sounddevice`, sons gerados por código, `.wav` opcional em `assets/sounds/` |
| `app/poderes/` | um arquivo por poder; `__init__.py` descobre as classes sozinho |
| `app/ui/` | menu, tela "Como fazer", HUD/debug/guia ao vivo e texto com acentos (Pillow) |
| `app/ui/desenho_mao.py` | gera os 21 pontos de uma mão de manual e desenha a mão; usado no tutorial e nos testes |
| `app/caminhos.py` | caminhos que funcionam no Python e no executável (`sys._MEIPASS`) |

## Desempenho

- O MediaPipe recebe a imagem reduzida para 640 px de largura.
- Rosto e segmentação só rodam quando algum poder ativo pede (e o fundo é
  atualizado a cada 6 quadros fora disso).
- Partículas são desenhadas numa camada de 1/2 (alta) ou 1/4 (baixa) da tela,
  borradas e ampliadas; a composição da fumaça e o apagar a pessoa só
  processam o retângulo onde há efeito, com `cv2.blendLinear`.
- Fumaça: velocidade numa grade de 200 colunas (128 na qualidade baixa) e
  densidade no dobro disso; ~8 ms por quadro.
- Sumir por completo (Bomba de Fumaça): `ctx.sumir()` faz uma transição para a
  **foto do fundo inteira** (`Fundo.foto`, intacta), sem máscara. Não sobra
  contorno e não há custo de segmentação por quadro. O recorte por máscara
  (`ctx.apagar_pessoa`) fica para sumiços parciais (manto, revoada); a região
  processada sai da própria máscara folgada (uma caixa menor cortava o efeito
  com borda reta).
- Interação: mãos em movimento viram força no fluido
  (`Fumaca.empurrar`), em `App.interagir_com_fumaca`.
- A explosão da bomba entra numa fila e é injetada ~4 puffs por quadro (sem
  pico de tempo no quadro do disparo).
- Apagar a pessoa sem mancha: o fundo guardado é multiplicado por um mapa de
  ganho medido em volta do corpo (a webcam muda exposição sozinha), recebe
  grão parecido com o da câmera e usa uma máscara mais folgada (cabelo e
  contorno). A mesma máscara folgada impede o fundo de "absorver" a pessoa
  na atualização contínua.
- Medido no `--autoteste` (MacBook Apple Silicon): ~7 ms por quadro sem
  efeito; ~17 ms com a Bomba de Fumaça ativa e ~22 ms no quadro do disparo.

## Decisões

Ver [docs/adr/](adr/README.md).
