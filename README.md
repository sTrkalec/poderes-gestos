# Poderes por Gestos

App em Python que abre a webcam, mostra a imagem espelhada e dispara efeitos
especiais ("poderes") quando você faz um gesto ou uma sequência de gestos com
as mãos. Os efeitos são desenhados por código (partículas, brilhos, formas),
alguns imitando o anime (projeto pessoal, sem fins comerciais).

> **Status (09/12/2026): etapas 2 e 3 em andamento.** Pronto: câmera, menu,
> reconhecimento de gestos genérico, sistema de partículas, fundo limpo, tela
> "Como fazer", guia ao vivo, os poderes **Bomba de Fumaça**, **Revoada
> Sombria**, **Rasengan** e **Chidori**, a **câmera virtual** (Meet, Zoom,
> Discord) e a **câmera do navegador** (Meet sem OBS). Em andamento: Bola de Fogo e Clone das Sombras. Depois: o executável.

## Instalar e rodar

Precisa de **Python 3.12** (o Python 3.9 que vem no macOS é velho demais para
as libs atuais). No Mac: `brew install python@3.12`.

```bash
cd ~/Pessoal/poderes-gestos
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

Os modelos do MediaPipe ficam em `models/` e são baixados sozinhos na primeira
execução se faltarem. A malha do rosto (`face_landmarker.task`, ~3,7 MB) só roda
enquanto um poder que usa a boca (a Revoada) estiver ligado.

Opções úteis:

| Comando | Para quê |
|:--|:--|
| `.venv/bin/python main.py --camera 1` | usar outra webcam (no Mac a 0 pode ser o iPhone) |
| `.venv/bin/python main.py --qualidade baixa` | 960x540 e menos partículas, para notebook fraco |
| `.venv/bin/python main.py --video arquivo.mp4` | usar um vídeo no lugar da webcam |
| `.venv/bin/python main.py --camera-virtual` | já abre mandando a imagem para a câmera virtual (veja abaixo) |
| `.venv/bin/python main.py --camera-navegador` | já abre mandando a imagem para a extensão do navegador (Meet, sem OBS) |
| `.venv/bin/python main.py --autoteste pasta/` | roda sem janela, dispara cada poder, salva prints e mede o tempo por quadro |
| `.venv/bin/python -m unittest discover -s tests -t .` | testes do reconhecimento de gestos |

**macOS:** na primeira vez o sistema pede permissão de câmera para o app que
abriu o Python (Terminal, iTerm, VS Code). Se negar, libere em *Ajustes do
Sistema > Privacidade e Segurança > Câmera*.

## Como usar

1. No **menu**, clique num poder para abrir o **"Como fazer"**: passo a passo
   com desenhos das mãos. **Testar agora** mostra a animação.
2. Clique em **Iniciar**. Na primeira vez o app pede para você **sair do
   enquadramento por 3 s** e captura o fundo vazio. Ele é usado para fazer
   você sumir.
3. Faça o gesto. A tela fica **limpa**, sem nome de poder, FPS ou textos,
   para parecer de verdade (só aparecem avisos rápidos, como "fundo
   capturado"). Para aprender, aperte `G`: aparece o **guia ao vivo** com o
   desenho do gesto e um checklist do que a câmera está vendo. O botão
   **Testar** do menu já abre com o guia ligado.

| Tecla | Ação |
|:--|:--|
| `M` | volta ao menu |
| `G` | mostra/esconde o guia ao vivo do gesto e os textos (nome do poder, FPS, barras) |
| `D` | modo debug: pontos da mão, estado de cada dedo, poses detectadas e progresso dos combos |
| `V` | liga/desliga a **câmera virtual** (Meet, Zoom, Discord...) |
| `N` | liga/desliga a **câmera do navegador** (extensão do Meet, sem OBS) |
| `R` | recaptura o fundo |
| `S` / Espaço | pula a captura do fundo |
| `1`–`9`, `0` | (no menu) liga/desliga o poder N |
| `Q` / Esc | sai |

## Usar no Meet, Zoom, Discord, Teams (câmera virtual)

O app manda a imagem com os efeitos para uma "webcam de mentira" que os sites
enxergam como uma câmera comum. No macOS essa webcam é a do **OBS Studio**.

**Uma vez só (preparação):**

1. Instale o **OBS Studio 30 ou mais novo** pelo site oficial
   ([obsproject.com](https://obsproject.com)). Versões antigas não funcionam
   no macOS 14 ou mais novo.
2. Abra o OBS e clique em **Iniciar câmera virtual** (*Start Virtual Camera*).
   O macOS pede para permitir uma **extensão do sistema**: libere em *Ajustes
   do Sistema > Geral > Itens de início e extensões* (pode pedir para
   reiniciar o Mac).
3. Pare a câmera virtual no OBS e feche o OBS. Ele não precisa ficar aberto.

**Toda vez:**

1. Rode o app e aperte **`V`** (ou abra já com `--camera-virtual`). Aparece o
   aviso "Câmera virtual LIGADA".
2. No site da chamada, em configurações de vídeo, escolha a câmera
   **OBS Virtual Camera**.
3. Deixe a janela do app aberta: ela é quem gera a imagem. `V` desliga.

Como funciona:

- No menu e no tutorial a chamada vê só a sua câmera limpa, sem botões. No
  jogo vê os efeitos, sem os textos do guia (`G`) e do debug (`D`).
- A janela do app é espelhada, como um espelho, para os gestos ficarem
  naturais. Para a chamada a imagem sai **desespelhada**, como uma webcam
  normal: o site espelha só a sua prévia, e os outros te veem do jeito certo.
- Sem o OBS, apertar `V` mostra um aviso explicando o que instalar.

## Usar no Google Meet sem OBS (extensão do navegador)

Alguns sites recusam a câmera do OBS. Para o **Google Meet** há outro caminho,
que não usa câmera virtual: o app transmite o vídeo só dentro do seu Mac
(`http://127.0.0.1:8765/stream`) e uma extensão do Chrome/Arc faz o Meet
mostrar uma câmera chamada **Poderes Gestos**.

1. Instale a extensão da pasta [`extensao-chrome/`](extensao-chrome/README.md)
   (uma vez): `chrome://extensions` → **Modo do desenvolvedor** → **Carregar
   sem compactação** → escolha a pasta.
2. Rode o app e aperte **`N`** (ou abra já com `--camera-navegador`).
3. No Meet, permita câmera e microfone e, quando o navegador pedir, o acesso
   ao app local: no Chrome é **Rede local**; no Arc é **Apps no dispositivo**
   (cadeado da barra de endereço → Configurações do site).
4. No seletor de câmera do Meet, escolha **Poderes Gestos**.

Como funciona:

- O servidor só ouve em `127.0.0.1` (nada sai para a internet) e só aceita
  pedidos da página `https://meet.google.com`.
- A imagem sai desespelhada, como na câmera virtual. Com o app fechado, a
  câmera mostra "app desligado" e volta sozinha quando você aperta `N`.
- Funciona só no Meet e em navegadores Chromium (Chrome, Arc, Edge). Detalhes
  e problemas comuns no [README da extensão](extensao-chrome/README.md).

## Poderes

| # | Poder | Gesto |
|:--|:--|:--|
| 1 | **Bomba de Fumaça** | **Uma mão** com só o **indicador e o médio esticados para cima** (anelar e mínimo dobrados). Segure 0,5 s. Ao começar o gesto toca o som do selo; PUF: você some na fumaça, **um tronco cai** do seu lugar e sai por baixo da tela, e logo depois se ouve ele batendo no chão. Fica sumido o tempo que quiser: só volta repetindo o gesto. |
| 2 | **Revoada Sombria** | **Abra bem a boca** (como quem boceja) e segure um instante. Você **engasga**: a imagem treme, a boca estica e um corvo de olho Sharingan **força a saída de cabeça**, aos trancos; enquanto ele sai, você **já começa a se desfazer**. Em ~0,8 s ele pula para o seu **ombro** e **explode em revoada**: o seu corpo escurece, solta fumaça escura e se desfaz em corvos (como o Itachi). Durante a revoada o **fundo fica vermelho e preto, no estilo Sharingan**, e volta ao normal quando o último corvo sai. Fica sumido até abrir a boca de novo. O corvo principal pode ser uma imagem sua em `assets/corvo/pousado.png` (veja o `LEIA-ME.txt` da pasta). |
| 3 | **Rasengan** | **Mostre uma mão aberta para a câmera**: palma de frente (não as costas), os 4 dedos esticados, afastados e apontando para cima (como quem diz "pare"). Como é um gesto comum, precisa **segurar 0,8 s**. As costas da mão não valem. Uma esfera de energia azul **cresce e gira na palma** e **gruda na mão**: acompanha movimentos rápidos (prevê o movimento para não ficar para trás) e continua se você girar ou virar a mão, sem mudar de tamanho. Visual do anime: núcleo branco, casca azul com aro nítido e **dezenas de riscos de vento em espiral** girando rápido (uma segunda camada mais fraca gira ao contrário, como o lado de trás da bola), com um **anel de vento achatado** em volta; o ar em volta gira e entorta o fundo, e a **luz azul bate na sua mão e no rosto**. Em parede clara ela escurece um pouco o que está atrás, para não virar uma mancha branca. **Feche a mão (soco)** e ela estoura; dedos em garra não contam como mão fechada. Some sozinha se a mão sair da tela por 0,6 s. |
| 4 | **Chidori** | **Abra uma mão** (dedos esticados ou em garra, pode apontar para baixo) e **segure o pulso dela com a outra mão**. Segure 0,5 s: **raios estalam na mão**. São relâmpagos de verdade, gerados de novo a cada poucos quadros (zigue-zague fractal, com galhos), com núcleo branco nítido e brilho azul, mais arcos pulando entre as pontas dos dedos. A luz branco-azulada pisca na mão, no rosto e na parede. Depois de aceso pode **soltar o pulso** e mexer a mão: os raios vão junto. **Feche a mão (soco)** para apagar. Som dos "mil pássaros" (pios elétricos) em loop. Em parede clara o brilho escurece um pouco o fundo para os raios aparecerem. |

Os próximos poderes (Bola de Fogo, Clone das Sombras) entram um por vez.

**Dica de calibração:** ligue o debug (`D`). Embaixo de cada mão aparece algo
como `dir dEEdd palma:camera`: as 5 letras são polegar, indicador, médio,
anelar, mínimo (`E` esticado, `d` dobrado, `?` indefinido). Se um gesto não
dispara, veja qual dedo está sendo lido errado.

## Brincar com a fumaça

- **Empurrar com as mãos:** passe a mão pela fumaça e ela se abre e faz
  redemoinho (a velocidade da sua mão vira força no fluido).

## Trocar os sons

Os sons são gerados por código. Para usar o seu próprio som, coloque um
`.wav` com o nome do som em `assets/sounds/`:

| Arquivo | Quando toca |
|:--|:--|
| `selo.wav` | quando você começa a fazer o gesto (selo de mão) |
| `bomba_fumaca.wav` | o "puf" da fumaça (sumir e voltar) |
| `tronco.wav` | o tronco batendo no chão (fora da tela) |
| `corvo.wav` | o grasnado do corvo (Revoada Sombria) |
| `revoada.wav` | a revoada (asas). Se existir, o grasnado sintetizado não toca: o arquivo já tem tudo |
| `rasengan_carga.wav` | o Rasengan juntando energia (quando você começa o gesto) |
| `rasengan.wav` | o giro do Rasengan; toca **em loop** enquanto ele existe (o fim do arquivo emenda no começo) |
| `rasengan_fim.wav` | o estouro do Rasengan ao fechar a mão |
| `chidori_inicio.wav` | o estalo quando você começa o gesto do Chidori |
| `chidori.wav` | os "mil pássaros"; toca **em loop** enquanto o Chidori está aceso |
| `chidori_fim.wav` | o Chidori apagando |

## Se o fundo ficar estranho quando você some

- A Bomba de Fumaça troca a **tela inteira pela foto do fundo** enquanto você
  está sumido, então não sobra contorno. Se a foto não bater com a cena
  (cadeira mudou de lugar, luz mudou), recapture com `R`.
- Recapture o fundo com `R`, com a mesma luz do ambiente e sem ninguém no quadro.
- O app compensa sozinho a mudança de brilho/cor da webcam, mas luz que muda
  muito (sol na janela, lâmpada piscando) ainda deixa marca.
- Evite ficar colado na parede: sua sombra não faz parte da máscara.

## Como criar um poder novo

Crie um arquivo em `app/poderes/` (ex.: `meu_poder.py`). O app acha a classe
sozinho; não precisa mexer em mais nada.

```python
from ..gestos import Segurar
from .base import Poder

class MeuPoder(Poder):
    id = "meu_poder"
    nome = "Meu Poder"
    gesto = "Mão aberta segurada por 1 segundo."
    cor = (255, 200, 80)          # BGR
    duracao = 2.0

    def criar_gatilho(self):
        return Segurar("mao_aberta", segundos=1.0)

    def ao_ativar(self, ctx):
        m = ctx.est.uma
        if m:
            ctx.particulas.emitir("aditivo", 200, m.centro_palma, espalhar_vel=400,
                                  angulo_aleatorio=True, vida=(0.3, 0.8), cor=(255, 220, 120))
```

- **Gatilhos** (`app/gestos/gatilhos.py`): `Segurar(pose, segundos)`,
  `Sequencia([passos], janela)` para combos e `Movimento(ponto, detector)`
  para trajetórias (`circulo()`, `golpe_rapido()`, `varredura(direção)`).
- **Poses** (`app/gestos/poses.py`): funções registradas com `@pose("nome")`.
- **Preparar**: `preparar()` roda uma vez em segundo plano quando o app abre;
  gere ali os desenhos caros (sprites) para o efeito não engasgar.
- **Início do gesto**: `ao_comecar_gesto(ctx)` roda uma vez no quadro em que
  o gesto começa a ser reconhecido (antes de disparar). A Bomba usa para o
  som do selo.
- **Desenho**: `desenhar_corpo()` (mexe na pessoa, antes das partículas) e
  `desenhar()` (por cima). `ctx.mascara()`, `ctx.rosto()`, `ctx.apagar_pessoa()`
  `ctx.apagar_com_mascara()` e `ctx.fumaca` (fumaça de fluido) estão à disposição.
- **Guia do gesto**: `passos()` devolve a lista de `Passo(texto, desenhar)`
  da tela "Como fazer" (use `pose_mao` + `desenhar_mao` de
  `app/ui/desenho_mao.py`) e `checklist(est)` devolve `[(texto, ok), ...]`
  para o guia ao vivo.

Mais detalhes em [docs/arquitetura.md](docs/arquitetura.md).
