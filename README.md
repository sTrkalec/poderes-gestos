# Poderes por Gestos

App em Python que abre a webcam, mostra a imagem espelhada e dispara efeitos
especiais ("poderes") quando você faz um gesto ou uma sequência de gestos com
as mãos. Os efeitos são gerados por código (partículas, brilhos, formas); não
há imagens, nomes ou sons de obras existentes.

> **Status (08/12/2026): etapa 1 de 4.** Pronto: câmera, menu, reconhecimento
> de gestos genérico, sistema de partículas, fundo limpo e o poder **Bomba de
> Fumaça** (fumaça simulada como fluido), tela "Como fazer" e guia ao vivo.
> Ainda faltam: os outros 9 poderes, a câmera virtual e o executável.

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
execução se faltarem.

Opções úteis:

| Comando | Para quê |
|:--|:--|
| `.venv/bin/python main.py --camera 1` | usar outra webcam (no Mac a 0 pode ser o iPhone) |
| `.venv/bin/python main.py --qualidade baixa` | 960x540 e menos partículas, para notebook fraco |
| `.venv/bin/python main.py --video arquivo.mp4` | usar um vídeo no lugar da webcam |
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
3. Faça o gesto. No canto da tela fica um **guia ao vivo** com o desenho do
   gesto e um checklist do que a câmera está vendo (ex.: "duas mãos na
   câmera", "mão da direita: só indicador + médio"). Ele mostra o que falta.

| Tecla | Ação |
|:--|:--|
| `M` | volta ao menu |
| `G` | mostra/esconde o guia ao vivo do gesto |
| `D` | modo debug: pontos da mão, estado de cada dedo, poses detectadas e progresso dos combos |
| `R` | recaptura o fundo |
| `S` / Espaço | pula a captura do fundo |
| `1`–`9`, `0` | (no menu) liga/desliga o poder N |
| `Q` / Esc | sai |

## Poderes

| # | Poder | Gesto |
|:--|:--|:--|
| 1 | **Bomba de Fumaça** | **Uma mão** com só o **indicador e o médio esticados para cima** (anelar e mínimo dobrados). Segure 0,5 s. Ao começar o gesto toca o som do selo; PUF: você some na fumaça, **um tronco cai** do seu lugar e sai por baixo da tela, e logo depois se ouve ele batendo no chão. Volta em 5 s ou repetindo o gesto. |

Os poderes 2 a 10 entram na etapa 2.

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
- **Início do gesto**: `ao_comecar_gesto(ctx)` roda uma vez no quadro em que
  o gesto começa a ser reconhecido (antes de disparar). A Bomba usa para o
  som do selo.
- **Desenho**: `desenhar_corpo()` (mexe na pessoa, antes das partículas) e
  `desenhar()` (por cima). `ctx.mascara()`, `ctx.rosto()`, `ctx.apagar_pessoa()`
  e `ctx.fumaca` (fumaça de fluido) estão à disposição.
- **Guia do gesto**: `passos()` devolve a lista de `Passo(texto, desenhar)`
  da tela "Como fazer" (use `pose_mao` + `desenhar_mao` de
  `app/ui/desenho_mao.py`) e `checklist(est)` devolve `[(texto, ok), ...]`
  para o guia ao vivo.

Mais detalhes em [docs/arquitetura.md](docs/arquitetura.md).
