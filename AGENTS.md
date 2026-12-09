# AGENTS.md

App de efeitos por gestos na webcam (Python 3.12, OpenCV, MediaPipe Tasks).
Visão geral em [README.md](README.md), módulos em [docs/arquitetura.md](docs/arquitetura.md),
decisões em [docs/adr/](docs/adr/README.md).

## Comandos

- Rodar: `.venv/bin/python main.py`
- Testes: `.venv/bin/python -m unittest discover -s tests -t .`
- Teste visual sem câmera: `PODERES_DADOS=/tmp/x .venv/bin/python main.py --autoteste /tmp/prints`
  (salva um .jpg por etapa e imprime o tempo por quadro)

## Regras

- Código do zero. Não copiar nem adaptar repositórios existentes.
- Arte e som são gerados por código. Em 08/12/2026 o Gabriel liberou imitar o
  visual de anime (projeto pessoal, sem fins comerciais), mas não baixe nem
  extraia mídia de obras (áudio, imagens, vídeo): som próprio entra como
  `.wav` em `assets/sounds/`, colocado por ele.
- Poder novo = arquivo novo em `app/poderes/`, sem mexer no resto. Se precisar
  de uma pose nova, registre com `@pose` em `app/gestos/poses.py` ou no
  próprio arquivo do poder.
- Toda pose/gatilho novo ganha teste em `tests/` usando `tests/sintetico.py`.
- Não instale `opencv-python` junto com `opencv-contrib-python` (dois `cv2`
  brigam). O MediaPipe já traz o contrib.
- Use `app.caminhos.recurso()` para ler arquivos de `models/` e `assets/`,
  nunca caminho relativo solto (quebra no executável).
- Testes e autoteste não podem gravar config do usuário: use `PODERES_DADOS`.

## Armadilhas

- MediaPipe 1.x não tem `mp.solutions`. Tudo é `mediapipe.tasks.python.vision`.
- A imagem é espelhada ANTES da detecção; o rótulo de mão (`Right`/`Left`) é
  o lado real da pessoa.
- `cv2.putText` não tem acento: use `app.ui.texto.escrever`.
- No macOS a câmera precisa de permissão para o app que abriu o Python.
