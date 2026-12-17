# Roteiro Humano — Auto-Anotação YOLO26-seg (Dataset Porto Alegre)

Este é o checklist objetivo de tudo o que **você** fará manualmente no PC e no navegador (Google Drive, Roboflow e Google Colab).

---

## Estrutura de Pastas no Google Drive

Crie uma pasta raiz no seu Google Drive chamada exatamente:

```text
Meu Drive/
└── YOLO26_Annotator/
    ├── 01_train_3_specialists_colab.ipynb       (você sobe)
    ├── 02_annotate_poa_dataset_colab.ipynb      (você sobe)
    ├── poa_800_raw.zip                          (você sobe)
    │
    ├── models/                                  (criada automaticamente pelo Notebook 01)
    │   ├── pole_best.pt
    │   ├── tree_best.pt
    │   └── wire_best.pt
    ├── runs/                                    (checkpoints a cada 5 épocas — suporta resume=True)
    ├── visual_audit_30_images/                  (criada automaticamente pelo Notebook 02)
    ├── review_later/                            (fotos com < 2 classes — criada pelo Notebook 02)
    └── poa_annotated_dataset_ready.zip          (entregável final — criado pelo Notebook 02)
```

---

## Etapa 1 — Preparar as ~800 Fotos de Porto Alegre (Local)

1. Descubra o caminho da pasta no seu PC onde estão as ~800 fotos de Porto Alegre.
2. No terminal, dentro deste diretório, rode:
   ```bash
   uv run prepare_poa_local.py "/caminho/para/suas/fotos_poa"
   ```
3. O script verifica se todas as imagens abrem sem corrupção, confere a resolução (`>2480px`) e gera o arquivo **`poa_800_raw.zip`** pronto para upload.

---

## Etapa 2 — Obter sua `ROBOFLOW_API_KEY` (Gratuita)

1. Acesse [https://app.roboflow.com](https://app.roboflow.com) e faça login (pode usar conta Google).
2. No menu lateral ou canto superior direito, clique em **Settings** -> **Roboflow API**.
3. Copie a **Private API Key** (ela permite baixar os datasets públicos do Roboflow Universe diretamente na rede de alta velocidade do Colab, sem gastar sua internet local).

> **Dica de segurança (Colab Secrets):** Dentro do Google Colab, clique no ícone de **chave (Secrets)** na barra lateral esquerda, crie um segredo chamado `ROBOFLOW_API_KEY`, cole sua chave e ative o botão **Notebook access**. Assim você não precisa colar a chave no código.

---

## Etapa 3 — Subir Arquivos para o Google Drive

1. Abra [https://drive.google.com](https://drive.google.com).
2. Crie a pasta **`YOLO26_Annotator`** diretamente em **Meu Drive**.
3. Faça upload dos 3 arquivos locais para dentro de `Meu Drive/YOLO26_Annotator/`:
   - `01_train_3_specialists_colab.ipynb`
   - `02_annotate_poa_dataset_colab.ipynb`
   - `poa_800_raw.zip`

---

## Etapa 4 — Evitar que o PC Hiberne Durante o Colab

O Google Colab desconecta se o PC suspender ou perder rede por muito tempo:
- **Linux (GNOME/KDE):** Configurações -> Energia -> Suspensão automática: **Desativar** (enquanto estiver na tomada) ou use `caffeinate` / extensão *Caffeine*.
- **Windows:** Configurações -> Sistema -> Energia e bateria -> Tela e suspensão -> Nunca (na tomada).
- **Navegador:** Deixe a aba do Colab aberta em uma janela visível (evite abas suspensas pelo modo de economia de memória do Chrome — adicione `colab.research.google.com` nas exceções em `chrome://settings/performance`).

---

## Etapa 5 — Treinar os 3 Especialistas no Colab (Notebook 01)

1. No Google Drive, clique duas vezes em `01_train_3_specialists_colab.ipynb` -> **Abrir com Google Colaboratory**.
2. No menu superior do Colab: **Ambiente de execução (Runtime)** -> **Alterar o tipo de ambiente de execução (Change runtime type)**.
   - Acelerador de hardware: selecione **A100 GPU** (mais rápida, ~1h15–1h30 total) ou **L4 GPU** (~1h45–2h total).
   - Clique em **Salvar**.
3. Adicione `ROBOFLOW_API_KEY` no menu **Secrets** (ícone de chave na esquerda) com acesso ativado.
4. No menu superior, clique em **Ambiente de execução** -> **Executar tudo (Run all)**.
5. Autorize o acesso ao seu Google Drive quando o pop-up aparecer.
6. **Se a aba cair no meio:** Basta reconectar na GPU e rodar tudo novamente — o notebook detecta automaticamente o último checkpoint (`last.pt` salvo a cada 5 épocas no Drive) e continua de onde parou (`resume=True`).
7. Ao terminar os 3 modelos (`pole_best.pt`, `tree_best.pt`, `wire_best.pt`), o notebook **desliga a VM automaticamente** (`runtime.unassign()`) para economizar seus 200 CUs.

---

## Etapa 6 — Auto-Anotar as 800 Fotos de Porto Alegre (Notebook 02)

1. No Google Drive, abra `02_annotate_poa_dataset_colab.ipynb` com **Google Colaboratory**.
2. Selecione GPU **L4** ou **A100** (para inferência de ~800 fotos, a L4 já é super rápida — ~5 a 10 minutos — e consome menos CUs).
3. Clique em **Ambiente de execução** -> **Executar tudo (Run all)** e autorize o Drive.
4. Aguarde a conclusão (a VM também desliga sozinha ao final).

---

## Etapa 7 — Auditoria Visual (2 minutos) e Validação Local

1. No Google Drive, abra a pasta `YOLO26_Annotator/visual_audit_30_images/`.
2. Passe os olhos pelas 30 imagens com as máscaras coloridas:
   - **Azul/Laranja**: `pole` (poste)
   - **Verde**: `tree` (árvore)
   - **Amarelo**: `wire` (fio)
3. Se estiver tudo bom, baixe o arquivo **`poa_annotated_dataset_ready.zip`** do Drive para este diretório local.
4. Valide o `.zip` localmente antes de levar para o outro projeto:
   ```bash
   uv run validate_final_zip.py poa_annotated_dataset_ready.zip
   ```
5. Se o validador retornar **APPROVED**, seu dataset está 100% pronto!

---

## Alternativa v2 (Recomendada se a auditoria v1 apresentar *domain shift*)

1. Abra **`03_annotate_poa_foundation_models_colab.ipynb`** no Google Colab (GPU **A100** ~8–12 min ou **L4** ~15–20 min; não precisa de `ROBOFLOW_API_KEY`).
2. Clique em **Ambiente de execução -> Executar tudo (Run all)** e autorize o Drive.
3. Ele roda **GroundingDINO-base + SAM 2.1 Large + Tiling 2x2** direto em `poa_800_raw.zip` e gera:
   - `YOLO26_Annotator/visual_audit_30_images_v2/`
   - `YOLO26_Annotator/review_later_v2/`
   - `YOLO26_Annotator/poa_annotated_dataset_ready_v2.zip`
4. Confira as 30 imagens em `visual_audit_30_images_v2/`, baixe `poa_annotated_dataset_ready_v2.zip` e valide localmente:
   ```bash
   uv run validate_final_zip.py poa_annotated_dataset_ready_v2.zip
   ```
