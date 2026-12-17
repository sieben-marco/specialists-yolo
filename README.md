# YOLO26-seg Specialists Auto-Annotator (Porto Alegre)

Pipeline de **auto-anotação (*pseudo-labeling*) em formato YOLO-seg (polígonos)** para fotos urbanas de alta resolução (`>2480px`) de Porto Alegre e região, usando um **ensemble de 3 modelos especialistas** treinados em nuvem (Google Colab A100/L4).

> **Escopo deste repositório:** Este projeto começa nas fotos brutas de Porto Alegre e **termina** na entrega do dataset auto-anotado, filtrado, auditado visualmente e empacotado em `poa_annotated_dataset_ready.zip` (pronto para alimentar um segundo projeto dedicado ao treinamento do modelo final unificado).

---

## Por que construímos assim? (Decisões Técnicas)

Anotar manualmente ~800 fotos urbanas complexas com polígonos precisos para postes, árvores e fios elétricos levaria dias. Para resolver isso em **~2 horas de GPU sem *human-in-the-loop***, adotamos as seguintes decisões arquiteturais:

1. **Ensemble de 3 Especialistas (`yolo26s-seg.pt`, Ultralytics `>=8.4.0`) em vez de um único modelo genérico:**
   - Datasets públicos raramente têm as 3 classes (`pole`, `tree`, `wire`) anotadas juntas com boa qualidade.
   - Treinando 3 especialistas independentes de classe única em datasets focados do Roboflow Universe (com subamostragem enxuta de `1.600` a `2.500` imagens cada), garantimos alta precisão por classe e tempo total viável na nuvem.
2. **Limpeza de classes e filtragem de datasets públicos:**
   - Datasets públicos costumam misturar classes extras ou vir com rótulos mal nomeados (por exemplo, substituímos `utility-pole-detection`, que tinha classes sem nome `0..4`, por `electric-power-line/anomaly-detection-6bd55` filtrando estritamente `polo`/`pole` + `mtsb/my-utility-pole` opcional).
   - Para `wire`, filtramos estritamente a classe `wire` ignorando `polo` e `crossarm`, evitando contaminação cruzada.
3. **Resolução `imgsz=1280` obrigatória para fios e inferência com `retina_masks=True`:**
   - Fios elétricos são estruturas muito finas em fotos `>2480px`. Treinar `wire` em `1280px` e rodar a inferência final em `1280px` com `retina_masks=True` preserva a geometria fina dos polígonos na imagem original.
4. **Limiares assimétricos de confiança:**
   - `0: pole` (`conf >= 0.50`) e `1: tree` (`conf >= 0.48`) exigem confiança moderada/alta para evitar falsos positivos.
   - `2: wire` (`conf >= 0.28`) usa limiar mais sensível porque cabos finos contra céu/folhagem tendem a ter confiança menor mesmo quando corretos.
5. **Filtro Anti-Missing Labels (`>= 2` classes distintas por imagem):**
   - Imagens em que o ensemble detectou menos de 2 classes distintas são movidas para `review_later/` em vez de entrarem no dataset final. Isso evita ensinar o modelo final unificado a ignorar objetos reais não detectados (*missing labels*).
6. **Proteção de CUs e resiliência no Google Colab:**
   - Os datasets são baixados e processados no SSD local `/content/` (muito mais rápido que ler milhares de arquivos direto do Google Drive).
   - Checkpoints são salvos no Drive a cada 5 épocas (`resume=True` automático se a aba cair).
   - Ambos os notebooks encerram a VM automaticamente via `google.colab.runtime.unassign()` dentro de `try...finally` para proteger a cota mensal de Compute Units.

---

## Padrão Obrigatório do Dataset Final

O arquivo gerado (`poa_annotated_dataset_ready.zip`) segue estritamente o formato YOLO-seg (`train` 85% / `val` 15%) com `data.yaml`:

```yaml
path: .
train: images/train
val: images/val
names:
  0: pole
  1: tree
  2: wire
```

---

## Evolução para v2: Foundation Models (`03_annotate_poa_foundation_models_colab.ipynb`)

Após executar a v1 (3 especialistas YOLO26-seg treinados em datasets públicos do Roboflow) e inspecionar visualmente `visual_audit_30_images/`, observamos limitações reais de qualidade — especialmente em `tree` (`111` polígonos em `87` imagens, vindo de um dataset com `mAP50 ~0.45`), mas também em `pole` e `wire` devido a:
1. **Domain shift** entre datasets públicos do Roboflow (ângulos de drone/close-up ou cidades diferentes) e fotos urbanas ao nível da rua em Porto Alegre.
2. **Redimensionamento agressivo** de imagens `>2480px` (até `5568px`) para `1280px`, prejudicando fios finos.

Para superar esses gargalos **sem anotação manual**, adicionamos o pipeline **v2 com Foundation Models** ([03_annotate_poa_foundation_models_colab.ipynb](03_annotate_poa_foundation_models_colab.ipynb)):
- **GroundingDINO-base (`IDEA-Research/grounding-dino-base`)** em PyTorch puro (via `transformers`, sem compilação C++) para detecção *open-vocabulary* de `pole`, `tree` e `wire` com **zero domain shift**.
- **SAM 2.1 Large (`sam2.1_l.pt`, Ultralytics `>=8.4.0`)** para refinar cada caixa em **máscaras cirúrgicas pixel-a-pixel**, simplificadas com `cv2.approxPolyDP` para polígonos YOLO-seg limpos.
- **Tiling 2x2 com sobreposição (15%)** dedicado para `wire` em fotos `>=1600px`, preservando a nitidez de cabos finos em alta resolução e remapeando coordenadas para a imagem completa.
- Saídas isoladas em `visual_audit_30_images_v2/`, `review_later_v2/` e `poa_annotated_dataset_ready_v2.zip` para comparação direta com a v1.

---

## Estrutura do Repositório

| Arquivo | Função |
| --- | --- |
| [prepare_poa_local.py](prepare_poa_local.py) | Script local (`uv run`) que valida integridade/resolução das fotos brutas e empacota em `poa_800_raw.zip`. |
| [01_train_3_specialists_colab.ipynb](01_train_3_specialists_colab.ipynb) | *(v1)* Notebook Colab (A100/L4) que baixa datasets via Roboflow e treina os 3 especialistas `yolo26s-seg.pt`. |
| [02_annotate_poa_dataset_colab.ipynb](02_annotate_poa_dataset_colab.ipynb) | *(v1)* Notebook Colab que funde as predições dos 3 especialistas YOLO nas fotos de POA e gera `poa_annotated_dataset_ready.zip`. |
| [03_annotate_poa_foundation_models_colab.ipynb](03_annotate_poa_foundation_models_colab.ipynb) | *(v2 — Recomendado)* Notebook Colab com **GroundingDINO-base + SAM 2.1 Large + Tiling 2x2** para máscaras cirúrgicas sem *domain shift*, gerando `poa_annotated_dataset_ready_v2.zip`. |
| [validate_final_zip.py](validate_final_zip.py) | Script local (`uv run`) que audita `data.yaml`, pareamento 1:1, coordenadas de polígonos em `[0, 1]` e cobertura por classe no `.zip` final. |
| [HUMAN_GUIDE.md](HUMAN_GUIDE.md) | Checklist passo a passo das ações manuais no PC, Google Drive, Roboflow e Google Colab. |

---

## Fluxo Resumido de Execução

1. **Preparo local das imagens:**
   ```bash
   uv run prepare_poa_local.py "/caminho/para/fotos_poa"
   ```
2. **Nuvem (Google Drive + Colab):**
   - Suba `poa_800_raw.zip` e os 2 notebooks para `Meu Drive/YOLO26_Annotator/`.
   - Rode `01_train_3_specialists_colab.ipynb` (A100/L4) com `ROBOFLOW_API_KEY` nos *Secrets* do Colab.
   - Rode `02_annotate_poa_dataset_colab.ipynb` (L4) para gerar `visual_audit_30_images/` e `poa_annotated_dataset_ready.zip`.
3. **Auditoria visual e validação local:**
   - Revise as 30 imagens em `YOLO26_Annotator/visual_audit_30_images/` no Drive.
   - Baixe `poa_annotated_dataset_ready.zip` e valide localmente:
     ```bash
     uv run validate_final_zip.py poa_annotated_dataset_ready.zip
     ```
