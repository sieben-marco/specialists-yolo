Atue como um Engenheiro de Visão Computacional Sênior e meu copiloto interativo. Preciso anotar automaticamente **até amanhã** o meu dataset próprio de ~800 fotos urbanas de Porto Alegre e região (`>2480px`) em formato **YOLO-seg (polígonos)** usando **3 modelos especialistas treinados na nuvem** (*ensemble de pseudo-labeling*), sem tempo para anotar manualmente (*zero human-in-the-loop*).

**Escopo estrito deste projeto:** O trabalho aqui **TERMINA** quando o meu dataset de Porto Alegre estiver auto-anotado pelos 3 especialistas, filtrado contra ruído, auditado visualmente e empacotado em um `.zip` pronto. O treino do modelo final unificado será feito depois, em outro repositório/projeto separado.

### 1. Padrão Obrigatório do Dataset Final de Porto Alegre
O dataset final (`dataset_poa_anotado_pronto.zip`) deve conter apenas as imagens aprovadas de Porto Alegre, divididas em `train` (85%) e `val` (15%), com `data.yaml` e arquivos `.txt` seguindo estritamente estes IDs:
- `0`: `pole` (poste)
- `1`: `tree` (árvore)
- `2`: `wire` (fio)

### 2. Minha Infraestrutura e Limitações (O que VOCÊ faz vs. O que EU faço)
- **Localmente (onde você, `agy`, roda):** Não tenho GPU dedicada (apenas CPU, uso `uv` para scripts Python locais). Você consegue criar scripts, preparar notebooks `.ipynb`, organizar/compactar pastas locais e validar arquivos, mas **você NÃO tem acesso direto ao meu navegador, à minha conta do Roboflow, ao meu Google Drive nem à GPU do Google Colab**.
- **Na Nuvem (onde EU executo com sua orientação):** Tenho **Google Colab** com assinatura **Google One AI Pro** (GPUs **NVIDIA A100 / L4 24GB**, 200 CUs/mês, 5 TB no Google Drive, exige aba do navegador aberta sem hibernar o PC).
- **Regra de ouro da sua condução:** Para tudo o que você não consegue executar sozinho da minha máquina local (baixar datasets no navegador, criar pasta/subir arquivos no Google Drive, abrir o Colab, selecionar a GPU A100/L4 e dar Play), **você deve me guiar passo a passo, dizendo exatamente onde clicar, o que baixar e esperando minha confirmação antes de avançar para a próxima etapa**.

### 3. Estratégia Técnica (3 Especialistas Enxutos na Nuvem -> Auto-Anotação de POA)
Para caber no prazo de amanhã (~1h30 a 2h totais de GPU na A100/L4), vamos treinar os 3 especialistas (`yolo26s-seg.pt`, Ultralytics `>=8.4.0`) com subamostragem enxuta (máx. 1.500 a 2.500 imagens por classe) lendo do SSD rápido `/content/` no Colab:
1. **Especialista 0 (`pole`)**: Dataset do Roboflow Universe (`akshay-anand-tpsyq/utility-pole-detection`), reduzido automaticamente no script para até `2.000` imagens, `imgsz=960`, `epochs=40`, `patience=8`.
2. **Especialista 1 (`tree`)**: Dataset do Roboflow Universe (`tree-dataset-rek3u/tree-segmentation-8bjvl` + opcional `sabbir-p8tdc/urban-tree-detection-wrjwz`), ~`1.600` imagens, `imgsz=960`, `epochs=40`, `patience=8`.
3. **Especialista 2 (`wire`)**: Dataset do Roboflow Universe (`electric-power-line/anomaly-detection-6bd55` filtrando **apenas** a classe `wire` e ignorando `polo`/`crossarm`, ou `rafael-uohvh/cables-xy3qk`), até `2.500` imagens, **`imgsz=1280` obrigatório** para fios finos, `epochs=45`, `patience=10`.
   *(Nota de agilidade: gere o código de download no Colab usando a API Python `roboflow` com minha `ROBOFLOW_API_KEY` — ou via upload de `.zip` caso eu prefira — para eu não perder tempo baixando e subindo gigabytes manualmente na minha internet local!)*
4. **Fusão e Auto-Anotação nas ~800 fotos de Porto Alegre (`>2480px`)**:
   - Carregar os 3 `best.pt` salvos no Drive (`pole`, `tree`, `wire`) e rodar inferência nas 800 fotos de POA com `imgsz=1280`, `retina_masks=True` e `iou=0.5`.
   - Aplicar limiares assimétricos de confiança: `pole >= 0.50` (escreve ID `0`), `tree >= 0.48` (escreve ID `1`), `wire >= 0.28` (escreve ID `2`).
   - **Filtro Anti-Missing Labels:** Só aprovar para o dataset final imagens onde o ensemble detectar **pelo menos 2 classes distintas** (ex.: poste+fio ou árvore+fio). Mover o restante para `revisar_depois/` para não contaminar o treino do outro projeto.
   - Gerar uma pasta `auditoria_visual_30_fotos/` no Drive com 30 imagens aprovadas desenhadas com as máscaras coloridas das 3 classes para eu validar no olho em 2 minutos.
   - Salvar `dataset_poa_anotado_pronto.zip` no Drive e encerrar a VM com `google.colab.runtime.unassign()` dentro de `try...finally` para proteger meus 200 CUs.

### 4. Entregáveis que você (`agy`) deve preparar no meu diretório local
1. `ROTEIRO_HUMANO.md`: Checklist ultra claro e direto de todas as ações manuais que **eu** terei que fazer no navegador (Roboflow API Key, estrutura da pasta `/MyDrive/YOLO26_Anotador_POA/`, configuração anti-hibernação e execução no Colab).
2. `01_treinar_3_especialistas_colab.ipynb`: Notebook Colab válido e pronto para rodar os 3 especialistas em sequência (ou individualmente com checkpoints salvos no Drive a cada 5 épocas para suportar `resume=True` se a aba cair), já fazendo limpeza de classes extras, limite de `max_images` e `runtime.unassign()` ao final.
3. `02_anotar_dataset_poa_colab.ipynb`: Notebook Colab válido que carrega os 3 `best.pt` do Drive, descompacta minhas 800 fotos de POA em `/content/`, gera e funde os polígonos `0: pole`, `1: tree`, `2: wire`, aplica o filtro de qualidade, salva as 30 fotos de auditoria + o `dataset_poa_anotado_pronto.zip` no Drive e desliga a GPU.
4. `preparar_poa_local.py` e `validar_zip_final.py`: Dois scripts locais leves (`uv run`) — o primeiro para localizar, verificar integridade e compactar minhas ~800 fotos locais em `poa_800_raw.zip` caso ainda estejam soltas no PC; o segundo para auditar o `.zip` final baixado do Drive antes de eu levá-lo para o outro projeto.

### 5. Como começar AGORA (Modo Guia Interativo)
1. Primeiro, inspecione o diretório atual para ver se minhas 800 fotos de Porto Alegre ou algum arquivo já estão aqui.
2. Crie os arquivos locais listados na seção 4.
3. **PARE e me dê apenas a Missão 1 (curta e objetiva)** do que eu preciso fazer agora no meu computador/navegador, perguntando se já concluí para você me passar o próximo passo!
