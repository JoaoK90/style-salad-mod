# SRA e FID após cada epoch

Este pacote complementa a validação de loss já instalada no seu projeto.
O instalador altera apenas a integração no `train.py`, com backup, e adiciona
`src/style_salad/training/epoch_eval.py`. Ele cria um novo YAML e preserva os
cálculos de loss, o otimizador, os checkpoints e o t-SNE existentes.

Na raiz do `style-salad`, depois de extrair o ZIP:

```bash
conda activate salad-hti-2026
python -m unittest discover -s style_salad_epoch_eval -v
python style_salad_epoch_eval/install_epoch_eval.py
python -m style_salad.training.train --config configs/hti_train_val_eval.yaml
```

O YAML de entrada padrão é `configs/hti_train_val.yaml`. Se o seu tiver outro
nome, use `--config configs/seu_arquivo.yaml` no instalador. O novo arquivo recebe
o sufixo `_eval`. É necessário que a separação de validação esteja instalada e
ativada. Inicie um novo treinamento: esta alteração não entra em um processo já
em execução e o trainer original não implementa retomada do otimizador.

Para conferir a integração sem alterar arquivos:

```bash
python style_salad_epoch_eval/install_epoch_eval.py --dry-run
```

## Saídas

Com o YAML padrão, e `result_dir: ./outputs`:

| Saída | Caminho |
|---|---|
| SRA por epoch no TensorBoard | `Eval/SRA` (porcentagem, top-1) |
| FID por epoch no TensorBoard | `Eval/FID` |
| Figuras finais no TensorBoard | `Eval/Curves/SRA`, `Eval/Curves/FID` |
| Curva SRA em PNG | `outputs/hti_train_val_eval/epoch_eval/SRA.png` |
| Curva FID em PNG | `outputs/hti_train_val_eval/epoch_eval/FID.png` |
| Histórico numérico | `outputs/hti_train_val_eval/epoch_eval/metrics.csv` |
| IDs, rótulos e parâmetros usados | `outputs/hti_train_val_eval/epoch_eval/protocol.json` |

Os escalares são escritos após cada epoch. Os PNGs e as figuras do TensorBoard
são gerados no encerramento do treino, incluindo `Ctrl+C`, a partir das epochs
que já terminaram a avaliação. Encerrar o processo à força (`kill -9`), desligar
a máquina ou ficar sem memória não garante a execução do bloco final.

Para abrir o TensorBoard:

```bash
tensorboard --logdir artifacts/tensorboard
```

## Protocolo

1. Antes do treino, seleciona até 256 itens distintos do conjunto reservado
   para validação, distribuídos entre as classes disponíveis no classificador.
   Nenhum ID do teste é acrescentado. Essa seleção é independente dos batches
   repetidos usados pela validação SupCon.
2. Os textos vêm das captions do dataset de validação (por exemplo, caminhar
   para frente). Cada clip reservado fornece a referência de estilo e o
   comprimento da geração. IDs, captions, recortes, ordem dos batches e seed
   de geração permanecem fixos entre epochs.
3. Após cada epoch, chama `model.generate()` com os pesos atuais em memória.
   São 50 passos de difusão, com os pesos de texto, estilo e style guidance do
   YAML. A geração não carrega um checkpoint antigo nem cria outro gerador.
4. Converte as features da normalização do treino para unidades físicas e,
   depois, para a normalização própria de cada avaliador.
5. Calcula a **SRA top-1** com o classificador SMooDi. Os rótulos vêm do
   `style_name_dict_path` por ID de movimento; os índices do Style Encoder
   treinado não são usados como rótulos do classificador.
6. Extrai embeddings dos movimentos reais e gerados com o movement encoder
   e o motion encoder T2M. Concatena todas as amostras e calcula **um FID
   global**, reutilizando as funções matemáticas de `evaluation/metrics.py`.
   Não faz média de FIDs por batch. O último batch também é incluído.
7. Restaura modos dos módulos, flags de gradiente, estados aleatórios e o
   scheduler original. A avaliação não chama `backward()` nem `optimizer.step()`.
   O gradiente sobre o latent continua disponível para o style guidance da
   geração; os parâmetros ficam temporariamente congelados nessa etapa.

O classificador padrão cobre 47 classes. Itens sem correspondência no seu
dicionário são excluídos **das duas métricas de acompanhamento**, com seus IDs
registrados em `protocol.json` e a contagem impressa no início. O conjunto final
tem `min(256, número de itens elegíveis)` movimentos, sem completar por repetição.
É necessário haver pelo menos duas amostras elegíveis.

**Este é um protocolo de monitoramento na validação do 100STYLE.** O FID compara
a distribuição gerada com os clips reais reservados desse conjunto. O avaliador
completo original usa textos e movimentos HumanML3D e referências de estilo do
teste: os números não são diretamente intercambiáveis. Use o teste completo
separadamente para apresentar os resultados finais. Amostras pequenas tornam o
FID mais variável e enviesado; mantenha o mesmo conjunto para comparar epochs.

## Configuração criada

```yaml
epoch_eval:
  enabled: true
  seed: 42
  max_samples: 256
  batch_size: 8
  num_inference_steps: 50
```

`max_samples: null` avalia todos os itens elegíveis da validação.
Reduzir `batch_size` reduz a memória usada, mas altera a associação entre ruído
e amostras: fixe o valor antes de iniciar a comparação. O tempo da avaliação é
impresso e salvo no CSV a cada epoch. O custo principal é a geração por difusão.

São necessários os mesmos pesos externos do classificador e dos encoders T2M
usados pelo eval original, além dos arquivos de média e desvio padrão. Os
caminhos são lidos do YAML: `style_classifier_path`, `style_classifier_nclasses`,
`style_name_dict_path`, `style_mean_path`, `style_std_path`, `eval_mean_path`,
`eval_std_path` e `t2m_evaluator_checkpoint_dir`. Os valores padrão seguem o
projeto. Esta avaliação não exige GloVe nem o dataset HumanML3D; usa apenas os
encoders de movimento do avaliador. A arquitetura é carregada pelo builder do
projeto, que também lê o text encoder do mesmo arquivo de pesos e o descarta.

## Verificação

Os testes exercitam a integração no seu `train.py` com validação, a restauração
de estados em caso de erro, seleção e mapeamento de classes, FID global, último
batch incompleto, geração com gradiente no latent, CSV, eventos reais do
TensorBoard e exportação PNG. Há também uma passagem pelas arquiteturas reais
do classificador e dos encoders, com dimensões reduzidas e pesos aleatórios.
O teste completo do gerador com seus pesos, dados e GPU depende da VM.

Referências de código consultadas: seu `train.py`, seu `t2sm.py`, o pacote de
validação anterior e o [avaliador do projeto](https://github.com/junhyukjeon/style-salad/blob/4faebb83ccda8630e27fbe2189aed1928f4623a0/src/style_salad/evaluation/evaluate.py).
