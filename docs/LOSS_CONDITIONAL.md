# Controle aprendido de estilo e conteúdo

Esta é uma extensão experimental do Style-SALAD. Treina **movimentos**, usando um
único controle `alpha`. Não é uma implementação oficial do artigo Style-SALAD.
Implementa a ideia de condicionar a rede nos mesmos coeficientes usados na loss:
[Loss-Conditional Training, Google Research](https://research.google/blog/optimizing-multiple-loss-functions-with-loss-conditional-training/).

## O que foi implementado

Para cada amostra do batch, o treino sorteia `alpha ~ Uniform(alpha_min, alpha_max)`.
Um MLP recebe `[alpha, 1-alpha]` e soma sua saída ao embedding que alimenta a
HyperLoRA. O embedding usado pela SupCon e o alvo da referência de estilo continuam
separados desse condicionamento. A última camada do MLP começa em zero: antes de
aprender, a adaptação mantém o comportamento do checkpoint inicial para todo alpha.

O objetivo por amostra é:

```text
L = w_v * L_velocity / scale_v
  + w_supcon * L_supcon / scale_supcon
  + w_s * alpha * L_style / scale_style
  + w_c * (1-alpha) * L_content / scale_content
```

SupCon é calculada no batch, e as outras parcelas são reduzidas por média. Os
pesos `w_*` vêm do YAML; o padrão é 1. `lambda_v` permanece fixo. A calibração RMS
das duas novas losses usa seus valores SEM alpha; os denominadores são congelados
antes do treino. O coeficiente de cada amostra é aplicado antes da média.

| Nome no YAML | Cálculo |
| --- | --- |
| `loss.style` | MSE de velocity original, sem alteração |
| `loss.supcon` | Organização dos embeddings de estilo original |
| `loss.conditional_style` | `alpha * (1 - cosine(E_frozen(z0_pred), E_frozen(z_ref)))` |
| `loss.conditional_content` | `(1-alpha) * masked_MSE(z0_pred, z0_base_text)` |

`z0_pred = sqrt(alpha_bar_t) * z_t - sqrt(1-alpha_bar_t) * v_pred`.
O encoder de estilo professor é uma cópia congelada do checkpoint **já treinado**.
A referência é a amostra vizinha do mesmo estilo, como no pareamento original.
O professor recebe o latent estimado SEM `detach()`, para que o gradiente alcance
o aluno, embora seus próprios parâmetros permaneçam congelados.

`z0_base_text` é a estimativa do denoiser base com o mesmo texto, latent ruidoso e
timestep, usando `style=None` para desativar as adaptações HyperLoRA. Essa referência
é calculada com `no_grad()`. Os pesos base já são congelados; o experimento verifica
isso. Denoiser, VAE e professor ficam em `eval()` neste experimento para desativar
dropout; o aluno continua recebendo gradientes. Captions removidas pelo text dropout
não contribuem para a nova loss de conteúdo. Padding não entra na MSE auxiliar.

**A loss de conteúdo é uma aproximação por distilação da previsão do denoiser base**,
não uma medida independente da semântica do texto. Pode preservar características
além da ação, inclusive informações do movimento presentes em `z_t`. O encoder de
estilo também é uma aproximação: não garante separação perfeita de estilo e ação.
Resultados monotônicos ou melhores métricas não estão garantidos.

## Instalação do pacote

Na raiz do seu projeto, após baixar o ZIP:

```bash
conda activate salad-hti-2026
unzip -o Style_SALAD_loss_conditional.zip
python style_salad_loss_conditional/install_loss_conditional.py
python -m unittest discover -s tests -p 'test_loss_conditional.py' -v
```

O instalador verifica o patch inteiro antes de alterar arquivos, cria um backup e
integra os hooks no `train.py` pela estrutura Python. Ele preserva modificações que
não conflitam. Se houver conflito nos demais arquivos, para sem instalar. É baseado
no commit `4faebb83ccda8630e27fbe2189aed1928f4623a0` do seu repositório.

Se encontrar `configs/hti_train_val_eval.yaml`, usa esse YAML como base do novo
`configs/hti_loss_conditional.yaml`, preservando validação e SRA/FID por epoch.
Senão, tenta `configs/hti_train_val.yaml`; se nenhum existir, usa `configs/ours.yaml`.
Também aceita `--base-config CAMINHO` e `--init-checkpoint CAMINHO`.
Não reinstale os pacotes antigos depois de aplicar este pacote.

## Iniciar o experimento

Confira o checkpoint inicial no novo YAML:

```yaml
init_checkpoint: ./checkpoints/t2sm/ours/epoch_0100.ckpt

model:
  # ... demais campos existentes ...
  style_guidance: 0.0
  loss_conditional:
    enabled: true
    alpha_min: 0.0
    alpha_max: 1.0
    eval_alpha: 0.5
    inference_alpha: 0.5
    hidden_dim: 64
```

Pode substituir `init_checkpoint` por um checkpoint seu, já treinado e compatível
com a arquitetura. Um checkpoint aleatório não fornece um critério de estilo útil.
A inicialização é um fine-tuning com otimizador novo; **resume exato não foi
implementado**. Checkpoints condicionais são recusados como `init_checkpoint`, pois
reinicializar o professor e a calibração mudaria o objetivo do experimento.

```bash
python -m style_salad.training.train --config configs/hti_loss_conditional.yaml
```

A configuração nova usa `lr: 0.00001`, mantém a SupCon e inclui as duas novas losses.
Use batches pares e `samples_per_style` par, como `batch_size: 64` e
`samples_per_style: 4`. A troca entre amostras adjacentes exige estilos iguais.
Se houver validação instalada, as suas losses usam `eval_alpha: 0.5`; o eval por
epoch usa `inference_alpha: 0.5`. Isso mantém a preferência fixa entre epochs.
Sem o complemento de validação instalado, este pacote não cria uma divisão nova.

As novas curvas aparecem em `Train/Raw`, `Train/Norm` e `Train/Scaled`, com os nomes
`conditional_style` e `conditional_content`. Nelas, os valores de treino já incluem
o coeficiente sorteado; a calibração não. `Train/Alpha/mean` acompanha a amostragem.
Os pesos e denominadores são registrados em
`outputs/hti_loss_conditional/loss_conditional.json`.
Checkpoints ficam em `checkpoints/t2sm/hti_loss_conditional/` e incluem o MLP de alpha.
Com os complementos anteriores instalados, logs e PNGs de validação/SRA/FID continuam
nos subdiretórios do novo experimento.

## Comparar o mesmo checkpoint

Depois de treinar, execute mantendo referência, texto, duração, seed e guidance:

```bash
for alpha in 0.2 0.5 0.8; do
  python -m style_salad.cli.generate \
    --config configs/hti_loss_conditional.yaml \
    --ref_motion_id 031617 \
    --caption "a person walks forward" \
    --checkpoint_path checkpoints/t2sm/hti_loss_conditional/latest.ckpt \
    --seed 42 --alpha "$alpha" --output_length 120 --num_samples 4
done
```

Cada alpha ganha um diretório distinto. `metadata.json` registra alpha, seed e
checkpoint. Pela API, pode passar `guidance={"alpha": 0.8}` a `model.generate()`;
também são aceitos coeficientes diferentes por amostra. Use valores dentro do
intervalo visto no treino. Alpha alto pede maior peso da loss de estilo, sem
representar uma porcentagem garantida de estilo. O MLP inicialmente produz a mesma
saída para todos os valores: você precisa treinar os novos parâmetros.

No avaliador completo:

```bash
for alpha in 0.2 0.5 0.8; do
  python -m style_salad.evaluation.evaluate \
    --config configs/hti_loss_conditional.yaml \
    --checkpoint_path checkpoints/t2sm/hti_loss_conditional/latest.ckpt \
    --alpha "$alpha" --csv_name "metrics_conditional_alpha_${alpha}.csv"
done
```

Compare SRA junto com R-precision/Matching Score, FID e animações em várias seeds.
As primeiras medem estilo e alinhamento ao texto; FID sozinho não mede conteúdo.
Evite selecionar configurações no teste: use a validação para escolher e reserve
o teste para o resultado final. Um checkpoint inicial que já viu os dados de teste
não é adequado para alegar generalização nesse mesmo teste.

## Onde editar

| Arquivo | Responsabilidade |
| --- | --- |
| `src/style_salad/models/tradeoff.py` | Amostragem, MLP de alpha e verificação dos checkpoints |
| `src/style_salad/models/t2sm.py` | Condicionamento no forward/geração e cálculo dos erros auxiliares |
| `src/style_salad/losses/losses.py` | Combinação por amostra usando alpha ou 1-alpha |
| `src/style_salad/training/conditional.py` | Warm start, professor congelado e metadados |
| `src/style_salad/training/train.py` | Inicialização antes do otimizador e calibração |

## Verificações executadas

13 testes em CPU: coeficientes antes da média, extremos, padding, gradientes do aluno
e do MLP, professores congelados, batches inválidos, checkpoints, modos de execução,
bfloat16 e forward/backward com o Transformer real em dimensão reduzida, seguido
de difusão reversa completa com 4 passos. VAE/CLIP foram substituídos por módulos
pequenos nesse teste de integração; nenhum dataset ou modelo externo foi baixado
para executá-lo. O treino real com os assets e GPU ainda precisa ser executado na VM.
