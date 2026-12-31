# Metodologia

Resumo do desenho experimental da dissertação. O estudo investiga se atributos esparsos e interpretáveis, extraídos com autoencoders esparsos (SAEs) de representações dos posts, ajudam a explicar a divergência e a incerteza de modelos BERT na classificação de sentimento.

## Problema e variável-alvo

Classificação de sentimento em três classes (`negativo`, `neutro`, `positivo`; `configs/config.yaml -> labels`) em publicações do X em português brasileiro. O corpus **não possui rótulos humanos** em escala, por isso não se treinam nem se comparam classificadores supervisionados.

## Dados

- **Fonte:** posts coletados em 2020–2021; novas coletas usam `twscrape`.
- **Camadas:** bronze (bruto, imutável) → silver (limpo e validado) → gold (rotulado), com contratos Pandera entre as etapas.
- **Corpus:** 71.995 posts na bronze e 64.086 na silver.
- **Pré-processamento:** URLs e menções viram marcadores, hashtags mantêm a palavra, emojis viram *tokens* de polaridade e repetições são colapsadas. Depois, saem posts com conteúdo mínimo insuficiente, spam por repetição e duplicatas.
- **Privacidade (LGPD):** só o texto normalizado, sem menções e URLs, é enviado a APIs externas.

## Rotulagem

| Fonte | Papel | Cobertura |
|---|---|---|
| `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` | Rotulador primário | Todo o corpus |
| `pysentimiento/bertweet-pt-sentiment` | Rotulador secundário | Todo o corpus |
| Seis modelos adicionais do Hugging Face | Comparação e consenso | Todo o corpus |
| `gold_openai` (`gpt-6-luna`) | *Gold set* primário | Amostra comum de 2.000 posts (1.934 válidos) |
| `gold_unb` (`UnB-Llama-3.3-70B-Instruct`) | *Gold set* secundário | Mesma amostra (1.926 válidos) |

As revisões dos modelos do Hugging Face são fixadas por SHA. Os dois LLMs usam o mesmo *prompt* versionado, com saída em JSON e *parsing* determinístico. Os *gold sets* **não são anotações humanas**: medem concordância com esses LLMs.

## Qualidade dos rótulos

- **Concordância par a par:** Kappa de Cohen, simples e ponderado quadrático, Macro F1 e F1 por classe.
- **Entre os dez rotuladores:** Kappa de Fleiss, Alpha de Krippendorff e nível de consenso por post.
- **Análises de erro:** transições entre classes, concordância por faixa de confiança e por tamanho do texto.
- **Incerteza:** IC de 95% por *bootstrap* (1.000 reamostragens).
- **Limiar adotado:** κ ≥ 0,6 para tratar um rotulador como indício de qualidade.

## Validação humana

São 500 posts com alocação igual entre três faixas de confiança do rotulador primário, anotados sem ver os rótulos automáticos. A concordância é ponderada pelo desenho amostral, e os rotuladores são comparados com McNemar exato e correção de Holm. Há um único anotador, o próprio autor. Implementação em `src/diagnostics/human_validation.py`.

## Hipóteses interpretáveis (HypotheSAEs)

Cada um dos oito modelos é comparado com cada um dos dois *gold sets* (16 pares), em dois alvos: **divergência** (classes diferentes) e **incerteza** (`1 - min(conf_a, conf_b)`). São 32 alvos.

1. **Partições:** após deduplicar por texto, 20% de *holdout*, 10% de validação do SAE e o restante para descoberta.
2. **Representação:** *embeddings* do `paraphrase-multilingual-mpnet-base-v2`.
3. **SAE:** 256 neurônios, 8 ativos, prefixos *Matryoshka* 32 e 256.
4. **Gate de sanidade:** Ridge sobre os *embeddings*, avaliado por ROC-AUC (divergência) ou Spearman (incerteza), com IC por *bootstrap* e teste de permutação.
5. **Hipóteses:** 20 neurônios por alvo, descritos por um LLM local (`qwen2.5:7b-instruct`, via Ollama), com medida de fidelidade.
6. **Validação em holdout:** as hipóteses são anotadas e testadas por regressão, com FDR de Benjamini–Hochberg (α = 0,1). Foi feita em três alvos.

!!! warning "Limites de interpretação"
    O SAE usa um codificador de sentenças **independente dos classificadores**; as representações internas dos BERTs não são analisadas. Além disso, o mesmo LLM gera e anota as hipóteses, por isso elas são exploratórias.

Como diagnóstico complementar, o erro de reconstrução de um autoencoder denso sinaliza posts atípicos, e uma projeção UMAP mostra o espaço latente.

## Reprodutibilidade

*Seeds* fixas (42), `uv.lock` versionado, hash SHA-256 dos dados e rastreamento das execuções do diagnóstico no MLflow com o SHA do Git. Ver [Reprodutibilidade](reprodutibilidade.md).

## Escopo e limitações

- A comparação entre ML clássico, *deep learning*, *transformers* e LLMs locais saiu do escopo. Os estágios `features`, `training_*` e `evaluate` continuam no código como trabalho exploratório.
- Não há atributos demográficos; a análise por *slices* se limita a características linguísticas.
- Sem deploy contínuo, portanto sem monitoramento de drift.

Ver também [Diagnóstico HypotheSAEs](diagnostico-hypothesaes.md) e [Validade e privacidade](validade-e-privacidade.md).
