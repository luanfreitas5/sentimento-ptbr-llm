# sentimento-ptbr-llm

Dissertação de mestrado (PPCA/UnB) sobre **análise de sentimentos** (positivo, negativo e neutro) em publicações do X em português brasileiro. O projeto investiga se **atributos esparsos e interpretáveis**, extraídos com **autoencoders esparsos (SAEs)** de representações dos posts, ajudam a explicar a **divergência e a incerteza de modelos BERT** nessa classificação.

## Por que este projeto existe

O corpus (64.086 posts de 2020–2021) **não possui rótulos humanos** em escala. Por isso o projeto rotula os posts com modelos, mede quanto esses rótulos são confiáveis e gera hipóteses em linguagem natural sobre onde os rotuladores divergem.

!!! note "O que é analisado pelo SAE"
    O SAE é treinado sobre *embeddings* do `paraphrase-multilingual-mpnet-base-v2`, um codificador de sentenças independente dos classificadores. As hipóteses descrevem propriedades dos posts, e não o que cada modelo BERT codifica internamente.

## Desenho do estudo

| Etapa | O que faz | Módulo |
|---|---|---|
| Ingestão e pré-processamento | Coleta, sanitização (sem menções e URLs), normalização e deduplicação | `src/pipelines/ingestion.py`, `preprocessing.py` |
| Rotulagem | Oito classificadores BERT do Hugging Face em todo o corpus (primário: XLM-RoBERTa multilíngue) e dois *gold sets* de LLM (`gpt-6-luna` e `UnB-Llama-3.3-70B-Instruct`) em uma amostra comum | `src/labeling/` |
| Consenso e comparação | Kappas de Cohen e de Fleiss, Alpha de Krippendorff e IC por *bootstrap* | `src/evaluation/label_consensus.py`, `reference_agreement.py` |
| Validação humana | 500 posts estratificados por confiança, anotador único (o autor) | `src/diagnostics/human_validation.py` |
| Hipóteses interpretáveis | HypotheSAEs sobre divergência e incerteza, com *gate* de sanidade e validação em *holdout* | `src/hypothesaes/`, `src/diagnostics/` |

## Perguntas de pesquisa

1. Os rótulos dos classificadores BERT concordam entre si e com os *gold sets* a ponto de serem indício de qualidade?
2. Onde e por que os rotuladores divergem?
3. Os padrões latentes se relacionam com as decisões dos modelos e com sua concordância com a referência?
4. As hipóteses são estáveis entre *gold sets* diferentes?

Os resultados preliminares e as limitações estão no [README](https://github.com/luanfreitas5/sentimento-ptbr-llm#readme).

## Fora do escopo

A comparação entre ML clássico, *deep learning*, *transformers* e LLMs locais fazia parte da versão inicial do projeto. Sem rótulos humanos em escala, não há treino e avaliação supervisionados confiáveis. Os estágios supervisionados (`features`, `training_*`, `evaluate`) continuam no código como trabalho exploratório.

## Por onde começar

- **Instalar e rodar pela primeira vez** → [Guia de setup](guides/setup.md)
- **Entender os estágios do pipeline (`--stage`)** → [Guia de pipeline](guides/pipeline.md)
- **Desenho experimental e métricas** → [Metodologia](guides/metodologia.md)
- **Diagnóstico das divergências** → [Diagnóstico HypotheSAEs](guides/diagnostico-hypothesaes.md)
- **Ameaças à validade e LGPD** → [Validade e privacidade](guides/validade-e-privacidade.md)
- **Seeds, hashes de dados, MLflow, Git SHA** → [Reprodutibilidade](guides/reprodutibilidade.md)
- **Documentação de código (docstrings NumPy em pt-BR)** → [Referência da API](reference.md)

## Documentos de referência

- [Model Cards](https://github.com/luanfreitas5/sentimento-ptbr-llm/tree/main/reports/model_cards) (estágios supervisionados exploratórios) e [estatísticas do corpus](https://github.com/luanfreitas5/sentimento-ptbr-llm/blob/main/reports/datasheets/datasheet_corpus_tweets_estatisticas.md).
