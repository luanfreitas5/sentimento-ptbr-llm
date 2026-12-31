# Datasheet — Corpus de posts do X em português brasileiro

**Status:** `DRAFT`. Os campos marcados com `TODO(autor)` bloqueiam a redistribuição de qualquer derivado do corpus e a declaração de conformidade com a LGPD.

Estrutura baseada em *Datasheets for Datasets* (Gebru et al., 2021). Contagens medidas em 31/12/2026. Este documento não contém textos de posts nem identificadores de usuários. Estatísticas por partição: [`datasheet_corpus_tweets_estatisticas.md`](./datasheet_corpus_tweets_estatisticas.md).

## 1. Motivação

- **Finalidade:** dissertação de mestrado (PPCA/UnB) sobre análise de sentimentos em três classes: qualidade de rótulos automáticos e hipóteses interpretáveis sobre a divergência e a incerteza de modelos BERT.
- **Criador:** Luan Mendes Gonçalves Freitas. Orientador: Prof. Dr. Marcos Fagundes Caetano; coorientador: Prof. Dr. Thiago Paulo Faleiros.
- **Origem:** coleta feita em um trabalho de graduação sobre sinais de comportamento depressivo (Freitas, Ladeira e Caetano, 2024, REIC, doi:10.5753/reic.2024.3430), que formou bases de usuários dos grupos "depressão" e "controle" (usuários sem sinais de depressão).
- **Financiamento:** sem financiamento externo.

## 2. Composição

- **Instância:** um post (tweet) em texto.
- **Volume:** 71.995 posts na entrada (bronze) e **64.086** após o pré-processamento (silver), de 9.948 autores (mediana de 5 posts por autor; máximo de 31).
- **Período:** 2020–2021, conforme a dissertação. O arquivo de entrada não tem datas, portanto o período não pode ser conferido a partir dele.
- **Grupos de origem:** O corpus não é balanceado entre os grupos "depressão" e "controle", mas a proporção de posts por grupo não é divulgada para preservar a privacidade dos autores.
- **Campos:**

| Camada | Arquivo | Colunas |
|---|---|---|
| bronze | `data/bronze/tweets_data.csv` | `id_screen_name` (usuário), `full_text` |
| silver | `data/silver/corpus_normalizado.parquet` | `id`, `text`, `text_normalized` |
| gold | `data/gold/corpus_rotulado.parquet` | as da silver e os pares de rótulo e confiança (consolidado e do Hugging Face) |

- **Contratos:** `src/schemas/dataset.py`.
- **Dados ausentes:** nenhum valor nulo nas camadas silver e gold.
- **Comprimento (palavras, texto normalizado):** média de 14,8; mediana de 11; percentil 95 de 45.

### Rótulos

**Não há rótulos humanos para o corpus.** O rótulo (`negativo`, `neutro`, `positivo`) vem do classificador primário `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`, com revisão fixada por SHA.

| Classe | Posts | Proporção |
|---|---|---|
| negativo | 20.694 | 32,3% |
| neutro | 25.674 | 40,1% |
| positivo | 17.718 | 27,6% |

Referências complementares, em amostra:

| Fonte | n válido | Concordância do rótulo primário (κ de Cohen) |
|---|---|---|
| `gold_openai` (`gpt-6-luna`) | 1.934 | 0,524 [0,496; 0,553] |
| `gold_unb` (`UnB-Llama-3.3-70B-Instruct`) | 1.926 | 0,459 [0,431; 0,489] |
| Validação humana (anotador único, o autor) | 500 | 0,574; concordância ponderada de 71,6% [67,7; 75,2] |

### Dados pessoais e sensíveis

- Os posts são **dados pessoais**, mesmo quando públicos.
- O corpus pode conter **dados sensíveis** (saúde, inclusive saúde mental, opinião política, religião). A origem em um estudo sobre depressão aumenta esse risco: o pertencimento ao corpus pode sugerir uma condição de saúde.
- `full_text` e `text` preservam @menções e URLs. `id_screen_name` identifica o autor.
- `text_normalized` substitui menções e URLs por marcadores, mas ainda pode conter nomes próprios, relatos pessoais e números semelhantes a telefone ou CPF.

### Amostragem

- O corpus não é uma amostra probabilística dos usuários do X nem dos falantes de português.
- Amostra comum dos *gold sets*: 2.000 posts, `random_state = 42`.
- Validação humana: 500 posts, com alocação igual entre três faixas de confiança do rótulo primário.

## 3. Processo de coleta

- **Fonte:** Twitter (atual X).
- **Ferramenta e critérios de busca:** No trabalho de graduação, `snscrape` coletou posts de usuários dos grupos "depressão" e "controle", com filtros de período e palavras-chave. Atualmente, `snscrape` não funciona mais devido a mudanças na plataforma, e novas coletas usam `twscrape` com os mesmos filtros.
- **Derivação do CSV:** O ``tweets_data.csv`` foi gerado a partir do arquivo de saída do trabalho de graduação, com remoção de duplicatas e filtragem de posts com menos de 5 caracteres ou 2 palavras. Foi selecionado um subconjunto de usuários, e o arquivo final contém apenas `id_screen_name` e `full_text` com número alto de usuários com poucos posts para ter diferenças significativas de comportamento de usuários.
- **Consentimento ou aviso aos titulares:** O corpus é derivado de posts públicos, e a coleta não envolveu interação com os usuários. O estudo foi avaliado pelo Comitê de Ética em Pesquisa da UnB, que dispensou parecer (Parecer nº 5.689.905, 2024) por não envolver riscos aos participantes.
- **Aprovação ética (CEP):** Dispensa de parecer do Comitê de Ética em Pesquisa da UnB (Parecer nº 5.689.905, 2024). O CEP avaliou que o estudo não envolve riscos aos participantes, pois os dados são públicos e não há interação com os usuários.

## 4. Pré-processamento

Executado por `scripts/run_tweets_data_pipeline.py`.

1. Geração de um `id` pela posição da linha; o identificador do usuário não segue para a silver.
2. Normalização: URLs e menções viram marcadores, hashtags mantêm a palavra, emojis viram *tokens* de polaridade e repetições são colapsadas.
3. Filtros de inclusão:

| Critério | Posts mantidos | Removidos |
|---|---|---|
| Entrada | 71.995 | — |
| Conteúdo mínimo (5 caracteres e 2 palavras) | 69.117 | 2.878 |
| Spam por repetição | 67.777 | 1.340 |
| Duplicatas do texto normalizado | 64.086 | 3.691 |

- **Filtro de idioma:** a heurística por *stopwords* ficou desligada na execução final, e há posts em outros idiomas no corpus.
- **Pseudonimização de autores:** `data/silver/autores_pseudonimizados.parquet` guarda `id` e `author_key` (HMAC-SHA256 com a chave `PSEUDONYMIZATION_KEY`, mantida no `.env`). O CSV bronze continua com o identificador original.
- **SHA-256 dos dados brutos** (`tweets_data.csv`): `84e6b845c2ba0908e070896d725d08dfe56c181267a118cd41b2bfb6475ae726`
- **SHA-256 do corpus normalizado** (registrado nos arquivos `.meta.json`): `80e27c445272cf11dc5cda631cabe399a38f633d472eb1ffc0a2f87b5e5e8f3d`

## 5. Usos

- **Pretendidos:** pesquisa acadêmica sobre qualidade de rótulos automáticos, concordância entre modelos e interpretabilidade, sempre em análise agregada.
- **Desaconselhados:**
  - inferir condição de saúde mental, risco ou qualquer atributo de uma pessoa;
  - identificar, perfilar ou vigiar usuários;
  - tratar os rótulos como verdade humana em treino ou *benchmark*;
  - generalizar para outros períodos, plataformas ou variedades do português.
- **Riscos de viés conhecidos:**
  - excesso de neutros do rótulo primário em relação aos LLMs;
  - período que coincide com a pandemia de COVID-19, com temas e vocabulário próprios;
  - composição de usuários ligada ao desenho do estudo original;
  - ausência de atributos demográficos, o que impede auditar disparidades por grupo.

## 6. Distribuição

- **O corpus não é redistribuído.** A licença MIT do repositório cobre o código, não os dados.
- **Restrições:** termos de uso da plataforma e LGPD.
- **Armazenamento:** local, em `data/`, fora do Git. `TODO(autor)`: informar o *remote* do DVC ou declarar que não há, e quem tem acesso às cópias, inclusive no servidor da UnB.
- **Envio a terceiros:** o texto normalizado da amostra dos *gold sets* foi enviado a APIs de LLM (OpenAI e UnB-Llama), com os termos de retenção do provedor e o enquadramento da transferência internacional. Os classificadores do Hugging Face rodam localmente.

## 7. Manutenção

- **Responsável:** o autor, pelo repositório [`luanfreitas5/sentimento-ptbr-llm`](https://github.com/luanfreitas5/sentimento-ptbr-llm).
- **Atualização:** corpus estático; não há coleta contínua.
- **Pedidos de exclusão:** localizar os `id` do titular pela `author_key` (requer a chave) ou pelo `id_screen_name` no CSV bronze, remover as linhas em todas as camadas, inclusive *checkpoints* e tabelas de `reports/`, e reprocessar, com atualização do SHA-256 do corpus normalizado.

## 8. LGPD

- **Base legal (art. 7º e art. 11):** consentimento do titular não é exigido, pois os dados são públicos e a pesquisa não envolve interação com os usuários. O corpus é derivado de posts públicos, e a coleta foi avaliada pelo Comitê de Ética em Pesquisa da UnB, que dispensou parecer (Parecer nº 5.689.905, 2024) por não envolver riscos aos participantes.
- **Prazo de retenção:** indeterminado, enquanto houver interesse acadêmico e não houver pedido de exclusão.
- **Relatório de impacto (RIPD):** recomendado, pela possível presença de dados de saúde.
